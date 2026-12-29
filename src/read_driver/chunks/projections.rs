//! Plan fixed-size projections as one consumer per storage key and per inner chunk.
use super::{ChunkReader, ReadSession, Result};
use std::{collections::BTreeMap, mem::MaybeUninit};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayIndices, ArraySubset, ChunkShape,
    CodecChainBound, chunk_grid::RegularBoundedChunkGrid,
};
use zarrs::storage::StoreKey;
use zarrs_codec::ArrayCodecTraits;

mod projection;
use projection::Projection;

// Check the entire output partition before splitting it into worker jobs.
fn validate_output_partition(
    items: &[crate::ChunkItem],
    shape: &[u64],
    mut remaining: u64,
) -> Result<()> {
    let mut regions = Vec::new();
    let mut scattered = BTreeMap::<(usize, &ArraySubset), Vec<&[u64]>>::new();
    for item in items {
        if bytemuck::must_cast_slice::<_, u64>(&item.array_shape) != shape {
            return Err("invalid slice projection".into());
        }
        let chunk: &[u64] = bytemuck::must_cast_slice(&item.shape);
        if (item.indexed.is_none() && item.source.shape() != item.output.shape())
            || !item.output.inbounds_shape(shape)
            || !item.source.inbounds_shape(chunk)
        {
            return Err("invalid slice projection".into());
        }
        if item.output.is_empty() {
            continue;
        }
        if let Some(index) = &item.indexed
            && let Some(positions) = &index.positions
        {
            if item.output.shape()[index.axis] != shape[index.axis] {
                return Err("scattered output must cover its axis".into());
            }
            scattered
                .entry((index.axis, &item.output))
                .or_default()
                .push(positions);
        } else {
            regions.push(&item.output);
        }
    }
    // Check all scattered positions together. Verify the total first so the
    // bitmap is bounded by the supplied input, even for sparse projections.
    let mut fragments = Vec::new();
    for ((axis, region), groups) in &scattered {
        let n = region.shape()[*axis];
        // A split axis can have both explicit positions and contiguous
        // destinations. Only the mixed case needs to form output runs.
        if groups.iter().map(|g| g.len() as u64).sum::<u64>() < n {
            let mut positions: Vec<_> = groups.iter().flat_map(|g| g.iter().copied()).collect();
            positions.sort_unstable();
            let mut ranges = region.to_ranges();
            for run in positions.chunk_by(|a, b| *a + 1 == *b) {
                ranges[*axis] = run[0]..run[run.len() - 1] + 1;
                fragments.push(ArraySubset::new_with_ranges(&ranges));
            }
            continue;
        }
        let mut used = vec![0u64; usize::try_from(n.div_ceil(64)).map_err(|_| "axis too large")?];
        for &pos in groups.iter().flat_map(|g| g.iter()) {
            let w = &mut used[usize::try_from(pos / 64).expect("checked axis")];
            let bit = 1 << (pos % 64);
            if *w & bit != 0 {
                return Err("overlapping output positions".into());
            }
            *w |= bit;
        }
        regions.push(*region);
    }
    regions.extend(&fragments);
    for region in &regions {
        remaining = remaining
            .checked_sub(region.num_elements())
            .ok_or("output slices overlap")?;
    }
    if remaining != 0 {
        if !scattered.is_empty() {
            return Err("incomplete scattered output".into());
        }
        return Err("slice projections leave unwritten elements".into());
    }
    if regions.len() > 1 {
        // Sweep along the axis with the smallest average relative extent.
        let axis = (0..shape.len())
            .min_by_key(|&d| {
                regions
                    .iter()
                    .map(|r| u128::from(r.shape()[d]))
                    .sum::<u128>()
                    / u128::from(shape[d])
            })
            .ok_or("overlapping scalar outputs")?;
        regions.sort_unstable_by_key(|b| b.start()[axis]);
        let mut open: Vec<&ArraySubset> = Vec::new();
        for b in regions {
            open.retain(|a| a.start()[axis] + a.shape()[axis] > b.start()[axis]);
            if open.iter().any(|a| {
                (0..shape.len()).all(|d| {
                    a.start()[d] < b.start()[d] + b.shape()[d]
                        && b.start()[d] < a.start()[d] + a.shape()[d]
                })
            }) {
                return Err("overlapping output slices".into());
            }
            open.push(b);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Output<'a> {
    data: UnsafeCellSlice<'a, MaybeUninit<u8>>,
    shape: &'a [u64],
    size: usize,
    codec: &'a CodecChainBound,
}
pub(super) struct Destination<'a> {
    out: Output<'a>,
    parts: Vec<Projection>,
}
impl<'a> Output<'a> {
    fn view(&self, subset: ArraySubset) -> Result<ArrayBytesFixedDisjointView<'a>> {
        // SAFETY: validate_output_partition proves disjointness and coverage before submission.
        // Splitting by inner chunk preserves that partition, and scope drains writers.
        Ok(unsafe { ArrayBytesFixedDisjointView::new(self.data, self.size, self.shape, subset) }?)
    }
}

impl ChunkReader {
    pub(in crate::read_driver) async fn read_projections_into<'env>(
        &'env self,
        session: ReadSession<'_, 'env>,
        mut items: Vec<crate::ChunkItem>,
        shape: &'env [u64],
        data: &'env mut [MaybeUninit<u8>],
    ) -> Result<()> {
        let size = self.element_size()?;
        if size == 0
            || shape
                .iter()
                .try_fold(size, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
                != Some(data.len())
        {
            return Err("invalid output byte length".into());
        }
        validate_output_partition(&items, shape, (data.len() / size) as u64)?;
        let out = Output {
            data: UnsafeCellSlice::new(data),
            shape,
            size,
            codec: &self.codec,
        };
        items.sort_by(|a, b| a.key.cmp(&b.key));
        let mut requests = Vec::<(StoreKey, ChunkShape, Destination<'_>)>::new();
        for item in items {
            if item.output.is_empty() || item.indexed.as_ref().is_some_and(|i| i.indices.is_empty())
            {
                continue;
            }
            let inner =
                ArraySubset::new_with_shape(bytemuck::must_cast_slice::<_, u64>(&item.shape));
            let part = Projection::new(item.indexed, inner, item.source, item.output);
            if let Some((key, shape, dest)) = requests.last_mut()
                && *key == item.key
            {
                if *shape != item.shape {
                    return Err("inconsistent chunk shape".into());
                }
                dest.parts.push(part);
            } else {
                super::chunk_byte_len(&item.shape, size)?;
                requests.push((
                    item.key,
                    item.shape,
                    Destination {
                        out,
                        parts: vec![part],
                    },
                ));
            }
        }
        self.read_chunks(session, requests).await
    }
}
impl<'env> Destination<'env> {
    // A local raw slice can read the inner ranges by offset. Output layout
    // determines how to consume them, not whether we request the index.
    pub(super) fn whole_shard_for_slice(&self, direct: bool) -> Option<bool> {
        let [part] = self.parts.as_slice() else {
            return None;
        };
        part.is_slice().then(|| !direct && part.is_whole_slice())
    }

    pub(super) fn split_by_subchunk(
        &self,
        grid: &RegularBoundedChunkGrid,
        inner: &ChunkShape,
    ) -> Result<BTreeMap<ArrayIndices, Self>> {
        let mut groups = BTreeMap::new();
        for part in &self.parts {
            part.split_by_subchunk(grid, inner, |coord, part| {
                groups
                    .entry(coord)
                    .or_insert_with(|| Self {
                        out: self.out,
                        parts: Vec::new(),
                    })
                    .parts
                    .push(part);
            })?;
        }
        Ok(groups)
    }
    pub(super) fn decode_target(&mut self) -> Result<Option<ArrayBytesTarget<'_>>> {
        let [part] = self.parts.as_slice() else {
            return Ok(None);
        };
        let Some(subset) = part.whole_chunk_destination() else {
            return Ok(None);
        };
        Ok(Some(ArrayBytesTarget::Fixed(self.out.view(subset)?)))
    }
    pub(super) fn contiguous_slice(&self) -> bool {
        matches!(self.parts.as_slice(), [part] if part.is_slice()
            && part.is_whole_slice() && part.output_is_contiguous(self.out.shape))
    }

    pub(super) fn slices_only(&self) -> bool {
        self.parts.iter().all(Projection::is_slice)
    }
    pub(super) fn needs_full_chunk(&self, local_raw: bool) -> bool {
        if local_raw {
            return self.parts.iter().all(|p| {
                p.stride.is_none()
                    && Projection::raw_read_window(std::slice::from_ref(p)) == p.inner
            });
        }
        !self.slices_only() || self.parts.iter().all(Projection::is_whole_slice)
    }

    // Decide once per input before splitting it across inner chunks.
    pub(super) fn plan_rows(&mut self, inner: &ChunkShape, gap: u64) {
        for part in &mut self.parts {
            part.stride =
                part.sparse_row_bytes(bytemuck::must_cast_slice(inner), self.out.size, gap);
        }
    }

    pub(super) fn stride(&self) -> Option<u64> {
        match self.parts.as_slice() {
            [part] => part.stride,
            _ => None,
        }
    }

    pub(super) fn ordered_rows(&self) -> bool {
        self.parts[0].useful_split() && self.parts[0].ordered_rows()
    }

    fn packed_view(&mut self) -> Result<Option<OutputView<'_>>> {
        let [part] = self.parts.as_slice() else {
            return Ok(None);
        };
        let Some((subset, rows, reverse)) = part.packed_rows(self.out.shape) else {
            return Ok(None);
        };
        Ok(Some(OutputView {
            view: self.out.view(subset)?,
            rows,
            reverse,
        }))
    }

    pub(super) fn can_read_directly(&self) -> bool {
        self.contiguous_slice()
            || matches!(self.parts.as_slice(), [part] if part.packed_layout(self.out.shape))
    }

    pub(super) fn direct_view(&mut self) -> Result<OutputView<'_>> {
        if self.contiguous_slice() {
            return Ok(OutputView {
                view: self.out.view(self.parts[0].output.clone())?,
                rows: &[],
                reverse: false,
            });
        }
        self.packed_view()?
            .ok_or_else(|| "invalid direct target".into())
    }

    pub(super) fn consume_decoded_chunk(mut self, bytes: Option<&[u8]>) -> Result<()> {
        let codec = self.out.codec;
        if let Some(mut target) = self.packed_view()? {
            if let Some(bytes) = bytes {
                for (offset, dst) in target.spans()? {
                    let i = offset as usize;
                    dst.write_copy_of_slice(&bytes[i..i + dst.len()]);
                }
            } else {
                target.view.fill(
                    codec
                        .fill_value()
                        .ok_or("missing fill value")?
                        .as_ne_bytes(),
                )?;
            }
            return Ok(());
        }
        self.parts
            .iter()
            .try_for_each(|part| part.gather_into_output(bytes, self.out))
    }

    // Bind only after the source intervals are merged. A scatter may still
    // write each constituent run directly even when the whole view cannot.
    pub(super) fn bind_rows(
        &self,
        range: std::ops::Range<u64>,
        rows: std::ops::Range<usize>,
        stride: u64,
    ) -> Vec<(std::ops::Range<u64>, Self)> {
        let dest = self.project_rows(rows);
        if !dest.parts[0].is_slice()
            && !dest.parts[0].packed_layout(self.out.shape)
            && dest.parts[0].useful_split()
        {
            return dest
                .sparse_windows(range.start, stride, usize::MAX)
                .map(|(r, p)| (r, dest.project_rows(p)))
                .collect();
        }
        vec![(range, dest)]
    }

    fn project_rows(&self, rows: std::ops::Range<usize>) -> Self {
        Self {
            out: self.out,
            parts: vec![self.parts[0].project_rows(rows)],
        }
    }

    pub(super) fn sparse_windows(
        &self,
        offset: u64,
        row_bytes: u64,
        ahead: usize,
    ) -> impl Iterator<Item = (std::ops::Range<u64>, std::ops::Range<usize>)> + '_ {
        let part = &self.parts[0];
        let max_rows = (ahead as u64 / row_bytes).max(1);
        part.source_runs(max_rows).map(move |(row, positions)| {
            let start = offset + row * row_bytes;
            (start..start + positions.len() as u64 * row_bytes, positions)
        })
    }

    pub(super) fn explicit_windows(
        &self,
        window: std::ops::Range<u64>,
        ahead: usize,
        gap: u64,
    ) -> impl Iterator<Item = Result<(std::ops::Range<u64>, Self)>> + '_ {
        use itertools::Either;
        let part = &self.parts[0];
        if let Some(stride) = self.stride()
            && (part.useful_split()
                || part.inner.shape()[part.index_axis()] > (ahead as u64 / stride).max(1))
        {
            return Either::Left(
                self.sparse_windows(window.start, stride, ahead)
                    .map(|(r, p)| Ok((r, self.project_rows(p)))),
            );
        }
        if self.should_split_slice_at_gaps(gap) {
            return Either::Right(Either::Left(self.split_slice_windows(gap).map(
                move |part| {
                    let (local, dest) = part?;
                    Ok((window.start + local.start..window.start + local.end, dest))
                },
            )));
        }
        Either::Right(Either::Right(std::iter::once(Ok((
            window,
            Self {
                out: self.out,
                parts: self.parts.clone(),
            },
        )))))
    }
    pub(super) fn should_split_slice_at_gaps(&self, max_gap: u64) -> bool {
        matches!(self.parts.as_slice(), [part] if part.is_slice() && part.gap_split_axis(self.out.size, max_gap).is_some())
    }

    // Only the in-flight requests need output projections. Keep the trailing
    // axes intact, including small gaps within a plane.
    pub(super) fn split_slice_windows(
        &self,
        max_gap: u64,
    ) -> impl Iterator<Item = Result<(std::ops::Range<u64>, Self)>> {
        let part = &self.parts[0];
        let prefix = part
            .gap_split_axis(self.out.size, max_gap)
            .map_or(0, |axis| axis + 1);
        let starts = ArraySubset::new_with_shape(&part.source.shape()[..prefix]).indices();
        starts.into_iter().flat_map(move |offset| {
            let part = &self.parts[0];
            let cut = |subset: &ArraySubset| {
                ArraySubset::from(subset.start().iter().enumerate().map(|(i, &start)| {
                    let at = start + offset.get(i).copied().unwrap_or(0);
                    let len = if i < prefix { 1 } else { subset.shape()[i] };
                    at..at + len
                }))
            };
            let slice = Projection::new(
                None,
                part.inner.clone(),
                cut(&part.source),
                cut(&part.output),
            );
            Self {
                out: self.out,
                parts: vec![slice],
            }
            .raw_read_windows(true)
        })
    }

    pub(super) fn selected_bytes(&self) -> usize {
        self.parts[0].output.num_elements_usize() * self.out.size
    }

    pub(super) fn read_runs_into(
        self,
        file: &zarrs::filesystem::FilesystemReadHandle,
        chunk_offset: u64,
    ) -> Result<()> {
        use rayon::prelude::*;
        let part = &self.parts[0];
        let size = self.out.size;
        let runs = part
            .source
            .relative_to(part.inner.start())?
            .contiguous_linearised_indices(part.inner.shape())?;
        let run_bytes = runs.contiguous_elements_usize() * size;
        let mut view = self.out.view(part.output.clone())?;
        let read_bytes = run_bytes.min(view.contiguous_bytes_len());
        let mut start = 0;
        // SAFETY: disjoint output regions are split into disjoint slices. Each successful
        // read fills its entire slice. Failure prevents the output from being published.
        unsafe {
            view.for_each_region_mut(|region| -> Result<()> {
                region.par_chunks_mut(read_bytes).enumerate().try_for_each(
                    |(i, dst)| -> Result<()> {
                        let position = start + i * read_bytes;
                        let (index, _) =
                            runs.iter().nth(position / run_bytes).ok_or("invalid run")?;
                        let offset =
                            chunk_offset + index * size as u64 + (position % run_bytes) as u64;
                        file.read_exact_vectored_at(offset, &mut [dst], &[])?;
                        Ok(())
                    },
                )?;
                start += region.len();
                Ok(())
            })
        }
    }

    pub(super) fn partition_slice_across_readers(&mut self, readers: usize) {
        if let [part] = self.parts.as_slice()
            && let Some(parts) = part.partition_across_readers(readers)
        {
            self.parts = parts;
        }
    }

    // Avoid re-reading overlapping dense windows. Keep one window if splitting
    // the indexed batch would return at least as many bytes as its bounds.
    fn separate_windows(&self, local: bool) -> bool {
        if self.parts.len() == 1 {
            return false;
        }
        if self.slices_only() {
            return true;
        }
        if !local {
            return false;
        }
        let bounds = Projection::raw_read_window(&self.parts).num_elements();
        let mut total = 0u64;
        for part in self.parts.iter().filter(|p| p.stride.is_none()) {
            let window = Projection::raw_read_window(std::slice::from_ref(part));
            // A dense request covering the bounds already supplies every
            // sparse consumer, even across planning batches.
            if window.num_elements() == bounds {
                return false;
            }
            total = total.saturating_add(window.num_elements());
        }
        total < bounds
    }

    pub(super) fn raw_read_windows(
        self,
        local: bool,
    ) -> impl ExactSizeIterator<Item = Result<(std::ops::Range<u64>, Self)>> {
        use itertools::Either;
        let windows = if self.separate_windows(local) {
            Either::Left(self.parts.into_iter().map(move |part| Self {
                out: self.out,
                parts: vec![part],
            }))
        } else {
            Either::Right(std::iter::once(self))
        };
        windows.map(|mut dest| {
            let first = dest.parts.first().ok_or("missing projection")?;
            let dims = first.inner.shape();
            let size = dest.out.size as u64;
            let window = Projection::raw_read_window(&dest.parts);
            let local = window.relative_to(first.inner.start())?;
            // raw_read_window spans complete trailing dimensions. The full
            // chunk byte count has already been checked before planning.
            let start = zarrs::array::ravel_indices(local.start(), dims)
                .ok_or("invalid raw window")?
                * size;
            let range = start..start + window.num_elements() * size;
            for part in &mut dest.parts {
                part.inner = window.clone();
            }
            Ok((range, dest))
        })
    }
}

// Mapping details stay here. Both buffered copies and positioned reads use
// byte offsets relative to the beginning of the same merged source range.
pub(super) struct OutputView<'a> {
    view: ArrayBytesFixedDisjointView<'a>,
    rows: &'a [u64],
    reverse: bool,
}

impl OutputView<'_> {
    pub(super) fn span_count_hint(&self) -> usize {
        self.rows.len().max(1)
    }
    pub(super) fn spans(&mut self) -> Result<impl Iterator<Item = (u64, &mut [MaybeUninit<u8>])>> {
        use itertools::Either;
        // SAFETY: the validated output partition is disjoint. Each iteration
        // removes a fresh prefix or suffix from this view.
        let mut dst = unsafe { self.view.as_mut_slice() }.ok_or("non-contiguous output")?;
        if self.rows.is_empty() {
            return Ok(Either::Left(std::iter::once((0, dst))));
        }
        let stride = dst.len() / self.rows.len();
        let base = self.rows[0];
        let reverse = self.reverse;
        Ok(Either::Right(
            self.rows
                .chunk_by(move |a, b| !reverse && *a + 1 == *b)
                .map(move |run| {
                    let n = run.len() * stride;
                    let bytes = std::mem::take(&mut dst);
                    let (piece, rest) = if reverse {
                        let (rest, piece) = bytes.split_at_mut(bytes.len() - n);
                        (piece, rest)
                    } else {
                        bytes.split_at_mut(n)
                    };
                    dst = rest;
                    ((run[0] - base) * stride as u64, piece)
                }),
        ))
    }
}
