//! Plan fixed-size projections as one consumer per storage key and per inner chunk.
use super::{ChunkReader, ReadSession, Result};
use std::{collections::BTreeMap, mem::MaybeUninit};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits, ArrayIndices, ArraySubset,
    ChunkShape, CodecChainBound, copy_fill_value_into,
};
use zarrs::storage::StoreKey;

mod projection;
use projection::{Projection, Run};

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
pub(super) struct Output<'a> {
    data: UnsafeCellSlice<'a, MaybeUninit<u8>>,
    shape: &'a [u64],
    size: usize,
    codec: &'a CodecChainBound,
}
pub(super) struct Destination<'a> {
    out: Output<'a>,
    /// The part of the chunk held by the decoded bytes. It contains every run.
    inner: ArraySubset,
    parts: Vec<Projection>,
    /// Read each run of this axis on its own. There is a single part.
    split_rows: Option<usize>,
}

/// The cost of describing one raw range. Skipping fewer bytes is not worth it.
const DESCRIPTION_BYTES: u64 = size_of::<(std::ops::Range<u64>, RawRead<'_>)>() as u64;

/// What to do with the bytes of one raw range.
pub(super) enum RawRead<'a> {
    /// They are contiguous in the output, from this byte. A selection can have
    /// millions of these, so nothing else is kept.
    Copy(Output<'a>, u64),
    Gather(Destination<'a>),
}

impl<'a> RawRead<'a> {
    fn new(dest: Destination<'a>) -> Result<Self> {
        if !dest.contiguous_slice() {
            return Ok(Self::Gather(dest));
        }
        let start = dest.parts[0].output_start().ok_or("not a slice")?;
        let offset = dest.out.byte_offset(&start)?;
        Ok(Self::Copy(dest.out, offset))
    }

    pub(super) fn destination(self) -> Result<Destination<'a>> {
        match self {
            Self::Gather(dest) => Ok(dest),
            Self::Copy(..) => Err("not a decoded chunk".into()),
        }
    }

    /// The output of `len` contiguous bytes.
    pub(super) fn target(&mut self, len: usize) -> Option<&mut [MaybeUninit<u8>]> {
        let Self::Copy(out, start) = self else {
            return None;
        };
        let start = usize::try_from(*start).ok()?;
        // SAFETY: validate_output_partition proves disjointness before submission.
        // Every selected element belongs to a single raw read.
        unsafe { out.data.get_mut(start..start.checked_add(len)?) }
    }

    /// Consume the bytes of the range, or `len` bytes of missing data.
    pub(super) fn consume(mut self, len: u64, bytes: Option<&[u8]>) -> Result<()> {
        let (out, start) = match self {
            Self::Gather(dest) => return dest.consume_decoded_chunk(bytes),
            Self::Copy(out, start) => (out, start),
        };
        if let Some(bytes) = bytes {
            let target = self.target(bytes.len()).ok_or("invalid result size")?;
            zarrs_codec::write_copy_of_slice(target, bytes);
            return Ok(());
        }
        let shape = [(out.data.len() / out.size) as u64];
        let elements = ArraySubset::new_with_start_shape(
            vec![start / out.size as u64],
            vec![len / out.size as u64],
        )?;
        // SAFETY: as in `target`.
        let view =
            unsafe { ArrayBytesFixedDisjointView::new(out.data, out.size, &shape, elements) }?;
        copy_fill_value_into(
            out.codec.data_type(),
            out.codec.fill_value().ok_or("missing fill value")?,
            &mut ArrayBytesTarget::Fixed(view),
        )?;
        Ok(())
    }
}

impl<'a> Output<'a> {
    fn byte_offset(&self, start: &[u64]) -> Result<u64> {
        let index = zarrs::array::ravel_indices(start, self.shape).ok_or("invalid output")?;
        Ok(index * self.size as u64)
    }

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
            let part = Projection::new(&item);
            if let Some((key, shape, dest)) = requests.last_mut()
                && *key == item.key
            {
                if *shape != item.shape {
                    return Err("inconsistent chunk shape".into());
                }
                dest.parts.push(part);
            } else {
                super::chunk_byte_len(&item.shape, size)?;
                let chunk: &[u64] = bytemuck::must_cast_slice(&item.shape);
                let inner = ArraySubset::new_with_shape(chunk);
                requests.push((
                    item.key,
                    item.shape,
                    Destination {
                        out,
                        inner,
                        parts: vec![part],
                        split_rows: None,
                    },
                ));
            }
        }
        self.read_chunks(session, requests).await
    }
}
impl<'env> Destination<'env> {
    pub(super) fn single_slice_covers_shard(&self) -> Option<bool> {
        match self.parts.as_slice() {
            [part] if part.is_slice() => Some(part.is_whole_slice(&self.inner)),
            _ => None,
        }
    }

    pub(super) fn needs_full_remote_chunk(&self) -> bool {
        !self.slices_only()
            || self
                .parts
                .iter()
                .all(|part| part.is_whole_slice(&self.inner))
    }

    pub(super) fn split_by_subchunk(&self, inner: &ChunkShape) -> BTreeMap<ArrayIndices, Self> {
        let mut groups = BTreeMap::new();
        for part in &self.parts {
            part.split_by_subchunk(inner, |coord, part| {
                let group = groups.entry(coord).or_insert_with_key(|coord| {
                    let chunk = coord.iter().zip(inner);
                    Self {
                        out: self.out,
                        inner: ArraySubset::from(
                            chunk.map(|(i, n)| i * n.get()..(i + 1) * n.get()),
                        ),
                        parts: Vec::new(),
                        split_rows: self.split_rows,
                    }
                });
                group.parts.push(part);
            });
        }
        groups
    }
    /// The output of a whole inner chunk, if it can be written in place.
    pub(super) fn whole_chunk_view(&self) -> Result<Option<ArrayBytesFixedDisjointView<'env>>> {
        let [part] = self.parts.as_slice() else {
            return Ok(None);
        };
        let subset = part.whole_chunk_destination(&self.inner);
        subset.map(|subset| self.out.view(subset)).transpose()
    }
    pub(super) fn decode_target(&self) -> Result<Option<ArrayBytesTarget<'env>>> {
        Ok(self.whole_chunk_view()?.map(ArrayBytesTarget::Fixed))
    }
    pub(super) fn contiguous_slice(&self) -> bool {
        matches!(self.parts.as_slice(), [part] if part.is_whole_slice(&self.inner)
            && part.output_is_contiguous(self.out.shape))
    }

    pub(super) fn slices_only(&self) -> bool {
        self.parts.iter().all(Projection::is_slice)
    }
    pub(super) fn split_sparse_rows(&mut self, inner: &ChunkShape, min_avg_gap: u64) {
        if let [part] = self.parts.as_slice() {
            let tile = bytemuck::must_cast_slice(inner);
            // Two separate limits. The setting trades requests for bytes.
            let min_gap = min_avg_gap.max(DESCRIPTION_BYTES);
            self.split_rows = part.sparse_axis(&self.inner, tile, self.out.size, min_gap);
        }
    }

    fn row_slice(&self, axis: usize, run: Run) -> Self {
        let part = self.parts[0].with_run(axis, run);
        Self {
            out: self.out,
            inner: part.source(),
            parts: vec![part],
            split_rows: None,
        }
    }

    /// The byte ranges of a raw inner chunk, relative to its start.
    pub(super) fn raw_reads(self) -> Result<Vec<(std::ops::Range<u64>, RawRead<'env>)>> {
        let Some(axis) = self.split_rows else {
            let windows = self.raw_read_windows();
            return windows
                .map(|window| window.and_then(|(range, dest)| Ok((range, RawRead::new(dest)?))))
                .collect();
        };
        let runs = self.parts[0].runs(axis);
        let longest = *runs.iter().max_by_key(|run| run.len).ok_or("empty rows")?;
        let dims = self.inner.shape();
        let first = self.inner.start()[axis];
        let stride = dims[axis + 1..].iter().product::<u64>() * self.out.size as u64;
        // The leading axes select a single coordinate. Find its offset once.
        let corner = self
            .row_slice(
                axis,
                Run {
                    source: first,
                    ..longest
                },
            )
            .inner;
        let corner = corner.relative_to(self.inner.start())?;
        let start = zarrs::array::ravel_indices(corner.start(), dims)
            .ok_or("invalid raw window")?
            * self.out.size as u64;
        // If the longest run is contiguous in the output, then all of them are.
        let slice = self.row_slice(axis, longest);
        let contiguous = slice.contiguous_slice();
        let out = self.out;
        let origin = slice.parts[0].output_start().ok_or("not a slice")?;
        let output_stride = out.shape[axis + 1..].iter().product::<u64>() * out.size as u64;
        let origin = out.byte_offset(&origin)?;
        runs.into_iter()
            .map(|run| {
                let start = start + (run.source - first) * stride;
                let range = start..start + run.len * stride;
                if !contiguous {
                    return Ok((range, RawRead::new(self.row_slice(axis, run))?));
                }
                let offset = origin + run.output * output_stride;
                let offset = offset - longest.output * output_stride;
                Ok((range, RawRead::Copy(out, offset)))
            })
            .collect()
    }

    pub(super) fn should_split_slice_at_gaps(&self, max_gap: u64) -> bool {
        matches!(self.parts.as_slice(), [part] if part.is_slice() && part.gap_split_axis(&self.inner, self.out.size, max_gap).is_some())
    }

    // Only the in-flight requests need output projections. Keep the trailing
    // axes intact, including small gaps within a plane.
    pub(super) fn split_slice_windows(
        self,
        max_gap: u64,
    ) -> impl Iterator<Item = Result<(std::ops::Range<u64>, Self)>> {
        let part = &self.parts[0];
        let prefix = part
            .gap_split_axis(&self.inner, self.out.size, max_gap)
            .map_or(0, |axis| axis + 1);
        let starts = ArraySubset::new_with_shape(&part.shape()[..prefix]).indices();
        starts.into_iter().flat_map(move |offset| {
            Self {
                out: self.out,
                inner: self.inner.clone(),
                parts: vec![self.parts[0].single_steps(&offset)],
                split_rows: None,
            }
            .raw_read_windows()
        })
    }

    pub(super) fn selected_bytes(&self) -> usize {
        self.parts
            .iter()
            .map(Projection::num_elements)
            .sum::<usize>()
            * self.out.size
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
            .source()
            .relative_to(self.inner.start())?
            .contiguous_linearised_indices(self.inner.shape())?;
        let run_bytes = runs.contiguous_elements_usize() * size;
        let mut view = self.out.view(part.output().ok_or("not a slice")?)?;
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
            && let Some(parts) = part.partition_across_readers(&self.inner, readers)
        {
            self.parts = parts;
        }
    }

    // A raw slice can have its own range. Other destinations share a single window.
    pub(super) fn raw_read_windows(
        self,
    ) -> impl ExactSizeIterator<Item = Result<(std::ops::Range<u64>, Self)>> {
        use itertools::Either;
        let windows = if self.slices_only() {
            Either::Left(self.parts.into_iter().map(move |part| Self {
                out: self.out,
                inner: self.inner.clone(),
                parts: vec![part],
                split_rows: None,
            }))
        } else {
            Either::Right(std::iter::once(self))
        };
        windows.map(|mut dest| {
            let dims = dest.inner.shape();
            let size = dest.out.size as u64;
            let window = Projection::raw_read_window(&dest.inner, &dest.parts);
            let local = window.relative_to(dest.inner.start())?;
            // raw_read_window spans complete trailing dimensions. The full
            // chunk byte count has already been checked before planning.
            let start = zarrs::array::ravel_indices(local.start(), dims)
                .ok_or("invalid raw window")?
                * size;
            let range = start..start + window.num_elements() * size;
            dest.inner = window;
            Ok((range, dest))
        })
    }
    pub(super) fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<()> {
        self.parts
            .iter()
            .try_for_each(|part| part.gather_into_output(decoded, &self.inner, self.out))
    }
}
