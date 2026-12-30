//! A slice or one shared integer vector per projection. Keep source and output
//! regions paired while splitting at inner chunk boundaries.
use super::{Output, Result, RowWindow};
use crate::chunk_item::Indexed;
use itertools::{Either, Itertools};
use std::sync::Arc;
use zarrs::array::{
    ArrayBytes, ArrayBytesTarget, ArrayCodecTraits, ArrayIndices, ArraySubset, ChunkGridTraits,
    ChunkShape, OrthogonalIndex, OrthogonalIndices, chunk_grid::RegularBoundedChunkGrid,
    copy_fill_value_into,
};

#[derive(Debug)]
pub(super) struct Projection {
    pub(super) source: ArraySubset,
    pub(super) output: ArraySubset,
    pub(super) inner: ArraySubset,
    indexed: Option<(Arc<Indexed>, OrthogonalIndex)>,
}

// These are positions in the validated Rust vector, including after splitting.
fn row_position(p: u64) -> usize {
    usize::try_from(p).expect("position in index vector")
}

impl Indexed {
    fn output_position(&self, output: &ArraySubset, p: usize) -> u64 {
        self.positions
            .as_ref()
            .map_or_else(|| output.start()[self.axis] + p as u64, |v| v[p])
    }
}

impl Projection {
    pub(super) fn new(
        index: Option<Arc<Indexed>>,
        inner: ArraySubset,
        source: ArraySubset,
        output: ArraySubset,
    ) -> Self {
        Self {
            source,
            output,
            indexed: index.map(|index| {
                let rows = OrthogonalIndex::Range(0..index.indices.len() as u64);
                (index, rows)
            }),
            inner,
        }
    }

    fn row_positions(rows: &OrthogonalIndex) -> impl ExactSizeIterator<Item = usize> + Clone + '_ {
        match rows {
            OrthogonalIndex::Range(r) => Either::Left(row_position(r.start)..row_position(r.end)),
            OrthogonalIndex::Indices(positions) => {
                Either::Right(positions.iter().map(row_position))
            }
        }
    }

    pub(super) fn split_by_subchunk(
        &self,
        grid: &RegularBoundedChunkGrid,
        shape: &ChunkShape,
        mut add: impl FnMut(ArrayIndices, Self),
    ) -> Result<()> {
        let touched = grid
            .chunks_in_array_subset(&self.source)?
            .ok_or("invalid shard selection")?;
        let Some((index, _)) = &self.indexed else {
            for coord in touched.indices() {
                let inner = grid.subset(&coord)?.ok_or("invalid inner chunk")?;
                let source = inner.overlap(&self.source)?;
                let output = source
                    .relative_to(self.source.start())?
                    .offset(self.output.start())?;
                add(coord, Self::new(None, inner, source, output));
            }
            return Ok(());
        };
        let axis = index.axis;
        let extent = shape[axis];

        // The slices touch the same chunk coordinates for every index group.
        // Leave one slot for the coordinate supplied by the integer axis.
        let mut ranges = touched.to_ranges();
        ranges[axis] = 0..1;
        let sliced = ArraySubset::new_with_ranges(&ranges);
        let indices = OrthogonalIndices::from(Arc::clone(&index.indices));
        for (chunk, rows) in indices.group_positions_by_chunk(extent) {
            for mut coord in sliced.indices() {
                coord[axis] = chunk;
                let inner = grid.subset(&coord)?.ok_or("invalid inner chunk")?;
                add(
                    coord,
                    Self {
                        inner,
                        indexed: Some((Arc::clone(index), rows.clone())),
                        source: self.source.clone(),
                        output: self.output.clone(),
                    },
                );
            }
        }
        Ok(())
    }

    pub(super) fn is_slice(&self) -> bool {
        self.indexed.is_none()
    }

    // Slice a contiguous interval on one axis. Source coordinates are absolute
    // within this chunk, and output positions are relative to the projection.
    fn interval(&self, axis: usize, source: u64, position: u64, len: u64) -> Self {
        let cut = |subset: &ArraySubset, start| {
            ArraySubset::from(subset.start().iter().enumerate().map(|(d, &base)| {
                if d == axis {
                    start..start + len
                } else {
                    base..base + subset.shape()[d]
                }
            }))
        };
        Self::new(
            None,
            self.inner.clone(),
            cut(&self.source, source),
            cut(&self.output, self.output.start()[axis] + position),
        )
    }

    // raw_read_window has already clipped the projection to its inner chunk.
    // A row must be contiguous and all leading coordinates fixed.
    fn row_stride(&self, size: usize) -> Option<u64> {
        let axis = self.indexed.as_ref()?.0.axis;
        if self.inner.shape()[..axis].iter().any(|&n| n != 1)
            || (axis + 1..self.source.shape().len()).any(|d| {
                self.source.start()[d] > self.inner.start()[d]
                    || self.source.start()[d] + self.source.shape()[d]
                        < self.inner.start()[d] + self.inner.shape()[d]
            })
        {
            return None;
        }
        Some(self.inner.shape()[axis + 1..].iter().product::<u64>() * size as u64)
    }

    pub(super) fn raw_runs(
        &self,
        len: u64,
        size: usize,
        single: Option<(u64, u64)>,
    ) -> Box<dyn Iterator<Item = RowWindow> + '_> {
        let Some(stride) = self.row_stride(size) else {
            return Box::new(std::iter::once(RowWindow {
                bytes: 0..len,
                positions: None,
            }));
        };
        let (index, rows) = self.indexed.as_ref().unwrap();
        let origin = self.inner.start()[index.axis];
        if let OrthogonalIndex::Range(r) = rows {
            let input = &index.indices[row_position(r.start)..row_position(r.end)];
            // A walk visiting every requested row must cross every hole.
            // This proof is local to a single projection with the full cap.
            if let Some((gap, limit)) = single
                && len <= limit
                && input
                    .windows(2)
                    .all(|p| p[0].abs_diff(p[1]).saturating_sub(1) <= gap / stride)
            {
                return Box::new(std::iter::once(RowWindow {
                    bytes: 0..len,
                    positions: None,
                }));
            }
            let reverse = input[0] > input[input.len() - 1];
            if input.is_sorted_by(|a, b| if reverse { a >= b } else { a <= b }) {
                let runs = input.chunk_by(|a, b| a.abs_diff(*b) <= 1);
                let mut pos = if reverse { r.end } else { r.start };
                let ordered = if reverse {
                    Either::Left(runs.rev())
                } else {
                    Either::Right(runs)
                };
                return Box::new(ordered.map(move |run| {
                    let first = run[0];
                    let last = run[run.len() - 1];
                    let start = pos;
                    if reverse {
                        pos -= run.len() as u64;
                    } else {
                        pos += run.len() as u64;
                    }
                    RowWindow {
                        bytes: (first.min(last) - origin) * stride
                            ..(first.max(last) - origin + 1) * stride,
                        positions: Some(start.min(pos)..start.max(pos)),
                    }
                }));
            }
        }
        let values = Self::row_positions(rows).map(move |p| index.indices[p] - origin);
        // The occupancy bitmap never costs more than sorting a copy.
        let words = (self.inner.shape()[index.axis] - 1) / 64 + 1;
        let ordered = if words <= values.len() as u64 {
            let mut bits = vec![0u64; row_position(words)];
            for v in values {
                bits[row_position(v / 64)] |= 1 << (v % 64);
            }
            Either::Left(bits.into_iter().enumerate().flat_map(|(i, mut word)| {
                std::iter::from_fn(move || {
                    if word == 0 {
                        return None;
                    }
                    let bit = word.trailing_zeros();
                    word &= word - 1;
                    Some(i as u64 * 64 + u64::from(bit))
                })
            }))
        } else {
            let mut sorted = values.collect::<Vec<_>>();
            sorted.sort_unstable();
            Either::Right(sorted.into_iter())
        };
        // Repeated coordinates and neighbours form one indivisible run.
        let mut values = ordered.peekable();
        Box::new(std::iter::from_fn(move || {
            let first = values.next()?;
            let mut last = first;
            while let Some(value) = values.next_if(|&v| v - last <= 1) {
                last = value;
            }
            Some(RowWindow {
                bytes: first * stride..(last + 1) * stride,
                positions: None,
            })
        }))
    }

    // Only partition a mapping when it spans more than one physical read.
    pub(super) fn split_raw_rows(&self, size: usize, plan: &[(usize, RowWindow)]) -> Vec<Self> {
        let (index, rows) = self.indexed.as_ref().unwrap();
        let stride = self.row_stride(size).unwrap();
        let origin = self.inner.start()[index.axis];
        let mut groups = Vec::new();
        if plan[0].1.positions.is_none() {
            groups.resize_with(plan.len(), Vec::new);
            for p in Self::row_positions(rows) {
                let offset = (index.indices[p] - origin) * stride;
                groups[plan.partition_point(|(_, w)| w.bytes.end <= offset)].push(p as u64);
            }
        }
        let mut groups = groups.into_iter();
        let mut bounds = self.inner.to_ranges();
        plan.iter()
            .map(|(_, window)| {
                let positions = match &window.positions {
                    Some(range) => OrthogonalIndex::Range(range.clone()),
                    None => OrthogonalIndex::Indices(groups.next().unwrap().into()),
                };
                bounds[index.axis] =
                    origin + window.bytes.start / stride..origin + window.bytes.end / stride;
                Self {
                    inner: ArraySubset::new_with_ranges(&bounds),
                    indexed: Some((Arc::clone(index), positions)),
                    source: self.source.clone(),
                    output: self.output.clone(),
                }
            })
            .collect()
    }

    // Decide how to represent the selection before coalescing physical reads.
    pub(super) fn sparse_slices(
        &self,
        inner: &[u64],
        size: usize,
        min_avg_gap: u64,
    ) -> Option<Vec<Self>> {
        let (index, _) = self.indexed.as_ref()?;
        let axis = index.axis;
        let shape = self.source.shape();
        if index.positions.is_some()
            || shape[..axis].iter().any(|&n| n != 1)
            || shape[axis + 1..] != self.inner.shape()[axis + 1..]
        {
            return None;
        }
        let indices = &index.indices;
        let count = indices.len() as u64;
        let gap_elements = (index.bounds.end - index.bounds.start).checked_sub(count)?;
        // Each trailing tile gets a projection. Measure the holes in one tile.
        let stride = inner[axis + 1..].iter().product::<u64>() * size as u64;
        let skipped_bytes = gap_elements.checked_mul(stride)?;
        // Bound descriptor overhead even when the split threshold is zero.
        let descriptor_size = size_of::<Self>() as u64;
        if count < 2 || skipped_bytes <= descriptor_size.saturating_mul(count - 1) {
            return None;
        }
        // Only a discontinuity creates another slice. Count actual gaps
        // while checking strict order, before allocating any slices.
        let mut gaps = 0;
        for pair in indices.windows(2) {
            let distance = pair[1].checked_sub(pair[0])?;
            if distance == 0 {
                return None;
            }
            gaps += u64::from(distance > 1);
        }
        if skipped_bytes <= min_avg_gap.saturating_mul(gaps) {
            return None;
        }
        let mut position = 0;
        Some(
            indices
                .chunk_by(|a, b| *b == *a + 1)
                .map(|run| {
                    let len = run.len() as u64;
                    let part = self.interval(axis, run[0], position, len);
                    position += len;
                    part
                })
                .collect(),
        )
    }

    // Work outwards in C order. Once a gap exceeds the limit, all outer
    // transitions are at least as large. Keep the smaller inner gaps together.
    pub(super) fn gap_split_axis(&self, size: usize, max_gap: u64) -> Option<usize> {
        let mut stride = size as u64;
        let mut gap = 0;
        for (axis, (&width, &selected)) in self
            .inner
            .shape()
            .iter()
            .zip(self.source.shape())
            .enumerate()
            .rev()
        {
            if selected > 1 && gap > max_gap {
                return Some(axis);
            }
            gap += (width - selected) * stride;
            stride *= width;
        }
        None
    }

    pub(super) fn partition_across_readers(&self, readers: usize) -> Option<Vec<Self>> {
        if !self.is_slice() || readers == 1 {
            return None;
        }
        let shape = self.source.shape();
        let axis = shape.iter().position(|&n| n > 1)?;
        if shape[axis + 1..] == self.inner.shape()[axis + 1..] {
            return None;
        }
        let step = shape[axis].div_ceil(readers as u64);
        let parts = (0..shape[axis]).step_by(row_position(step)).map(|start| {
            self.interval(
                axis,
                self.source.start()[axis] + start,
                start,
                step.min(shape[axis] - start),
            )
        });
        Some(parts.collect())
    }

    pub(super) fn is_whole_slice(&self) -> bool {
        self.source == self.inner
    }

    pub(super) fn output_is_contiguous(&self, shape: &[u64]) -> bool {
        self.output
            .contiguous_linearised_indices(shape)
            .is_ok_and(|runs| runs.len() == 1)
    }

    // Keep absolute coordinates for gathering. Only the file offset is chunk-local.
    pub(super) fn raw_read_window(parts: &[Self]) -> ArraySubset {
        let first = &parts[0];
        let mut trailing = false;
        let ranges = first.inner.shape().iter().enumerate().map(|(axis, &len)| {
            let origin = first.inner.start()[axis];
            let end = origin + len;
            if trailing {
                return origin..end;
            }
            let bounds = |part: &Self| {
                if let Some((index, rows)) = &part.indexed
                    && index.axis == axis
                {
                    let rows = Self::row_positions(rows);
                    if rows.len() == index.indices.len() {
                        return index.bounds.clone();
                    }
                    // A shard group can contain repeated or unordered positions.
                    return rows.fold(end..origin, |bounds, p| {
                        let i = index.indices[p];
                        bounds.start.min(i)..bounds.end.max(i + 1)
                    });
                }
                let start = part.source.start()[axis];
                start.max(origin)..(start + part.source.shape()[axis]).min(end)
            };
            let mut range = bounds(first);
            for part in &parts[1..] {
                let other = bounds(part);
                range.start = range.start.min(other.start);
                range.end = range.end.max(other.end);
            }
            trailing = range.end - range.start > 1;
            range
        });
        ArraySubset::from(ranges)
    }

    pub(super) fn whole_chunk_destination(&self) -> Option<ArraySubset> {
        let inner = &self.inner;
        let Some((index, rows)) = &self.indexed else {
            return (self.source == *inner).then(|| self.output.clone());
        };
        let rows = Self::row_positions(rows);
        let axis = index.axis;
        if rows.len() as u64 != inner.shape()[axis] || !inner.inbounds(&self.source) {
            return None;
        }
        let position = |p| index.output_position(&self.output, p);
        let first = position(rows.clone().next()?);
        if !rows.enumerate().all(|(i, p)| {
            index.indices[p] == inner.start()[axis] + i as u64 && position(p) == first + i as u64
        }) {
            return None;
        }
        let mut start = self.output.start().to_vec();
        for (d, offset) in start.iter_mut().enumerate() {
            *offset += inner.start()[d] - self.source.start()[d];
        }
        start[axis] = first;
        ArraySubset::new_with_start_shape(start, inner.shape()).ok()
    }

    pub(super) fn gather_into_output(&self, bytes: Option<&[u8]>, out: Output<'_>) -> Result<()> {
        let inner = &self.inner;
        let Some((index, rows)) = &self.indexed else {
            let mut target = ArrayBytesTarget::Fixed(out.view(self.output.clone())?);
            let Some(bytes) = bytes else {
                return copy_fill_value_into(
                    out.codec.data_type(),
                    out.codec.fill_value().ok_or("missing fill value")?,
                    &mut target,
                );
            };
            let runs = self
                .source
                .relative_to(inner.start())?
                .contiguous_linearised_indices(inner.shape())?;
            return ArrayBytes::new_flen(bytes).extract_runs_into(&runs, &mut target);
        };
        let size = out.size;
        let fill = if bytes.is_none() {
            let value = out
                .codec
                .fill_value()
                .ok_or("missing fill value")?
                .as_ne_bytes();
            if value.len() != size {
                return Err("invalid fill value size".into());
            }
            Some(value)
        } else {
            None
        };
        let output = out.data;
        let axis = index.axis;
        let mut ranges = inner.overlap(&self.source)?.to_ranges();
        // Iterate once per contiguous span on the last axis. The indexed
        // coordinate is supplied by the row vector, even on the last axis.
        ranges[axis].end = ranges[axis].start + 1;
        let last = ranges.len() - 1;
        let width = usize::try_from(ranges[last].end - ranges[last].start)
            .map_err(|_| "index exceeds platform size")?
            * size;
        ranges[last].end = ranges[last].start + 1;
        let src_stride = inner.shape()[axis + 1..].iter().product::<u64>();
        let dst_stride = out.shape[axis + 1..].iter().product::<u64>();
        let points = ArraySubset::new_with_ranges(&ranges);
        let src = points
            .relative_to(inner.start())?
            .linearised_indices(inner.shape())?;
        let mut output_ranges = points
            .relative_to(self.source.start())?
            .offset(self.output.start())?
            .to_ranges();
        // When each vector contributes one element per index in output order,
        // gather all vectors into the same disjoint view.
        if let Some(bytes) = bytes
            && width == size
            && points.shape()[axis + 1..].iter().all(|&n| n == 1)
            && index.positions.is_none()
            && let OrthogonalIndex::Range(rows) = rows
        {
            let start = self.output.start()[axis];
            output_ranges[axis] = start + rows.start..start + rows.end;
            let subset = ArraySubset::new_with_ranges(&output_ranges);
            let mut view = out.view(subset)?;
            let indices = &index.indices[row_position(rows.start)..row_position(rows.end)];
            let base = inner.start()[axis];
            let positions = |offset: u64| {
                indices
                    .iter()
                    .map(move |&i| offset + (i - base) * src_stride)
            };
            return match src.iter().exactly_one() {
                Ok(offset) => view.gather_elements_from_slice(positions(offset), bytes),
                Err(offsets) => view.gather_elements_from_slice(offsets.flat_map(positions), bytes),
            };
        }
        // The vector supplies each destination coordinate on the indexed axis.
        output_ranges[axis] = 0..1;
        let dst = ArraySubset::new_with_ranges(&output_ranges).linearised_indices(out.shape)?;
        for (src, dst) in src.iter().zip(dst.iter()) {
            for p in Self::row_positions(rows) {
                let from = index.indices[p] - inner.start()[axis];
                let to = index.output_position(&self.output, p);
                let a = usize::try_from(src + from * src_stride)
                    .map_err(|_| "index exceeds platform size")?
                    * size;
                let b = usize::try_from(dst + to * dst_stride)
                    .map_err(|_| "index exceeds platform size")?
                    * size;

                // SAFETY: zarr projections partition the output. Within a projection
                // each position occurs once and jobs partition the other axes.
                let target =
                    unsafe { output.get_mut(b..b + width) }.ok_or("invalid result size")?;
                if let Some(bytes) = bytes {
                    zarrs_codec::write_copy_of_slice(
                        target,
                        bytes.get(a..a + width).ok_or("invalid decoded size")?,
                    );
                } else if let Some(fill) = fill {
                    for element in target.chunks_exact_mut(size) {
                        zarrs_codec::write_copy_of_slice(element, fill);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_gap_is_measured_in_bytes_before_widening() {
        let make = |width| {
            Projection::new(
                None,
                ArraySubset::new_with_shape(vec![64, width]),
                ArraySubset::new_with_ranges(&[0..64, 2..3]),
                ArraySubset::new_with_shape(vec![64, 1]),
            )
        };
        let wide = make(1 << 20);
        assert_eq!(wide.gap_split_axis(1, 16384), Some(0));
        let ordinary = make(2048);
        let gap = 2047 * 4;
        assert_eq!(ordinary.gap_split_axis(4, gap), None);
        assert_eq!(ordinary.gap_split_axis(4, gap - 1), Some(0));
        assert_eq!(ordinary.partition_across_readers(8).unwrap().len(), 8);
    }

    #[test]
    fn small_row_gaps_stay_together_within_separated_planes() {
        let part = Projection::new(
            None,
            ArraySubset::new_with_shape([4, 17, 8]),
            ArraySubset::new_with_ranges(&[0..4, 3..5, 2..3]),
            ArraySubset::new_with_shape([4, 2, 1]),
        );
        // Seven skipped elements between rows and 127 between planes.
        assert_eq!(part.gap_split_axis(4, 27), Some(1));
        assert_eq!(part.gap_split_axis(4, 28), Some(0));
        assert_eq!(part.gap_split_axis(4, 508), None);
    }

    #[test]
    fn sharded_windows_use_only_the_positions_in_each_chunk() {
        let shape = vec![4u64.try_into().unwrap(), 8u64.try_into().unwrap()];
        let grid = RegularBoundedChunkGrid::new(vec![8, 8], shape.clone()).unwrap();
        let indices = Indexed {
            axis: 0,
            indices: Arc::new(vec![6, 1, 5, 6]),
            bounds: 1..7,
            positions: None,
        };
        let full = ArraySubset::new_with_shape(vec![8, 8]);
        let indexed = Projection::new(
            Some(Arc::new(indices)),
            full.clone(),
            full.clone(),
            ArraySubset::new_with_shape(vec![4, 8]),
        );
        let slice = Projection::new(
            None,
            full,
            ArraySubset::new_with_ranges(&[4..5, 0..8]),
            ArraySubset::new_with_ranges(&[4..5, 0..8]),
        );
        let mut parts = Vec::new();
        for projection in [indexed, slice] {
            projection
                .split_by_subchunk(&grid, &shape, |coord, part| {
                    if coord[0] == 1 {
                        parts.push(part);
                    }
                })
                .unwrap();
        }
        let window = Projection::raw_read_window(&parts[..1]);
        assert_eq!(window.to_ranges(), [5..7, 0..8]);
        assert_eq!(
            window.relative_to(parts[0].inner.start()).unwrap().start(),
            &[1, 0]
        );
        assert_eq!(
            Projection::raw_read_window(&parts).to_ranges(),
            [4..7, 0..8]
        );
    }

    #[test]
    fn sparse_intervals_preserve_offsets_and_run_lengths() {
        let project = |values: Vec<u64>, positions: Option<Vec<u64>>| {
            let count = values.len() as u64;
            let index = Indexed {
                axis: 1,
                bounds: *values.iter().min().unwrap()..*values.iter().max().unwrap() + 1,
                indices: Arc::new(values),
                positions,
            };
            Projection::new(
                Some(Arc::new(index)),
                ArraySubset::new_with_shape(vec![4, 100, 1024]),
                ArraySubset::new_with_ranges(&[2..3, 0..100, 0..1024]),
                ArraySubset::new_with_ranges(&[3..4, 7..7 + count, 0..1024]),
            )
        };
        let part = project(vec![2, 3, 80], None);
        let full = &[4, 100, 1024];
        // The same outer rows span just one element in each column tile.
        assert!(part.sparse_slices(&[4, 100, 1], 4, 0).is_none());
        let runs = part.sparse_slices(full, 4, 0).unwrap();
        assert_eq!(runs.len(), 2);
        assert!(runs.iter().all(Projection::is_slice));
        assert_eq!(runs[0].source.to_ranges(), [2..3, 2..4, 0..1024]);
        assert_eq!(runs[0].output.to_ranges(), [3..4, 7..9, 0..1024]);
        assert_eq!(runs[1].source.to_ranges(), [2..3, 80..81, 0..1024]);
        assert_eq!(runs[1].output.to_ranges(), [3..4, 9..10, 0..1024]);
        assert!(part.sparse_slices(full, 4, u64::MAX).is_none());
        // Two adjacent pairs separated by 96 KiB of unselected values.
        // Count the one gap, even though there are three adjacent pairs of indices.
        let pairs = project(vec![2, 3, 28, 29], None);
        let runs = pairs.sparse_slices(full, 4, 65536).unwrap();
        assert_eq!(runs.len(), 2);
        assert!(pairs.sparse_slices(full, 4, 98304).is_none());
        // Longer runs do not dilute the 96 KiB gap across neighboring indices.
        let longer = project(vec![2, 3, 4, 5, 30, 31, 32, 33], None);
        assert_eq!(longer.sparse_slices(full, 4, 64 << 10).unwrap().len(), 2);
        // The same 56 KiB hole can produce one vector or two slices.
        let gap56 = project(vec![2, 3, 18, 19], None);
        assert!(gap56.sparse_slices(full, 4, 64 << 10).is_none());
        assert_eq!(gap56.sparse_slices(full, 4, 16 << 10).unwrap().len(), 2);
        // A single missing 4-byte value cannot pay for a descriptor.
        assert!(
            project(vec![2, 4], None)
                .sparse_slices(&[4, 100, 1], 4, 0)
                .is_none()
        );
        // Unequal gaps of 32 and 96 KiB average exactly 64 KiB.
        let uneven = project(vec![2, 11, 36], None);
        assert!(uneven.sparse_slices(full, 4, 65536).is_none());
        assert_eq!(uneven.sparse_slices(full, 4, 65535).unwrap().len(), 3);
        for v in [vec![2, 2, 80], vec![2, 80, 3]] {
            assert!(project(v, None).sparse_slices(full, 4, 0).is_none());
        }
        assert!(
            project(vec![2, 3, 80], Some(vec![0, 2, 1]))
                .sparse_slices(full, 4, 0)
                .is_none()
        );
    }
}
