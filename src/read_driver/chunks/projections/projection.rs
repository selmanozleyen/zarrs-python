//! A slice or one shared integer vector per projection. Keep source and output
//! regions paired while splitting at inner chunk boundaries.
use super::{Output, Result};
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
        // At most count - 1 breaks are possible. Equality still needs the exact count.
        if skipped_bytes <= min_avg_gap.saturating_mul(count - 1) {
            let mut breaks = 0u64;
            for pair in indices.windows(2) {
                breaks += u64::from(pair[1].checked_sub(pair[0]) != Some(1));
            }
            if skipped_bytes <= min_avg_gap.saturating_mul(breaks) {
                return None;
            }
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

    pub(super) fn should_split_slice_at_gaps(&self, size: usize, max_gap: u64) -> bool {
        let shape = self.source.shape();
        let Some(axis) = shape.iter().position(|&n| n > 1) else {
            return false;
        };
        let gap_elements = self.inner.shape()[axis + 1..]
            .iter()
            .zip(&shape[axis + 1..])
            .fold(0u64, |n, (&width, &selected)| {
                n * width + (width - selected)
            });
        gap_elements * size as u64 > max_gap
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
        assert!(wide.should_split_slice_at_gaps(1, 16384));
        let ordinary = make(2048);
        let gap = 2047 * 4;
        assert!(!ordinary.should_split_slice_at_gaps(4, gap));
        assert!(ordinary.should_split_slice_at_gaps(4, gap - 1));
        assert_eq!(ordinary.partition_across_readers(8).unwrap().len(), 8);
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
        for values in [[2, 80, 3], [2, 2, 80], [80, 3, 2]] {
            let part = project(values.to_vec(), None);
            let runs = part.sparse_slices(full, 4, 64 << 10).unwrap();
            assert_eq!(runs.len(), values.len());
            for (position, (run, row)) in runs.iter().zip(values).enumerate() {
                let slot = 7 + position as u64;
                assert_eq!(run.source.to_ranges(), [2..3, row..row + 1, 0..1024]);
                assert_eq!(run.output.to_ranges(), [3..4, slot..slot + 1, 0..1024]);
            }
        }
        // Two breaks share the same 96 KiB estimate. Equality keeps the vector.
        let unordered = project(vec![28, 2, 4], None);
        assert!(unordered.sparse_slices(full, 4, 48 << 10).is_none());
        assert_eq!(
            unordered
                .sparse_slices(full, 4, (48 << 10) - 1)
                .unwrap()
                .len(),
            3
        );
        // With 64 KiB rows the estimate equals the two-break upper bound.
        // [0, 1, 4] has only one actual break, so it must still split.
        let split = |values, threshold| project(values, None).sparse_slices(full, 64, threshold);
        let runs = split(vec![0, 1, 4], 64 << 10).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].output.to_ranges(), [3..4, 7..9, 0..1024]);
        assert_eq!(runs[1].output.to_ranges(), [3..4, 9..10, 0..1024]);
        assert!(split(vec![4, 1, 0], 64 << 10).is_none());
        assert!(split(vec![1, 2, 4, 5], 64 << 10).is_none());
        let repeated = vec![8, 9, 1, 2, 8, 9];
        for threshold in [0, 64 << 10] {
            let runs = split(repeated.clone(), threshold).unwrap();
            assert_eq!(runs.len(), 3);
            for (i, row) in [8, 1, 8].into_iter().enumerate() {
                let slot = 7 + 2 * i as u64;
                assert_eq!(runs[i].source.to_ranges(), [2..3, row..row + 2, 0..1024]);
                assert_eq!(runs[i].output.to_ranges(), [3..4, slot..slot + 2, 0..1024]);
            }
        }
        assert!(split(repeated, u64::MAX).is_none());
        // Repetitions can make the request longer than its bounding span.
        assert!(
            project(vec![2, 2, 3], None)
                .sparse_slices(full, 4, 0)
                .is_none()
        );
        assert!(
            project(vec![2, 3, 80], Some(vec![0, 2, 1]))
                .sparse_slices(full, 4, 0)
                .is_none()
        );
    }
}
