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

#[derive(Debug, Clone)]
pub(super) struct Projection {
    pub(super) source: ArraySubset,
    pub(super) output: ArraySubset,
    pub(super) inner: ArraySubset,
    pub(super) stride: Option<u64>,
    indexed: Option<(Arc<Indexed>, OrthogonalIndex)>,
}

// These are positions in the validated Rust vector, including after splitting.
fn row_position(p: u64) -> usize {
    usize::try_from(p).expect("position in index vector")
}

impl Indexed {
    fn output_position(&self, output: &ArraySubset, p: usize) -> u64 {
        if self.reverse {
            // The complete reverse permutation was verified by indexed_axis.
            return output.start()[self.axis] + (output.shape()[self.axis] - 1 - p as u64);
        }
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
            stride: None,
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
                        stride: self.stride,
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

    fn cut(subset: &ArraySubset, axis: usize, start: u64, len: u64) -> ArraySubset {
        ArraySubset::from(subset.start().iter().enumerate().map(|(d, &base)| {
            if d == axis {
                start..start + len
            } else {
                base..base + subset.shape()[d]
            }
        }))
    }

    // Slice a contiguous interval on one axis. Source coordinates are absolute
    // within this chunk, and output positions are relative to the projection.
    fn interval(&self, axis: usize, source: u64, position: u64, len: u64) -> Self {
        Self::new(
            None,
            self.inner.clone(),
            Self::cut(&self.source, axis, source, len),
            Self::cut(
                &self.output,
                axis,
                self.output.start()[axis] + position,
                len,
            ),
        )
    }

    // Decide how to represent the selection before coalescing physical reads.
    pub(super) fn sparse_row_bytes(
        &self,
        inner: &[u64],
        size: usize,
        min_avg_gap: u64,
    ) -> Option<u64> {
        let (index, _) = self.indexed.as_ref()?;
        let axis = index.axis;
        let shape = self.source.shape();
        if shape[..axis].iter().any(|&n| n != 1)
            || shape[axis + 1..] != self.inner.shape()[axis + 1..]
        {
            return None;
        }
        let indices = &index.indices;
        let count = indices.len() as u64;
        let gap_elements = (index.bounds.end - index.bounds.start).checked_sub(count)?;
        // Each trailing tile gets a projection. Measure the holes in one tile.
        let stride = inner[axis + 1..]
            .iter()
            .try_fold(size as u64, |n, &d| n.checked_mul(d))?;
        let skipped_bytes = gap_elements.checked_mul(stride)?;
        if count < 2 || skipped_bytes == 0 {
            return None;
        }
        // At most count - 1 boundaries. Equality still needs the exact count.
        if skipped_bytes <= min_avg_gap.saturating_mul(count - 1) {
            let breaks = indices
                .windows(2)
                .filter(|p| p[1].checked_sub(p[0]) != Some(1))
                .count() as u64;
            if skipped_bytes <= min_avg_gap.saturating_mul(breaks) {
                return None;
            }
        }
        Some(stride)
    }

    // Grouping by inner chunk has already clipped the mapping. Consecutive
    // positions are required as well as consecutive coordinates. Revisited
    // chunks may have non-contiguous positions in the original mapping.
    pub(super) fn source_runs(
        &self,
        max_rows: u64,
    ) -> impl Iterator<Item = (u64, std::ops::Range<usize>)> + '_ {
        let (index, rows) = self.indexed.as_ref().expect("eligible integer selection");
        let mut positions = Self::row_positions(rows).peekable();
        std::iter::from_fn(move || {
            let first = positions.next()?;
            let mut end = first + 1;
            while ((end - first) as u64) < max_rows
                && positions
                    .next_if(|&p| p == end && index.indices[p] == index.indices[p - 1] + 1)
                    .is_some()
            {
                end += 1;
            }
            Some((
                index.indices[first] - self.inner.start()[index.axis],
                first..end,
            ))
        })
    }

    pub(super) fn project_rows(&self, rows: std::ops::Range<usize>) -> Self {
        let (index, _) = self.indexed.as_ref().expect("eligible integer selection");
        let axis = index.axis;
        let start = index.indices[rows.start];
        let count = index.indices[rows.end - 1] - start + 1;
        let inner = Self::cut(&self.inner, axis, start, count);
        let slot = index.output_position(&self.output, rows.start);
        let consecutive = count == rows.len() as u64
            && ((!index.reverse && index.positions.is_none())
                || rows
                    .clone()
                    .enumerate()
                    .all(|(i, p)| index.output_position(&self.output, p) == slot + i as u64));
        if consecutive {
            let output = self.row_output(&inner, axis, slot..slot + count);
            Self::new(None, inner.clone(), inner, output)
        } else {
            // The gather rebases the original coordinates against this window.
            Self {
                inner,
                stride: self.stride,
                source: self.source.clone(),
                output: self.output.clone(),
                indexed: Some((
                    Arc::clone(index),
                    OrthogonalIndex::Range(rows.start as u64..rows.end as u64),
                )),
            }
        }
    }

    fn row_output(
        &self,
        inner: &ArraySubset,
        axis: usize,
        slots: std::ops::Range<u64>,
    ) -> ArraySubset {
        ArraySubset::from(self.output.start().iter().enumerate().map(|(d, &base)| {
            if d == axis {
                slots.clone()
            } else {
                let start = base + (inner.start()[d] - self.source.start()[d]);
                start..start + inner.shape()[d]
            }
        }))
    }

    pub(super) fn ordered_rows(&self) -> bool {
        matches!(&self.indexed, Some((index, OrthogonalIndex::Range(rows)))
            if index.indices[row_position(rows.start)..row_position(rows.end)]
                .is_sorted_by(|a,b| a < b))
    }

    // A dense subchunk of a sparse vector may still contain repeated or
    // unordered rows. Dispatch and view construction must agree about it.
    pub(super) fn packed_layout(&self, shape: &[u64]) -> bool {
        let Some((index, OrthogonalIndex::Range(rows))) = &self.indexed else {
            return false;
        };
        let axis = index.axis;
        let src = &index.indices[row_position(rows.start)..row_position(rows.end)];
        let start = self.inner.start()[axis];
        self.stride.is_some()
            && index.positions.is_none()
            && self.inner.shape()[..axis].iter().all(|&n| n == 1)
            && self.inner.shape()[axis + 1..] == shape[axis + 1..]
            && self.source.shape()[axis + 1..] == shape[axis + 1..]
            && src.first() == Some(&start)
            && src.last() == Some(&(start + self.inner.shape()[axis] - 1))
            && src.is_sorted_by(|a, b| a < b)
    }

    pub(super) fn packed_rows(&self, shape: &[u64]) -> Option<(ArraySubset, &[u64], bool)> {
        if !self.packed_layout(shape) {
            return None;
        }
        let (index, OrthogonalIndex::Range(rows)) = self.indexed.as_ref()? else {
            return None;
        };
        let axis = index.axis;
        let src = &index.indices[row_position(rows.start)..row_position(rows.end)];
        let first = if index.reverse {
            rows.end - 1
        } else {
            rows.start
        };
        let base = index.output_position(&self.output, row_position(first));
        Some((
            self.row_output(&self.inner, axis, base..base + src.len() as u64),
            src,
            index.reverse,
        ))
    }

    pub(super) fn index_axis(&self) -> usize {
        self.indexed
            .as_ref()
            .expect("eligible integer selection")
            .0
            .axis
    }
    pub(super) fn useful_split(&self) -> bool {
        let (index, rows) = self.indexed.as_ref().expect("eligible integer selection");
        self.inner.shape()[index.axis] > Self::row_positions(rows).len() as u64
    }

    #[cfg(test)]
    fn sparse_slices(&self, inner: &[u64], size: usize, gap: u64) -> Option<Vec<Self>> {
        self.sparse_row_bytes(inner, size, gap)?;
        let mut bounded = Self {
            inner: Self::raw_read_window(std::slice::from_ref(self)),
            source: self.source.clone(),
            output: self.output.clone(),
            stride: self.stride,
            indexed: self.indexed.clone(),
        };
        // The raw window contains exactly one point on each leading axis.
        bounded.inner = bounded.inner.overlap(&self.source).unwrap();
        Some(
            bounded
                .source_runs(u64::MAX)
                .map(|(_, rows)| bounded.project_rows(rows))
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
        Some(self.row_output(inner, axis, first..first + inner.shape()[axis]))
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
            output_ranges[axis] = if index.reverse {
                let end = start + self.output.shape()[axis];
                end - rows.end..end - rows.start
            } else {
                start + rows.start..start + rows.end
            };
            let subset = ArraySubset::new_with_ranges(&output_ranges);
            let mut view = out.view(subset)?;
            let indices = &index.indices[row_position(rows.start)..row_position(rows.end)];
            let base = inner.start()[axis];
            let positions = |offset: u64| {
                let values = if index.reverse {
                    Either::Left(indices.iter().rev())
                } else {
                    Either::Right(indices.iter())
                };
                values.map(move |&i| offset + (i - base) * src_stride)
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
            let origin = self.output.start()[axis];
            let last = origin + self.output.shape()[axis] - 1;
            for p in Self::row_positions(rows) {
                let from = index.indices[p] - inner.start()[axis];
                let to = index.positions.as_ref().map_or_else(
                    || {
                        if index.reverse {
                            last - p as u64
                        } else {
                            origin + p as u64
                        }
                    },
                    |v| v[p],
                );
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
    fn packed_rows_preserve_mapping_origins() {
        let selection = |values: Vec<u64>, reverse| {
            let count = values.len() as u64;
            let index = Indexed {
                axis: 1,
                bounds: 2..31,
                indices: Arc::new(values),
                reverse,
                positions: None,
            };
            Projection::new(
                Some(Arc::new(index)),
                ArraySubset::new_with_ranges(&[2..3, 2..31, 0..16]),
                ArraySubset::new_with_ranges(&[2..3, 0..32, 0..16]),
                ArraySubset::new_with_ranges(&[3..4, 7..7 + count, 0..16]),
            )
        };
        let shape = &[4, 12, 16];
        let mut ordered = selection(vec![2, 3, 26, 28, 30], false);
        ordered.stride = Some(64);
        assert!(ordered.ordered_rows());
        assert!(ordered.packed_rows(&[4, 12, 32]).is_none());
        assert!(!selection(vec![2, 30, 3], false).ordered_rows());
        assert!(!selection(vec![2, 2, 30], false).ordered_rows());
        let mut reversed = selection(vec![2, 3, 26, 28, 30], true);
        reversed.stride = Some(64);
        assert!(reversed.ordered_rows());
        let reverse = reversed.project_rows(1..4);
        let (output, rows, backwards) = reverse.packed_rows(shape).unwrap();
        assert!(backwards);
        assert_eq!(rows, &[3, 26, 28]);
        assert_eq!(output.to_ranges(), [3..4, 8..11, 0..16]);
        let part = ordered.project_rows(2..5);
        let (output, rows, _) = part.packed_rows(shape).unwrap();
        assert_eq!(rows, &[26, 28, 30]);
        assert_eq!(output.to_ranges(), [3..4, 9..12, 0..16]);
        assert_eq!(part.inner.to_ranges(), [2..3, 26..31, 0..16]);
        assert!(part.whole_chunk_destination().is_none());
    }

    #[test]
    fn sharded_windows_use_only_the_positions_in_each_chunk() {
        let shape = vec![4u64.try_into().unwrap(), 8u64.try_into().unwrap()];
        let grid = RegularBoundedChunkGrid::new(vec![8, 8], shape.clone()).unwrap();
        let indices = Indexed {
            axis: 0,
            indices: Arc::new(vec![6, 1, 5, 6]),
            bounds: 1..7,
            reverse: false,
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
    fn long_runs_split_only_above_the_average_gap_threshold() {
        let project = |gap: u64| {
            let end = 2048 + gap;
            let index = Indexed {
                axis: 0,
                bounds: 0..end,
                indices: Arc::new((0..1024).chain(1024 + gap..end).collect()),
                reverse: false,
                positions: None,
            };
            let full = ArraySubset::new_with_shape(vec![end]);
            Projection::new(
                Some(Arc::new(index)),
                full.clone(),
                full,
                ArraySubset::new_with_shape(vec![2048]),
            )
        };
        let gap = 16384; // 64 KiB of four-byte elements.
        let split = |n| project(n).sparse_slices(&[2048 + n], 4, 64 << 10);
        assert!(split(gap).is_none());
        let runs = split(gap + 1).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].source.to_ranges(), [0..1024]);
        assert_eq!(runs[1].source.to_ranges(), [17409..18433]);
        assert_eq!(runs[1].output.to_ranges(), [1024..2048]);
    }

    #[test]
    fn sparse_intervals_preserve_offsets_and_run_lengths() {
        let project = |values: Vec<u64>, positions: Option<Vec<u64>>| {
            let count = values.len() as u64;
            let index = Indexed {
                axis: 1,
                bounds: *values.iter().min().unwrap()..*values.iter().max().unwrap() + 1,
                indices: Arc::new(values),
                reverse: false,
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
        assert_eq!(part.sparse_slices(&[4, 100, 1], 4, 0).unwrap().len(), 2);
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
        // A four-byte gap splits only below the configured threshold.
        let small = project(vec![2, 4], None);
        let tile = &[4, 100, 1];
        assert_eq!(small.sparse_slices(tile, 4, 0).unwrap().len(), 2);
        assert!(small.sparse_slices(tile, 4, 4).is_none());
        for v in [vec![2], vec![2, 3], vec![2, 2]] {
            assert!(project(v, None).sparse_slices(tile, 4, 0).is_none());
        }
        // Unequal gaps of 32 and 96 KiB average exactly 64 KiB.
        let uneven = project(vec![2, 11, 36], None);
        assert!(uneven.sparse_slices(full, 4, 65536).is_none());
        assert_eq!(uneven.sparse_slices(full, 4, 65535).unwrap().len(), 3);
        for v in [vec![2, 2, 80], vec![2, 80, 3]] {
            assert_eq!(project(v, None).sparse_slices(full, 4, 0).unwrap().len(), 3);
        }
        assert!(
            project(vec![2, 3, 80], Some(vec![0, 2, 1]))
                .sparse_slices(full, 4, 0)
                .is_some()
        );
    }
}
