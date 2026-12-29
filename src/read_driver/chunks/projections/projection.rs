//! Every axis of a projection is a list of runs, and its elements are the
//! product of the axes. A slice has a single run on every axis.
use super::{Output, Result};
use crate::chunk_item::{ChunkItem, Indexed};
use std::{
    convert::Infallible, mem::MaybeUninit, num::NonZeroU64, ops::Range,
    result::Result as StdResult, sync::Arc,
};
use zarrs::array::{
    ArrayCodecTraits as _, ArrayIndices, ArraySubset, OrthogonalIndex, OrthogonalIndices,
};

/// Consecutive chunk coordinates that go to consecutive output coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    source: u64,
    output: u64,
    len: u64,
}

#[derive(Clone, Debug)]
enum Axis {
    One(Run),
    /// Runs in request order. Joining neighbouring rows while iterating is
    /// cheaper than storing a run for each row of a scattered selection.
    Many(Rows),
}

/// The rows of a shared index vector that fall into one chunk.
#[derive(Clone, Debug)]
struct Rows {
    index: Arc<Indexed>,
    members: OrthogonalIndex,
    // Where the first row of the vector goes unless it has explicit positions.
    output: u64,
}

// Chunk and output sizes were checked to fit in memory before planning.
fn position(p: u64) -> usize {
    usize::try_from(p).expect("position in memory")
}

impl Rows {
    fn len(&self) -> u64 {
        match &self.members {
            OrthogonalIndex::Range(rows) => rows.end - rows.start,
            OrthogonalIndex::Indices(rows) => rows.iter().len() as u64,
        }
    }

    /// Visit the chunk and output coordinate of each row.
    fn try_for_each_row<E>(
        &self,
        mut visit: impl FnMut(u64, u64) -> StdResult<(), E>,
    ) -> StdResult<(), E> {
        let indices = &self.index.indices;
        match (&self.members, &self.index.positions) {
            (OrthogonalIndex::Range(rows), None) => {
                let sources = &indices[position(rows.start)..position(rows.end)];
                let mut outputs = self.output + rows.start..;
                sources
                    .iter()
                    .zip(&mut outputs)
                    .try_for_each(|(&i, o)| visit(i, o))
            }
            (OrthogonalIndex::Range(rows), Some(positions)) => {
                let range = position(rows.start)..position(rows.end);
                let mut rows = indices[range.clone()].iter().zip(&positions[range]);
                rows.try_for_each(|(&i, &o)| visit(i, o))
            }
            (OrthogonalIndex::Indices(rows), None) => rows
                .iter()
                .try_for_each(|p| visit(indices[position(p)], self.output + p)),
            (OrthogonalIndex::Indices(rows), Some(positions)) => rows
                .iter()
                .try_for_each(|p| visit(indices[position(p)], positions[position(p)])),
        }
    }

    fn try_for_each_run<E>(
        &self,
        mut visit: impl FnMut(Run) -> StdResult<(), E>,
    ) -> StdResult<(), E> {
        let mut current = None::<Run>;
        self.try_for_each_row(|source, output| match &mut current {
            Some(run) if source == run.source + run.len && output == run.output + run.len => {
                run.len += 1;
                Ok(())
            }
            _ => {
                let next = Run {
                    source,
                    output,
                    len: 1,
                };
                current.replace(next).map_or(Ok(()), &mut visit)
            }
        })?;
        current.map_or(Ok(()), visit)
    }

    fn bounds(&self) -> Range<u64> {
        let indices = &self.index.indices;
        if self.len() == indices.len() as u64 {
            return self.index.bounds.clone();
        }
        let extend = |(start, end): (u64, u64), i: u64| (start.min(i), end.max(i + 1));
        let empty = (u64::MAX, 0);
        let (start, end) = match &self.members {
            OrthogonalIndex::Range(rows) => indices[position(rows.start)..position(rows.end)]
                .iter()
                .copied()
                .fold(empty, extend),
            OrthogonalIndex::Indices(rows) => {
                let sources = rows.iter().map(|p| indices[position(p)]);
                sources.fold(empty, extend)
            }
        };
        start..end
    }
}

impl From<Rows> for Axis {
    // Rows that form a single run are a slice.
    fn from(rows: Rows) -> Self {
        let mut first = None;
        let single = rows.try_for_each_run(|run| match first.replace(run) {
            None => Ok(()),
            Some(_) => Err(()),
        });
        match first {
            Some(run) if single.is_ok() => Self::One(run),
            _ => Self::Many(rows),
        }
    }
}

impl Axis {
    fn try_for_each_run<E>(
        &self,
        mut visit: impl FnMut(Run) -> StdResult<(), E>,
    ) -> StdResult<(), E> {
        match self {
            Self::One(run) => visit(*run),
            Self::Many(rows) => rows.try_for_each_run(visit),
        }
    }

    fn for_each_run(&self, mut visit: impl FnMut(Run)) {
        let Ok(()) = self.try_for_each_run(|run| {
            visit(run);
            Ok::<_, Infallible>(())
        });
    }

    fn len(&self) -> u64 {
        match self {
            Self::One(run) => run.len,
            Self::Many(rows) => rows.len(),
        }
    }

    fn bounds(&self) -> Range<u64> {
        match self {
            Self::One(run) => run.source..run.source + run.len,
            Self::Many(rows) => rows.bounds(),
        }
    }

    fn split_by_chunk(&self, extent: NonZeroU64) -> Vec<(u64, Self)> {
        match self {
            Self::One(run) => {
                let end = run.source + run.len;
                (run.source / extent..end.div_ceil(extent.get()))
                    .map(|chunk| {
                        let source = run.source.max(chunk * extent.get());
                        let part = Run {
                            source,
                            output: run.output + (source - run.source),
                            len: end.min((chunk + 1) * extent.get()) - source,
                        };
                        (chunk, Self::One(part))
                    })
                    .collect()
            }
            // Only a complete vector is split. Its groups keep the request order.
            Self::Many(all) => OrthogonalIndices::from(Arc::clone(&all.index.indices))
                .group_positions_by_chunk(extent)
                .map(|(chunk, rows)| {
                    (
                        chunk,
                        Self::from(Rows {
                            members: rows,
                            ..all.clone()
                        }),
                    )
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Projection {
    axes: Vec<Axis>,
    /// The part of the chunk held by the decoded bytes. It contains every run.
    pub(super) inner: ArraySubset,
}

impl Projection {
    pub(super) fn new(item: &ChunkItem) -> Self {
        let mut axes: Vec<_> = item
            .source
            .to_ranges()
            .iter()
            .zip(item.output.start())
            .map(|(source, &output)| {
                Axis::One(Run {
                    source: source.start,
                    output,
                    len: source.end - source.start,
                })
            })
            .collect();
        if let Some(index) = &item.indexed {
            axes[index.axis] = Axis::from(Rows {
                index: Arc::clone(index),
                members: OrthogonalIndex::Range(0..index.indices.len() as u64),
                output: item.output.start()[index.axis],
            });
        }
        let shape: &[u64] = bytemuck::must_cast_slice(&item.shape);
        Self {
            axes,
            inner: ArraySubset::new_with_shape(shape),
        }
    }

    pub(super) fn split_by_subchunk(
        &self,
        shape: &[NonZeroU64],
        mut add: impl FnMut(ArrayIndices, Self),
    ) {
        let axes: Vec<_> = self
            .axes
            .iter()
            .zip(shape)
            .map(|(axis, &extent)| axis.split_by_chunk(extent))
            .collect();
        let counts: Vec<_> = axes.iter().map(|groups| groups.len() as u64).collect();
        for pick in &ArraySubset::new_with_shape(counts).indices() {
            let groups = || axes.iter().zip(&pick).map(|(axis, &i)| &axis[position(i)]);
            let inner = groups()
                .zip(shape)
                .map(|((chunk, _), extent)| chunk * extent.get()..(chunk + 1) * extent.get());
            let part = Self {
                inner: ArraySubset::from(inner),
                axes: groups().map(|(_, axis)| axis.clone()).collect(),
            };
            add(groups().map(|(chunk, _)| *chunk).collect(), part);
        }
    }

    pub(super) fn is_slice(&self) -> bool {
        self.axes.iter().all(|axis| matches!(axis, Axis::One(_)))
    }

    pub(super) fn shape(&self) -> Vec<u64> {
        self.axes.iter().map(Axis::len).collect()
    }

    pub(super) fn num_elements(&self) -> usize {
        position(self.axes.iter().map(Axis::len).product())
    }

    pub(super) fn source(&self) -> ArraySubset {
        ArraySubset::from(self.axes.iter().map(Axis::bounds))
    }

    pub(super) fn output(&self) -> Option<ArraySubset> {
        let ranges = self.axes.iter().map(|axis| match axis {
            Axis::One(run) => Some(run.output..run.output + run.len),
            Axis::Many(..) => None,
        });
        ranges.collect::<Option<Vec<_>>>().map(ArraySubset::from)
    }

    fn with_run(&self, axis: usize, run: Run) -> Self {
        let mut part = self.clone();
        part.axes[axis] = Axis::One(run);
        part
    }

    // Take one step of each leading axis of a slice, at the given offsets.
    pub(super) fn single_steps(&self, offsets: &[u64]) -> Self {
        let mut part = self.clone();
        for (axis, offset) in part.axes.iter_mut().zip(offsets) {
            if let Axis::One(run) = axis {
                run.source += offset;
                run.output += offset;
                run.len = 1;
            }
        }
        part
    }

    // Decide how to represent the selection before coalescing physical reads.
    pub(super) fn sparse_slices(
        &self,
        inner: &[u64],
        size: usize,
        min_avg_gap: u64,
    ) -> Option<Vec<Self>> {
        let axis = self.axes.iter().position(|axis| axis.len() != 1)?;
        let Axis::Many(rows) = &self.axes[axis] else {
            return None;
        };
        if self.shape()[axis + 1..] != self.inner.shape()[axis + 1..] {
            return None;
        }
        let bounds = rows.bounds();
        // Repeated rows can only make the gaps look smaller than they are.
        let skipped = (bounds.end - bounds.start).checked_sub(rows.len())?;
        // Each trailing tile gets a projection. Measure the gaps in one tile.
        let skipped_bytes = skipped
            .checked_mul(inner[axis + 1..].iter().product())?
            .checked_mul(size as u64)?;
        // Bound descriptor overhead even when the split threshold is zero.
        let descriptor_size = size_of::<Self>() + self.axes.len() * size_of::<Axis>();
        let min_gap = min_avg_gap.max(descriptor_size as u64);
        // Stop at the first run that brings the average gap down to the limit.
        let max_runs = skipped_bytes.div_ceil(min_gap);
        let mut runs = 0;
        rows.try_for_each_run(|_| {
            runs += 1;
            if runs > max_runs { Err(()) } else { Ok(()) }
        })
        .ok()?;
        let mut parts = Vec::with_capacity(position(runs));
        self.axes[axis].for_each_run(|run| parts.push(self.with_run(axis, run)));
        Some(parts)
    }

    // Work outwards in C order. Once a gap exceeds the limit, all outer
    // transitions are at least as large. Keep the smaller inner gaps together.
    pub(super) fn gap_split_axis(&self, size: usize, max_gap: u64) -> Option<usize> {
        let mut stride = size as u64;
        let mut gap = 0;
        for (axis, (&width, selected)) in self
            .inner
            .shape()
            .iter()
            .zip(self.shape())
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
        let shape = self.shape();
        let axis = shape.iter().position(|&n| n > 1)?;
        if shape[axis + 1..] == self.inner.shape()[axis + 1..] {
            return None;
        }
        let Axis::One(run) = self.axes[axis] else {
            return None;
        };
        let step = run.len.div_ceil(readers as u64);
        let parts = (0..run.len).step_by(position(step)).map(|start| {
            let part = Run {
                source: run.source + start,
                output: run.output + start,
                len: step.min(run.len - start),
            };
            self.with_run(axis, part)
        });
        Some(parts.collect())
    }

    pub(super) fn is_whole_slice(&self) -> bool {
        self.is_slice() && self.source() == self.inner
    }

    pub(super) fn output_is_contiguous(&self, shape: &[u64]) -> bool {
        self.output().is_some_and(|output| {
            output
                .contiguous_linearised_indices(shape)
                .is_ok_and(|runs| runs.len() == 1)
        })
    }

    // Keep absolute coordinates for gathering. Only the file offset is chunk-local.
    pub(super) fn raw_read_window(parts: &[Self]) -> ArraySubset {
        let inner = &parts[0].inner;
        let mut trailing = false;
        let ranges = inner.to_ranges().into_iter().enumerate().map(|(d, whole)| {
            if trailing {
                return whole;
            }
            let (start, end) = parts.iter().fold((whole.end, whole.start), |(a, b), part| {
                let bounds = part.axes[d].bounds();
                (a.min(bounds.start), b.max(bounds.end))
            });
            trailing = end - start > 1;
            start..end
        });
        ArraySubset::from(ranges)
    }

    pub(super) fn whole_chunk_destination(&self) -> Option<ArraySubset> {
        self.is_whole_slice().then(|| self.output())?
    }

    pub(super) fn gather_into_output(&self, bytes: Option<&[u8]>, out: Output<'_>) -> Result<()> {
        let (from, value) = if let Some(bytes) = bytes {
            (Some(bytes), &[][..])
        } else {
            let value = out.codec.fill_value().ok_or("missing fill value")?;
            (None, value.as_ne_bytes())
        };
        if from.is_none() && value.len() != out.size {
            return Err("invalid fill value size".into());
        }
        let copy = Copy {
            out,
            from,
            value,
            unit: out.size,
        };
        copy.product(&self.axes, &self.inner)
    }
}

/// The runs of one axis, with the bytes between neighbouring coordinates.
struct Level<'a> {
    axis: &'a Axis,
    origin: u64,
    source_step: usize,
    output_step: usize,
}

/// Copy decoded bytes, or repeat the fill value if there are none.
struct Copy<'a> {
    out: Output<'a>,
    from: Option<&'a [u8]>,
    value: &'a [u8],
    /// The bytes that every innermost coordinate moves.
    unit: usize,
}

impl Copy<'_> {
    fn product(mut self, axes: &[Axis], inner: &ArraySubset) -> Result<()> {
        let mut levels = Vec::with_capacity(axes.len());
        let (mut source, mut output) = (0, 0);
        let (mut source_step, mut output_step) = (self.unit, self.unit);
        for (d, axis) in axes.iter().enumerate().rev() {
            let level = Level {
                axis,
                origin: inner.start()[d],
                source_step,
                output_step,
            };
            source_step *= position(inner.shape()[d]);
            output_step *= position(self.out.shape[d]);
            match *axis {
                // Rows that are complete on both sides form a single block.
                Axis::One(run)
                    if levels.is_empty()
                        && self.unit == level.source_step
                        && self.unit == level.output_step
                        && run.len == inner.shape()[d]
                        && run.len == self.out.shape[d] =>
                {
                    self.unit = source_step;
                }
                Axis::One(run) if run.len == 1 => {
                    source += position(run.source - level.origin) * level.source_step;
                    output += position(run.output) * level.output_step;
                }
                _ => levels.push(level),
            }
        }
        levels.reverse();
        // A constant length lets the compiler inline copies of single elements.
        let copied = match self.unit {
            1 => self.levels::<1>(&levels, source, output),
            2 => self.levels::<2>(&levels, source, output),
            4 => self.levels::<4>(&levels, source, output),
            8 => self.levels::<8>(&levels, source, output),
            16 => self.levels::<16>(&levels, source, output),
            _ => self.levels::<0>(&levels, source, output),
        };
        Ok(copied?)
    }

    fn levels<const N: usize>(
        &self,
        levels: &[Level],
        source: usize,
        output: usize,
    ) -> StdResult<(), &'static str> {
        let Some((level, rest)) = levels.split_first() else {
            return self.block::<N>(source, output, self.unit);
        };
        let contiguous =
            rest.is_empty() && level.source_step == self.unit && level.output_step == self.unit;
        // Copying a single element costs less than joining it with its neighbours.
        if let Axis::Many(rows) = level.axis
            && rest.is_empty()
            && N != 0
        {
            return rows.try_for_each_row(|from, to| {
                let source = source + position(from - level.origin) * level.source_step;
                let output = output + position(to) * level.output_step;
                self.block::<N>(source, output, N)
            });
        }
        level.axis.try_for_each_run(|run| {
            let source = source + position(run.source - level.origin) * level.source_step;
            let output = output + position(run.output) * level.output_step;
            let len = position(run.len);
            if contiguous {
                return self.block::<N>(source, output, len * self.unit);
            }
            for i in 0..len {
                let (source, output) = (
                    source + i * level.source_step,
                    output + i * level.output_step,
                );
                if rest.is_empty() {
                    self.block::<N>(source, output, self.unit)?;
                } else {
                    self.levels::<N>(rest, source, output)?;
                }
            }
            Ok(())
        })
    }

    #[inline]
    fn block<const N: usize>(
        &self,
        source: usize,
        output: usize,
        len: usize,
    ) -> StdResult<(), &'static str> {
        // SAFETY: the projections partition the output. The runs of a projection
        // have distinct output positions, so each block is written once.
        let target =
            unsafe { self.out.data.get_mut(output..output + len) }.ok_or("invalid result size")?;
        let Some(bytes) = self.from else {
            fill(target, self.value);
            return Ok(());
        };
        let bytes = bytes
            .get(source..source + len)
            .ok_or("invalid decoded size")?;
        if len == N {
            zarrs_codec::write_copy_of_slice(&mut target[..N], &bytes[..N]);
        } else {
            zarrs_codec::write_copy_of_slice(target, bytes);
        }
        Ok(())
    }
}

fn fill(target: &mut [MaybeUninit<u8>], value: &[u8]) {
    if value.iter().all(|byte| *byte == value[0]) {
        target.fill(MaybeUninit::new(value[0]));
        return;
    }
    for element in target.chunks_exact_mut(value.len()) {
        zarrs_codec::write_copy_of_slice(element, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(source: u64, output: u64, len: u64) -> Run {
        Run {
            source,
            output,
            len,
        }
    }

    fn rows(output: u64, indices: &[u64], positions: Option<Vec<u64>>) -> Axis {
        let index = Indexed {
            axis: 0,
            bounds: *indices.iter().min().unwrap()..*indices.iter().max().unwrap() + 1,
            indices: Arc::new(indices.to_vec()),
            positions,
        };
        Axis::from(Rows {
            members: OrthogonalIndex::Range(0..indices.len() as u64),
            index: Arc::new(index),
            output,
        })
    }

    fn runs(axis: &Axis) -> Vec<Run> {
        let mut runs = Vec::new();
        axis.for_each_run(|run| runs.push(run));
        runs
    }

    fn slice(source: Range<u64>, output: u64) -> Axis {
        Axis::One(run(source.start, output, source.end - source.start))
    }

    fn project(inner: &[u64], axes: Vec<Axis>) -> Projection {
        Projection {
            axes,
            inner: ArraySubset::new_with_shape(inner),
        }
    }

    #[test]
    fn row_gap_is_measured_in_bytes_before_widening() {
        let make = |width| project(&[64, width], vec![slice(0..64, 0), slice(2..3, 0)]);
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
        let axes = vec![slice(0..4, 0), slice(3..5, 0), slice(2..3, 0)];
        let part = project(&[4, 17, 8], axes);
        // Seven skipped elements between rows and 127 between planes.
        assert_eq!(part.gap_split_axis(4, 27), Some(1));
        assert_eq!(part.gap_split_axis(4, 28), Some(0));
        assert_eq!(part.gap_split_axis(4, 508), None);
    }

    #[test]
    fn rows_join_only_if_source_and_output_are_consecutive() {
        assert!(matches!(rows(7, &[4, 5, 6], None), Axis::One(r) if r == run(4, 7, 3)));
        let scattered = rows(0, &[4, 5, 6], Some(vec![1, 2, 0]));
        assert_eq!(runs(&scattered), [run(4, 1, 2), run(6, 0, 1)]);
        assert_eq!(runs(&rows(0, &[2, 2, 1], None)).len(), 3);
    }

    #[test]
    fn axes_are_cut_at_chunk_boundaries_in_request_order() {
        let split = |axis: &Axis| {
            let groups = axis.split_by_chunk(4.try_into().unwrap());
            groups
                .iter()
                .map(|(c, a)| (*c, runs(a)))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            split(&rows(10, &[6, 7, 8, 1, 5, 6], None)),
            [
                (0, vec![run(1, 13, 1)]),
                (1, vec![run(6, 10, 2), run(5, 14, 2)]),
                (2, vec![run(8, 12, 1)]),
            ]
        );
        assert_eq!(
            split(&slice(3..9, 5)),
            [
                (0, vec![run(3, 5, 1)]),
                (1, vec![run(4, 6, 4)]),
                (2, vec![run(8, 10, 1)]),
            ]
        );
    }

    #[test]
    fn sharded_windows_use_only_the_positions_in_each_chunk() {
        let shape = [4, 8].map(|n| n.try_into().unwrap());
        let columns = || slice(0..8, 0);
        let vector = rows(0, &[6, 1, 5, 6], None);
        let mut parts = Vec::new();
        for axis in [vector, slice(4..5, 4)] {
            project(&[8, 8], vec![axis, columns()]).split_by_subchunk(&shape, |coord, part| {
                if coord[0] == 1 {
                    parts.push(part);
                }
            });
        }
        let window = Projection::raw_read_window(&parts[..1]);
        assert_eq!(window.to_ranges(), [5..7, 0..8]);
        assert_eq!(parts[0].inner.start(), &[4, 0]);
        assert_eq!(
            Projection::raw_read_window(&parts).to_ranges(),
            [4..7, 0..8]
        );
    }

    #[test]
    fn sparse_runs_split_at_their_average_gap() {
        let make = |sources: &[Range<u64>], width| {
            let sources: Vec<_> = sources.iter().cloned().flatten().collect();
            let axes = vec![slice(2..3, 3), rows(7, &sources, None), slice(0..width, 0)];
            project(&[4, 100, width], axes)
        };
        let split = |sources: &[Range<u64>], min_avg_gap| {
            make(sources, 1024)
                .sparse_slices(&[4, 100, 1024], 4, min_avg_gap)
                .map(|parts| parts.len())
        };
        let full = &[4, 100, 1024];
        let runs = make(&[2..4, 80..81], 1024)
            .sparse_slices(full, 4, 0)
            .unwrap();
        assert!(runs.iter().all(Projection::is_slice));
        assert_eq!(runs[0].source().to_ranges(), [2..3, 2..4, 0..1024]);
        assert_eq!(runs[0].output().unwrap().to_ranges(), [3..4, 7..9, 0..1024]);
        assert_eq!(runs[1].source().to_ranges(), [2..3, 80..81, 0..1024]);
        assert_eq!(
            runs[1].output().unwrap().to_ranges(),
            [3..4, 9..10, 0..1024]
        );
        // One 96 KiB gap, whatever the length and the order of the runs.
        for pair in [[2..4, 28..30], [28..30, 2..4], [2..6, 30..34]] {
            assert_eq!(split(&pair, 65536), Some(2));
            assert_eq!(split(&pair, 98304), None);
        }
        // Gaps of 32 and 96 KiB average exactly 64 KiB.
        let uneven = [2..3, 11..12, 36..37];
        assert_eq!(split(&uneven, 65536), None);
        assert_eq!(split(&uneven, 65535), Some(3));
        // Adjacent runs in another order have no gap to skip.
        assert_eq!(split(&[9..10, 8..9, 7..8], 0), None);
        // A single missing 4-byte value cannot pay for a descriptor.
        assert!(
            make(&[2..3, 4..5], 1)
                .sparse_slices(&[4, 100, 1], 4, 0)
                .is_none()
        );
        // The same outer rows span just one element in each column tile.
        let columns = make(&[2..4, 80..81], 1024);
        assert!(columns.sparse_slices(full, 4, 4096).is_some());
        assert!(columns.sparse_slices(&[4, 100, 1], 4, 4096).is_none());
        // A narrow slice leaves gaps in every row.
        let mut narrow = make(&[2..4, 80..81], 1024);
        narrow.axes[2] = slice(0..1023, 0);
        assert!(narrow.sparse_slices(full, 4, 0).is_none());
    }
}
