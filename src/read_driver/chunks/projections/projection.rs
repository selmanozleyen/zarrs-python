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
pub(in crate::read_driver::chunks) struct Run {
    pub(super) source: u64,
    pub(super) output: u64,
    pub(super) len: u64,
}

impl Run {
    pub(super) fn rows(self) -> impl Iterator<Item = Self> {
        (0..self.len).map(move |i| Self {
            source: self.source + i,
            output: self.output + i,
            len: 1,
        })
    }
}

#[derive(Clone, Debug)]
enum Axis {
    One(Run),
    /// Runs in request order. Joining neighbouring rows while iterating is
    /// cheaper than storing a run for each row of a scattered selection.
    Many(Rows),
    /// Some runs of a selection, in chunk order.
    Sorted(Vec<Run>),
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
        if self.len() == self.index.indices.len() as u64 {
            return self.index.bounds.clone();
        }
        let (mut start, mut end) = (u64::MAX, 0);
        let Ok(()) = self.try_for_each_row(|i, _| {
            (start, end) = (start.min(i), end.max(i + 1));
            Ok::<_, Infallible>(())
        });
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
            Self::Sorted(runs) => runs.iter().copied().try_for_each(visit),
        }
    }

    fn len(&self) -> u64 {
        match self {
            Self::One(run) => run.len,
            Self::Many(rows) => rows.len(),
            Self::Sorted(runs) => runs.iter().map(|run| run.len).sum(),
        }
    }

    fn bounds(&self) -> Range<u64> {
        match self {
            Self::One(run) => run.source..run.source + run.len,
            Self::Many(rows) => rows.bounds(),
            Self::Sorted(runs) => {
                let end = runs.iter().map(|run| run.source + run.len).max();
                runs.first().map_or(0, |run| run.source)..end.unwrap_or(0)
            }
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
            Self::Sorted(..) => unreachable!("only raw windows are sorted"),
            // The groups keep the request order.
            Self::Many(all) => {
                debug_assert_eq!(all.len(), all.index.indices.len() as u64, "already split");
                OrthogonalIndices::from(Arc::clone(&all.index.indices))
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
                    .collect()
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Projection {
    axes: Vec<Axis>,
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
        Self { axes }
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
            let part = Self {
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
            Axis::Many(..) | Axis::Sorted(..) => None,
        });
        ranges.collect::<Option<Vec<_>>>().map(ArraySubset::from)
    }

    pub(super) fn with_run(&self, axis: usize, run: Run) -> Self {
        let mut part = self.clone();
        part.axes[axis] = Axis::One(run);
        part
    }

    pub(super) fn with_runs(&self, axis: usize, runs: &[Run]) -> Self {
        if let [run] = *runs {
            return self.with_run(axis, run);
        }
        let mut part = self.clone();
        part.axes[axis] = Axis::Sorted(runs.to_vec());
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

    /// The axis of the rows, and their runs in chunk order, if describing the
    /// runs costs less than the bytes between them.
    pub(super) fn sparse_runs(
        &self,
        inner: &ArraySubset,
        size: usize,
        description: u64,
    ) -> Option<(usize, Vec<Run>)> {
        let axis = self.axes.iter().position(|axis| axis.len() != 1)?;
        let Axis::Many(rows) = &self.axes[axis] else {
            return None;
        };
        let bounds = rows.bounds();
        // Repeated rows can only make the gaps look smaller than they are.
        let skipped = (bounds.end - bounds.start).checked_sub(rows.len())?;
        let skipped_bytes = skipped
            .checked_mul(inner.shape()[axis + 1..].iter().product())?
            .checked_mul(size as u64)?;
        let max_runs = skipped_bytes.div_ceil(description);
        let mut runs = Vec::new();
        rows.try_for_each_run(|run| {
            runs.push(run);
            // Stop at the first run that costs more than all gaps.
            if runs.len() as u64 > max_runs {
                Err(())
            } else {
                Ok(())
            }
        })
        .ok()?;
        runs.sort_by_key(|run| run.source);
        Some((axis, runs))
    }

    /// The bytes between consecutive rows of this axis that a slice on the
    /// other axes leaves out.
    pub(super) fn row_gap(&self, axis: usize, inner: &ArraySubset, size: usize) -> u64 {
        let dims = &inner.shape()[axis + 1..];
        let mut span = 1;
        for (&n, &width) in self.shape()[axis + 1..].iter().zip(dims) {
            span = (span - 1) * width + n;
        }
        (dims.iter().product::<u64>() - span) * size as u64
    }

    // Work outwards in C order. Once a gap exceeds the limit, all outer
    // transitions are at least as large. Keep the smaller inner gaps together.
    pub(super) fn gap_split_axis(
        &self,
        inner: &ArraySubset,
        size: usize,
        max_gap: u64,
    ) -> Option<usize> {
        let mut stride = size as u64;
        let mut gap = 0;
        for (axis, (&width, selected)) in inner.shape().iter().zip(self.shape()).enumerate().rev() {
            if selected > 1 && gap > max_gap {
                return Some(axis);
            }
            gap += (width - selected) * stride;
            stride *= width;
        }
        None
    }

    /// Cut a slice where merging its rows would exceed `limit` bytes. Bytes
    /// that are contiguous in the chunk stay together.
    pub(super) fn split_at_limit(
        self,
        inner: &ArraySubset,
        size: usize,
        limit: u64,
        parts: &mut Vec<Self>,
    ) {
        let shape = self.shape();
        let Some(axis) = shape.iter().position(|&n| n > 1) else {
            return parts.push(self);
        };
        let Axis::One(run) = self.axes[axis] else {
            return parts.push(self);
        };
        let stride = inner.shape()[axis + 1..].iter().product::<u64>() * size as u64;
        if run.len * stride <= limit || shape[axis + 1..] == inner.shape()[axis + 1..] {
            return parts.push(self);
        }
        let step = (limit / stride).max(1);
        for start in (0..run.len).step_by(position(step)) {
            let part = Run {
                source: run.source + start,
                output: run.output + start,
                len: step.min(run.len - start),
            };
            let part = self.with_run(axis, part);
            if stride > limit {
                part.split_at_limit(inner, size, limit, parts);
            } else {
                parts.push(part);
            }
        }
    }

    pub(super) fn output_start(&self) -> Option<Vec<u64>> {
        self.output().map(|output| output.start().to_vec())
    }

    pub(super) fn is_whole_slice(&self, inner: &ArraySubset) -> bool {
        self.is_slice() && self.source() == *inner
    }

    pub(super) fn output_is_contiguous(&self, shape: &[u64]) -> bool {
        self.output().is_some_and(|output| {
            output
                .contiguous_linearised_indices(shape)
                .is_ok_and(|runs| runs.len() == 1)
        })
    }

    // Keep absolute coordinates for gathering. Only the file offset is chunk-local.
    pub(super) fn raw_read_window(inner: &ArraySubset, parts: &[Self]) -> ArraySubset {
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

    pub(super) fn whole_chunk_destination(&self, inner: &ArraySubset) -> Option<ArraySubset> {
        self.is_whole_slice(inner).then(|| self.output())?
    }

    pub(super) fn gather_into_output(
        &self,
        bytes: Option<&[u8]>,
        inner: &ArraySubset,
        out: Output<'_>,
    ) -> Result<()> {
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
        copy.product(&self.axes, inner)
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
                // Elements that are consecutive on both sides form a single block.
                Axis::One(run)
                    if levels.is_empty()
                        && self.unit == level.source_step
                        && self.unit == level.output_step =>
                {
                    source += position(run.source - level.origin) * level.source_step;
                    output += position(run.output) * level.output_step;
                    self.unit *= position(run.len);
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
    // Copy one element, then double the initialized part.
    zarrs_codec::write_copy_of_slice(&mut target[..value.len()], value);
    let mut done = value.len();
    while done < target.len() {
        let (from, to) = target.split_at_mut(done);
        let n = done.min(to.len());
        to[..n].copy_from_slice(&from[..n]);
        done += n;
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
        let Ok(()) = axis.try_for_each_run(|run| {
            runs.push(run);
            Ok::<_, Infallible>(())
        });
        runs
    }

    fn slice(source: Range<u64>, output: u64) -> Axis {
        Axis::One(run(source.start, output, source.end - source.start))
    }

    fn chunk(shape: &[u64]) -> ArraySubset {
        ArraySubset::new_with_shape(shape)
    }

    #[test]
    fn row_gap_is_measured_in_bytes_before_widening() {
        let part = Projection {
            axes: vec![slice(0..64, 0), slice(2..3, 0)],
        };
        let wide = chunk(&[64, 1 << 20]);
        assert_eq!(part.gap_split_axis(&wide, 1, 16384), Some(0));
        let ordinary = chunk(&[64, 2048]);
        let gap = 2047 * 4;
        assert_eq!(part.gap_split_axis(&ordinary, 4, gap), None);
        assert_eq!(part.gap_split_axis(&ordinary, 4, gap - 1), Some(0));
    }

    #[test]
    fn merged_rows_of_a_slice_respect_the_limit() {
        let split = |axes: Vec<Axis>, inner: &[u64], limit| {
            let mut parts = Vec::new();
            Projection { axes }.split_at_limit(&chunk(inner), 4, limit, &mut parts);
            let ranges = parts.iter().map(|part| part.source().to_ranges());
            ranges.collect::<Vec<_>>()
        };
        let column = || vec![slice(1..6, 0), slice(2..3, 0)];
        assert_eq!(split(column(), &[8, 16], 320), [[1..6, 2..3]]);
        let halves = [[1..3, 2..3], [3..5, 2..3], [5..6, 2..3]];
        assert_eq!(split(column(), &[8, 16], 191), halves);
        assert_eq!(split(column(), &[8, 16], 0).len(), 5);
        // Whole rows are contiguous, so nothing is merged.
        let rows = vec![slice(1..6, 0), slice(0..16, 0)];
        assert_eq!(split(rows, &[8, 16], 0), [[1..6, 0..16]]);
        // Planes above the limit are cut into rows.
        let planes = vec![slice(0..2, 0), slice(0..8, 0), slice(0..1, 0)];
        assert_eq!(split(planes, &[2, 8, 16], 256).len(), 4);
    }

    #[test]
    fn small_row_gaps_stay_together_within_separated_planes() {
        let axes = vec![slice(0..4, 0), slice(3..5, 0), slice(2..3, 0)];
        let part = Projection { axes };
        let inner = chunk(&[4, 17, 8]);
        // Seven skipped elements between rows and 127 between planes.
        assert_eq!(part.gap_split_axis(&inner, 4, 27), Some(1));
        assert_eq!(part.gap_split_axis(&inner, 4, 28), Some(0));
        assert_eq!(part.gap_split_axis(&inner, 4, 508), None);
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
            let axes = vec![axis, columns()];
            Projection { axes }.split_by_subchunk(&shape, |coord, part| {
                if coord[0] == 1 {
                    parts.push(part);
                }
            });
        }
        let inner = ArraySubset::new_with_ranges(&[4..8, 0..8]);
        let window = Projection::raw_read_window(&inner, &parts[..1]);
        assert_eq!(window.to_ranges(), [5..7, 0..8]);
        assert_eq!(
            Projection::raw_read_window(&inner, &parts).to_ranges(),
            [4..7, 0..8]
        );
    }

    #[test]
    fn sparse_runs_cost_less_than_their_gaps() {
        let inner = |width| ArraySubset::new_with_ranges(&[0..4, 0..100, 0..width]);
        let sparse = |sources: &[Range<u64>], width: u64, inner: &ArraySubset| {
            let sources: Vec<_> = sources.iter().cloned().flatten().collect();
            let axes = vec![slice(2..3, 3), rows(7, &sources, None), slice(0..width, 0)];
            Projection { axes }.sparse_runs(inner, 4, 40)
        };
        let split = |sources: &[Range<u64>]| Some(sparse(sources, 1024, &inner(1024))?.1);
        let far = vec![run(2, 7, 2), run(80, 9, 1)];
        assert_eq!(split(&[2..4, 80..81]), Some(far));
        // In chunk order, whatever the order of the request.
        let swapped = vec![run(2, 8, 2), run(80, 7, 1)];
        assert_eq!(split(&[80..81, 2..4]), Some(swapped));
        // Adjacent runs in another order have no gap to skip.
        assert_eq!(split(&[9..10, 8..9, 7..8]), None);
        // A missing 4-byte value costs less than its description.
        assert_eq!(sparse(&[2..3, 4..5], 1, &inner(1)), None);
    }
}
