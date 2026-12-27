//! One integer vector per projection. Keep the vector shared across all its
//! decode units, and describe each unit by the positions it contributes.
use crate::{
    chunk_item::Indexed,
    projection::{Output, Result},
};
use itertools::{Either, Itertools};
use std::{num::NonZeroU64, sync::Arc};
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayIndices, ArraySubset, ChunkGridTraits, OrthogonalIndex,
    OrthogonalIndices, chunk_grid::RegularBoundedChunkGrid,
};

#[derive(Debug)]
pub(crate) struct Projection {
    pub source: ArraySubset,
    pub output: ArraySubset,
    pub index: Arc<Indexed>,
    pub inner: ArraySubset,
    rows: OrthogonalIndex,
}

// These are positions in the validated Rust vector, including after splitting.
fn row_position(p: u64) -> usize {
    usize::try_from(p).expect("position in index vector")
}

impl Projection {
    pub fn new(
        index: Arc<Indexed>,
        inner: ArraySubset,
        source: ArraySubset,
        output: ArraySubset,
    ) -> Self {
        Self {
            source,
            output,
            rows: OrthogonalIndex::Range(0..index.indices.len() as u64),
            index,
            inner,
        }
    }

    fn row_positions(&self) -> impl ExactSizeIterator<Item = usize> + Clone + '_ {
        match &self.rows {
            OrthogonalIndex::Range(r) => Either::Left(row_position(r.start)..row_position(r.end)),
            OrthogonalIndex::Indices(positions) => {
                Either::Right(positions.iter().map(row_position))
            }
        }
    }

    pub fn split_by_subchunk(
        &self,
        grid: &RegularBoundedChunkGrid,
        extent: NonZeroU64,
        mut add: impl FnMut(ArrayIndices, Self),
    ) -> Result<()> {
        let axis = self.index.axis;
        // The slices touch the same chunk coordinates for every index group.
        // Leave one slot for the coordinate supplied by the integer axis.
        let mut ranges = grid
            .chunks_in_array_subset(&self.source)?
            .ok_or("invalid shard selection")?
            .to_ranges();
        ranges[axis] = 0..1;
        let sliced = ArraySubset::new_with_ranges(&ranges);
        let indices = OrthogonalIndices::from(Arc::clone(&self.index.indices));
        for (chunk, _, rows) in indices.split_by_chunk(extent) {
            for mut coord in sliced.indices() {
                coord[axis] = chunk;
                let inner = grid.subset(&coord)?.ok_or("invalid inner chunk")?;
                add(
                    coord,
                    Self {
                        inner,
                        rows: rows.clone(),
                        index: Arc::clone(&self.index),
                        source: self.source.clone(),
                        output: self.output.clone(),
                    },
                );
            }
        }
        Ok(())
    }

    /// The smallest C-order byte window containing the unsharded projection.
    pub fn raw_read_window(&self) -> ArraySubset {
        let mut ranges = self.source.to_ranges();
        let mut trailing = false;
        for (axis, range) in ranges.iter_mut().enumerate() {
            if trailing {
                *range = 0..self.inner.shape()[axis];
            } else {
                if axis == self.index.axis {
                    *range = self.index.bounds.clone();
                }
                trailing = range.end - range.start > 1;
            }
        }
        ArraySubset::new_with_ranges(&ranges)
    }
    pub fn whole_chunk_destination(&self) -> Option<ArraySubset> {
        let index = &self.index;
        let inner = &self.inner;
        let rows = self.row_positions();
        let axis = index.axis;
        if rows.len() as u64 != inner.shape()[axis] || !inner.inbounds(&self.source) {
            return None;
        }
        let position = |p: usize| {
            index
                .positions
                .as_ref()
                .map_or_else(|| self.output.start()[axis] + p as u64, |v| v[p])
        };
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

    pub fn gather_into_output(&self, bytes: Option<&[u8]>, out: Output<'_>) -> Result<()> {
        let inner = &self.inner;
        let index = &self.index;
        let size = out.size;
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
            && let OrthogonalIndex::Range(rows) = &self.rows
        {
            let start = self.output.start()[axis];
            output_ranges[axis] = start + rows.start..start + rows.end;
            let subset = ArraySubset::new_with_ranges(&output_ranges);
            // SAFETY: the partition check and inner split assign these positions to this job.
            let mut view =
                unsafe { ArrayBytesFixedDisjointView::new(output, size, out.shape, subset) }?;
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
            for p in self.row_positions() {
                let from = index.indices[p] - inner.start()[axis];
                let to = index
                    .positions
                    .as_ref()
                    .map_or_else(|| self.output.start()[axis] + p as u64, |v| v[p]);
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
                    target.write_copy_of_slice(
                        bytes.get(a..a + width).ok_or("invalid decoded size")?,
                    );
                } else {
                    for element in target.chunks_exact_mut(size) {
                        element.write_copy_of_slice(out.pipeline.fill_value.as_ne_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}
