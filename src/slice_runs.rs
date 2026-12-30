//! Positioned reads for raw slice batches. Keep rectangles compact until execution.
use std::{any::Any, collections::HashMap, mem::MaybeUninit, sync::Arc};

use pyo3::{PyResult, exceptions::PyRuntimeError};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::{
    array::{
        ArrayPartialDecoderTraits, ChunkGridTraits, chunk_grid::RegularChunkGrid,
        codec::ShardingPartialDecoder, iterators::ContiguousLinearisedIndices,
    },
    filesystem::{FilesystemReadHandle, FilesystemStore},
    storage::{StoreKey, byte_range::ByteRange},
};

use crate::{ChunkItem, CodecPipelineImpl, utils::PyErrExt};

// Limit the binding to positioned reads, even when the underlying store can write.
pub(super) struct SliceReader {
    store: Arc<FilesystemStore>,
}

struct Projection<'a> {
    source: ContiguousLinearisedIndices,
    destination: ContiguousLinearisedIndices,
    output: UnsafeCellSlice<'a, MaybeUninit<u8>>,
    element_size: usize,
}

impl Projection<'_> {
    // Only plan_reads constructs projections. Borrowing one exclusively binds
    // each returned buffer to this traversal, even across a vectored read.
    fn byte_runs(&mut self) -> impl Iterator<Item = (u64, &mut [MaybeUninit<u8>])> {
        let output = &self.output;
        let element_size = self.element_size;
        let mut destinations = self.destination.iter();
        let (mut dst_start, mut dst_remaining) = (0, 0);
        let mut sources = self.source.iter();
        let (mut src_start, mut src_remaining) = (0, 0);
        std::iter::from_fn(move || {
            if src_remaining == 0 {
                (src_start, src_remaining) = sources.next()?;
            }
            if dst_remaining == 0 {
                (dst_start, dst_remaining) = destinations.next().expect("equal subset shapes");
            }
            let n = src_remaining.min(dst_remaining);
            let byte_offset = src_start * element_size as u64;
            let byte = |index| usize::try_from(index).expect("checked output shape") * element_size;
            let range = byte(dst_start)..byte(dst_start + n);
            src_start += n;
            src_remaining -= n;
            dst_start += n;
            dst_remaining -= n;
            // SAFETY: plan_reads checks disjoint item bounds. The grid
            // partitions each item, and this cursor consumes each byte once.
            Some((
                byte_offset,
                unsafe { output.get_mut(range) }.expect("checked range"),
            ))
        })
    }
}

pub(super) struct SliceRead<'a> {
    file: Arc<FilesystemReadHandle>,
    chunk_offset: u64,
    projections: Vec<Projection<'a>>,
}

impl SliceRead<'_> {
    pub(super) fn execute(mut self) -> PyResult<()> {
        // Bound temporary destination descriptors even for a very wide slice.
        const MAX_IOVECS: usize = 1024;
        let mut buffers = Vec::new();
        let mut read_offset = 0;
        let mut next_offset = 0;
        for projection in &mut self.projections {
            for (offset, buffer) in projection.byte_runs() {
                let at = self.chunk_offset + offset;
                if !buffers.is_empty() && (next_offset != at || buffers.len() == MAX_IOVECS) {
                    self.file
                        .read_exact_vectored_at(read_offset, &mut buffers, &[])
                        .map_py_err::<PyRuntimeError>()?;
                    buffers.clear();
                }
                if buffers.is_empty() {
                    read_offset = at;
                }
                next_offset = at + buffer.len() as u64;
                buffers.push(buffer);
            }
        }
        self.file
            .read_exact_vectored_at(read_offset, &mut buffers, &[])
            .map_py_err::<PyRuntimeError>()
    }
}

fn checked_byte_len(shape: &[u64], element_size: usize) -> Option<u64> {
    shape
        .iter()
        .try_fold(element_size as u64, |n, &d| n.checked_mul(d))
}

fn disjoint_output<'a>(
    items: &[ChunkItem],
    output: &'a mut [u8],
    element_size: usize,
) -> Option<UnsafeCellSlice<'a, MaybeUninit<u8>>> {
    // A conservative proof using one flat span per output rectangle.
    // Interleaving spans can still be safe, but fall back to Python.
    // Decide before opening any payload files.
    let mut bounds = Vec::with_capacity(items.len());
    for item in items {
        let shape = bytemuck::must_cast_slice(&item.array_shape);
        if checked_byte_len(shape, element_size)? != output.len() as u64 {
            return None;
        }
        let out = item.subset.contiguous_linearised_indices(shape).ok()?;
        let (last, n) = out.iter().next_back()?;
        bounds.push(out.iter().next()?.0..last.checked_add(n)?);
    }
    bounds.sort_unstable_by_key(|r| r.start);
    if bounds.windows(2).any(|p| p[0].end > p[1].start) {
        return None;
    }
    Some(UnsafeCellSlice::new(output).into())
}

impl SliceReader {
    pub(super) fn new(store: Arc<FilesystemStore>) -> Self {
        Self { store }
    }

    // All checks happen before the first write. Unsupported layouts, missing
    // chunks and codecs that transform the data fall back to Python.
    pub(super) fn plan_reads<'a>(
        &self,
        pipeline: &CodecPipelineImpl,
        items: &mut [ChunkItem],
        shard_decoders: &HashMap<StoreKey, Arc<dyn ArrayPartialDecoderTraits>>,
        output: &'a mut [u8],
    ) -> Option<Vec<SliceRead<'a>>> {
        let codec = pipeline.codec_chain.array_to_bytes_codec();
        let sharded = !shard_decoders.is_empty();
        let element_size = pipeline.data_type.fixed_size().filter(|&size| size != 0)?;
        let output = disjoint_output(items, output, element_size)?;
        let mut reads: Vec<SliceRead> = Vec::new();
        for group in items.chunk_by_mut(|a, b| a.key == b.key) {
            group.sort_unstable_by(|a, b| a.chunk_subset.start().cmp(b.chunk_subset.start()));
            let first = group.first()?;
            let shape: &[u64] = bytemuck::must_cast_slice(&first.shape);
            let shard = if sharded {
                let decoder: &dyn Any = shard_decoders.get(&first.key)?.as_ref();
                let decoder = decoder.downcast_ref::<ShardingPartialDecoder>()?;
                let inner = decoder.raw_subchunk_shape().ok()??;
                let grid = RegularChunkGrid::new(shape.to_vec(), inner.clone()).ok()?;
                Some((decoder, grid, bytemuck::must_cast_slice::<_, u64>(inner)))
            } else {
                if !codec
                    .is_decode_passthrough(&first.shape, &pipeline.data_type, &pipeline.fill_value)
                    .ok()?
                {
                    return None;
                }
                None
            };
            let file = self.store.open_read(&first.key).ok()??;
            if !sharded && checked_byte_len(shape, element_size)? != file.size() {
                return None;
            }
            let mut previous = None;
            let mut push_projection = |chunk_offset: u64,
                                       source: ContiguousLinearisedIndices,
                                       destination: ContiguousLinearisedIndices|
             -> Option<()> {
                // Adjacent source rectangles can target disjoint output addresses.
                // Overlaps, distinct subchunks and gaps always remain separate.
                let (start, _) = source.iter().next()?;
                if previous != Some((chunk_offset, start)) {
                    reads.push(SliceRead {
                        file: file.clone(),
                        chunk_offset,
                        projections: Vec::new(),
                    });
                }
                let (last_start, last_len) = source.iter().next_back()?;
                previous = Some((chunk_offset, last_start + last_len));
                reads.last_mut()?.projections.push(Projection {
                    source,
                    destination,
                    output,
                    element_size,
                });
                Some(())
            };
            for item in group.iter() {
                let src = &item.chunk_subset;
                let dst = &item.subset;
                let out_shape: &[u64] = bytemuck::must_cast_slice(&item.array_shape);
                if item.shape != first.shape
                    || src.shape() != dst.shape()
                    || src.is_empty()
                    || !src.inbounds_shape(shape)
                {
                    return None;
                }

                if let Some((decoder, grid, inner)) = &shard {
                    for coords in grid.chunks_in_array_subset(src).ok()??.indices() {
                        let ByteRange::FromStart(chunk_offset, Some(len)) =
                            decoder.subchunk_byte_range(&coords).ok()??
                        else {
                            return None;
                        };
                        if len != checked_byte_len(inner, element_size)?
                            || chunk_offset.checked_add(len)? > file.size()
                        {
                            return None;
                        }
                        let chunk = grid.subset(&coords).ok()??;
                        let overlap = src.overlap(&chunk).ok()?;
                        let local = overlap.relative_to(chunk.start()).ok()?;
                        let target = overlap
                            .relative_to(src.start())
                            .ok()?
                            .offset(dst.start())
                            .ok()?;
                        push_projection(
                            chunk_offset,
                            local.contiguous_linearised_indices(inner).ok()?,
                            target.contiguous_linearised_indices(out_shape).ok()?,
                        )?;
                    }
                } else {
                    push_projection(
                        0,
                        src.contiguous_linearised_indices(shape).ok()?,
                        dst.contiguous_linearised_indices(out_shape).ok()?,
                    )?;
                }
            }
        }
        Some(reads)
    }
}
