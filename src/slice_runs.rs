//! Positioned reads for raw slice batches. Keep rectangles compact until execution.
use std::{any::Any, collections::HashMap, mem::MaybeUninit, sync::Arc};

use pyo3::{PyResult, exceptions::PyRuntimeError};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::{
    array::{
        ArrayPartialDecoderTraits, ChunkGridTraits, chunk_grid::RegularChunkGrid,
        codec::ShardingPartialDecoder, iterators::ContiguousLinearisedIndices,
    },
    filesystem::FilesystemReadHandle,
    storage::{StoreKey, byte_range::ByteRange},
};

use crate::{ChunkItem, CodecPipelineImpl, utils::PyErrExt};

struct Projection<'a> {
    source: ContiguousLinearisedIndices,
    output: ContiguousLinearisedIndices,
    data: UnsafeCellSlice<'a, MaybeUninit<u8>>,
    element: usize,
}

impl Projection<'_> {
    // Only plan_slices constructs projections. Borrowing one exclusively binds
    // each returned buffer to this traversal, even across a vectored read.
    fn runs(&mut self) -> impl Iterator<Item = (u64, &mut [MaybeUninit<u8>])> {
        let data = &self.data;
        let element = self.element;
        let mut destinations = self.output.iter();
        let (mut pos, mut available) = (0, 0);
        let mut sources = self.source.iter();
        let (mut offset, mut count) = (0, 0);
        std::iter::from_fn(move || {
            if count == 0 {
                (offset, count) = sources.next()?;
            }
            if available == 0 {
                (pos, available) = destinations.next().expect("equal subset shapes");
            }
            let n = count.min(available);
            let at = offset * element as u64;
            let byte = |index| usize::try_from(index).expect("checked output shape") * element;
            let range = byte(pos)..byte(pos + n);
            offset += n;
            count -= n;
            pos += n;
            available -= n;
            // SAFETY: plan_slices checks disjoint item bounds. The grid
            // partitions each item, and this cursor consumes each byte once.
            Some((at, unsafe { data.get_mut(range) }.expect("checked range")))
        })
    }
}

pub(super) struct SliceRead<'a> {
    file: Arc<FilesystemReadHandle>,
    base: u64,
    pieces: Vec<Projection<'a>>,
}

impl SliceRead<'_> {
    pub(super) fn execute(mut self) -> PyResult<()> {
        let mut buffers = Vec::new();
        let mut start = 0;
        let mut next = 0;
        for piece in &mut self.pieces {
            for (offset, buffer) in piece.runs() {
                let at = self.base + offset;
                if !buffers.is_empty() && (next != at || buffers.len() == 1024) {
                    self.file
                        .read_exact_vectored_at(start, &mut buffers, &[])
                        .map_py_err::<PyRuntimeError>()?;
                    buffers.clear();
                }
                if buffers.is_empty() {
                    start = at;
                }
                next = at + buffer.len() as u64;
                buffers.push(buffer);
            }
        }
        self.file
            .read_exact_vectored_at(start, &mut buffers, &[])
            .map_py_err::<PyRuntimeError>()
    }
}

fn bytes(shape: &[u64], element: usize) -> Option<u64> {
    shape
        .iter()
        .try_fold(element as u64, |n, &d| n.checked_mul(d))
}

fn checked_output<'a>(
    items: &[ChunkItem],
    output: &'a mut [u8],
    element: usize,
) -> Option<UnsafeCellSlice<'a, MaybeUninit<u8>>> {
    // A conservative proof using one flat span per output rectangle.
    // Interleaving spans can still be safe, but fall back to Python.
    // Decide before opening any payload files.
    let mut bounds = Vec::with_capacity(items.len());
    for item in items {
        let shape = bytemuck::must_cast_slice(&item.array_shape);
        if bytes(shape, element)? != output.len() as u64 {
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

impl CodecPipelineImpl {
    // All checks happen before the first write. Unsupported layouts, missing
    // chunks and codecs that transform the data fall back to Python.
    pub(super) fn plan_slices<'a>(
        &self,
        store: &zarrs::filesystem::FilesystemStore,
        items: &mut [ChunkItem],
        decoders: &HashMap<StoreKey, Arc<dyn ArrayPartialDecoderTraits>>,
        output: &'a mut [u8],
    ) -> Option<Vec<SliceRead<'a>>> {
        let codec = self.codec_chain.array_to_bytes_codec();
        let sharded = !decoders.is_empty();
        let element = self.data_type.fixed_size()?;
        if element == 0 {
            return None;
        }
        let data = checked_output(items, output, element)?;
        let mut reads: Vec<SliceRead> = Vec::new();
        for group in items.chunk_by_mut(|a, b| a.key == b.key) {
            group.sort_unstable_by(|a, b| a.chunk_subset.start().cmp(b.chunk_subset.start()));
            let first = group.first()?;
            let shape: &[u64] = bytemuck::must_cast_slice(&first.shape);
            let shard = if sharded {
                let decoder: &dyn Any = decoders.get(&first.key)?.as_ref();
                let decoder = decoder.downcast_ref::<ShardingPartialDecoder>()?;
                let inner = decoder.raw_subchunk_shape().ok()??;
                let grid = RegularChunkGrid::new(shape.to_vec(), inner.clone()).ok()?;
                Some((decoder, grid, bytemuck::must_cast_slice::<_, u64>(inner)))
            } else {
                if !codec
                    .is_decode_passthrough(&first.shape, &self.data_type, &self.fill_value)
                    .ok()?
                {
                    return None;
                }
                None
            };
            let file = store.open_read(&first.key).ok()??;
            if !sharded && bytes(shape, element)? != file.size() {
                return None;
            }
            let mut previous = None;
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

                let mut add = |base: u64,
                               source: ContiguousLinearisedIndices,
                               output: ContiguousLinearisedIndices|
                 -> Option<()> {
                    // Adjacent source rectangles can target disjoint output addresses.
                    // Overlaps, distinct subchunks and gaps always remain separate.
                    let (start, _) = source.iter().next()?;
                    if previous != Some((base, start)) {
                        reads.push(SliceRead {
                            file: file.clone(),
                            base,
                            pieces: Vec::new(),
                        });
                    }
                    let (end, n) = source.iter().next_back()?;
                    previous = Some((base, end + n));
                    reads.last_mut()?.pieces.push(Projection {
                        source,
                        output,
                        data,
                        element,
                    });
                    Some(())
                };
                if let Some((decoder, grid, inner)) = &shard {
                    for coords in grid.chunks_in_array_subset(src).ok()??.indices() {
                        let ByteRange::FromStart(base, Some(len)) =
                            decoder.subchunk_byte_range(&coords).ok()??
                        else {
                            return None;
                        };
                        if len != bytes(inner, element)? || base.checked_add(len)? > file.size() {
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
                        add(
                            base,
                            local.contiguous_linearised_indices(inner).ok()?,
                            target.contiguous_linearised_indices(out_shape).ok()?,
                        )?;
                    }
                } else {
                    add(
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
