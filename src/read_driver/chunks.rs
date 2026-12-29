//! Fixed-size reads for one codec pipeline.
mod projections;
use projections::Destination;
mod scratch;
mod shards;
use super::{ReadSession, Result};
use futures::{TryStreamExt, stream};
use scratch::DecodeScratch;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits, ArraySubset,
    ArrayToBytesCodecDecodeIntoExt as _, ArrayToBytesCodecTraits as _, ChunkShape, CodecChainBound,
    CodecOptions, ComputeResources, CowBytes,
};
use zarrs::storage::{Bytes, StoreKey, byte_range::ByteRange};

const WHOLE: ByteRange = ByteRange::FromStart(0, None);

#[derive(Clone)]
pub(crate) struct ChunkReader {
    codec: Arc<CodecChainBound>,
    options: CodecOptions,
    scratch: Arc<DecodeScratch>,
    partial_raw_gap: Option<u64>,
    split_min_avg_gap: u64,
    indexes: Option<Arc<shards::IndexCache>>,
}

impl ChunkReader {
    pub(crate) fn new(
        codec: Arc<CodecChainBound>,
        options: CodecOptions,
        keep: usize,
        partial_raw_gap: Option<u64>,
        split_min_avg_gap: u64,
        capacity: usize,
    ) -> Self {
        let indexes = (capacity > 0 && shards::sharding_codec(&codec).is_some())
            .then(|| Arc::new(shards::IndexCache::new(capacity)));
        Self {
            codec,
            options,
            scratch: DecodeScratch::shared(keep),
            partial_raw_gap,
            split_min_avg_gap,
            indexes,
        }
    }

    async fn read_chunks<'env>(
        &self,
        session: ReadSession<'_, 'env>,
        requests: Vec<(StoreKey, ChunkShape, Destination<'env>)>,
    ) -> Result<()> {
        let compute =
            ComputeResources::new((session.driver.decoders / requests.len().max(1)).max(1));
        let jobs = requests.len();
        let active = &session.driver.active;
        let session = ReadSession {
            jobs,
            others: active.fetch_add(jobs, Ordering::Relaxed),
            ..session
        };
        let read = stream::iter(requests.into_iter().map(Ok))
            .try_for_each_concurrent(session.max_in_flight(), |(key, shape, selection)| {
                self.read_chunk(session, key, shape, selection, compute.clone())
            })
            .await;
        active.fetch_sub(jobs, Ordering::Relaxed);
        read
    }

    fn effective_raw_gap(&self, general: u64) -> u64 {
        general.min(self.partial_raw_gap.unwrap_or(u64::MAX))
    }

    async fn read_chunk<'env>(
        &self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        shape: ChunkShape,
        mut selection: Destination<'env>,
        compute: ComputeResources,
    ) -> Result<()> {
        // A variable-size edge shard must use the general codec.
        let shard = shards::sharding_codec(&self.codec).filter(|s| {
            shape
                .iter()
                .zip(s.subchunk_shape())
                .all(|(n, d)| n.get() % d.get() == 0)
        });
        let raw = match shard {
            Some(s) => s.inner_codecs().is_decode_passthrough(s.subchunk_shape())?,
            None => self.codec.is_decode_passthrough(&shape)?,
        };
        let partial = raw && session.source.supports_get_partial();
        // Preserve the single-request policy for native async stores.
        if partial && matches!(session.source, super::ReadSource::Sync(..)) {
            selection.split_sparse_rows(
                shard.map_or(&shape, |s| s.subchunk_shape()),
                self.split_min_avg_gap,
            );
        }
        if let Some(shard) = shard {
            return shards::Group {
                reader: Self {
                    codec: Arc::clone(shard.inner_codecs()),
                    ..self.clone()
                },
                shape: shard.subchunk_shape().clone(),
                compute,
            }
            .read_shard(session, key, shape, selection, shard, raw)
            .await;
        }
        let estimate = chunk_byte_len(&shape, self.element_size()?)?;
        let (range, selection) = if partial {
            if matches!(session.source, super::ReadSource::Sync(..)) {
                if session.read_into_storage().is_some()
                    && selection
                        .should_split_slice_at_gaps(self.effective_raw_gap(session.coalescing.0))
                {
                    return session
                        .read_slice_runs(key, Some(estimate as u64), vec![(0, selection)])
                        .await;
                }
                selection.partition_slice_across_readers(session.driver.readers);
            }
            let direct = selection.slices_only();
            let split_remote = matches!(session.source, super::ReadSource::Async(..))
                && selection.should_split_slice_at_gaps(session.coalescing.0);
            let mut windows = selection.raw_read_windows();
            if windows.len() > 1
                || split_remote
                || (session.read_into_storage().is_some() && direct)
            {
                let parts = windows.collect::<Result<Vec<_>>>()?;
                return shards::Group {
                    reader: self.clone(),
                    shape,
                    compute,
                }
                .read_coalesced_ranges(session, key, parts, Some(estimate as u64), raw)
                .await;
            }
            let (bytes, part) = windows.next().ok_or("missing projection")??;
            let range = if bytes == (0..estimate as u64) {
                WHOLE
            } else {
                ByteRange::new(bytes)
            };
            (range, part)
        } else {
            (WHOLE, selection)
        };
        let reader = self.clone();
        // Copying every byte of a raw chunk costs as much as reading it.
        let on_reader = raw && selection.selected_bytes() < estimate;
        session
            .read_and_consume(&key, range, estimate, on_reader, move |block| {
                let Some(block) = block else {
                    return selection.consume_decoded_chunk(None);
                };
                if raw {
                    if block.size.is_some_and(|n| n != estimate as u64) {
                        return Err("unexpected raw chunk size".into());
                    }
                    return reader.consume_raw(selection, &block.bytes);
                }
                reader.decode_chunk(&shape, selection, block.bytes, &compute)
            })
            .await
    }

    fn consume_raw(&self, mut selection: Destination<'_>, bytes: &[u8]) -> Result<()> {
        if let Some(mut target) = selection.decode_target()? {
            return zarrs_codec::decode_into_array_bytes_target(
                self.codec.data_type(),
                &zarrs::array::ArrayBytes::new_flen(bytes),
                &mut target,
            );
        }
        selection.consume_decoded_chunk(Some(bytes))
    }

    fn element_size(&self) -> Result<usize> {
        Ok(self
            .codec
            .data_type()
            .as_fixed()
            .ok_or("fixed-size chunks required")?
            .size())
    }

    fn decode_chunk(
        &self,
        shape: &ChunkShape,
        mut selection: Destination<'_>,
        bytes: Bytes,
        compute: &ComputeResources,
    ) -> Result<()> {
        let size = self.element_size()?;
        let len = chunk_byte_len(shape, size)?;
        if let Some(mut target) = selection.decode_target()? {
            return self.codec.decode_into(
                CowBytes::Shared(bytes).into(),
                shape,
                &mut target,
                &self.options,
                compute,
            );
        }
        let mut buffer = self.scratch.take(len);
        let dims = bytemuck::must_cast_slice::<_, u64>(shape);
        let spare = &mut buffer.spare_capacity_mut()[..len];
        // SAFETY: this worker owns the entire contiguous scratch allocation.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                unsafe_cell_slice::UnsafeCellSlice::new(spare),
                size,
                dims,
                ArraySubset::new_with_shape(dims),
            )
        }?;
        let mut target = ArrayBytesTarget::Fixed(view);
        self.codec.decode_into(
            CowBytes::Shared(bytes).into(),
            shape,
            &mut target,
            &self.options,
            compute,
        )?;
        // SAFETY: successful decode_into initialized the complete fixed-size target.
        unsafe {
            buffer.set_len(len);
        }
        let result = selection.consume_decoded_chunk(Some(&buffer));
        self.scratch.recycle(buffer);
        result
    }
}

fn chunk_byte_len(shape: &ChunkShape, size: usize) -> Result<usize> {
    shape
        .iter()
        .try_fold(size, |n, dim| {
            n.checked_mul(usize::try_from(dim.get()).ok()?)
        })
        .filter(|&len| isize::try_from(len).is_ok())
        .ok_or_else(|| "decoded chunk size overflow".into())
}
