//! Fixed-size reads for one codec pipeline.
mod projections;
use projections::Destination;
mod scratch;
mod shards;
use super::{ReadSession, Result};
use futures::{TryStreamExt, stream};
use scratch::DecodeScratch;
use shards::Group;
use std::sync::Arc;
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
        let session = ReadSession {
            sole: requests.len() == 1,
            ..session
        };
        stream::iter(requests.into_iter().map(Ok))
            .try_for_each_concurrent(session.max_in_flight(), |(key, shape, selection)| {
                self.read_chunk(session, key, shape, selection, compute.clone())
            })
            .await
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
            let reader = Self {
                codec: Arc::clone(shard.inner_codecs()),
                ..self.clone()
            };
            return Group::new(reader, shard.subchunk_shape().clone(), compute, raw)?
                .read_shard(session, key, shape, selection, shard)
                .await;
        }
        let group = Group::new(self.clone(), shape, compute, raw)?;
        let len = group.chunk_len;
        if !raw {
            return session
                .read_and_consume(
                    &key,
                    WHOLE,
                    len,
                    group.consumer(1),
                    move |block| match block {
                        Some(block) => group.reader.decode_chunk(
                            &group.shape,
                            selection,
                            block.bytes,
                            &group.compute,
                        ),
                        None => selection.consume_decoded_chunk(None),
                    },
                )
                .await;
        }
        // An unsharded raw chunk is read like a shard with a single inner chunk.
        let parts = if partial {
            if matches!(session.source, super::ReadSource::Sync(..))
                && !group.reads_slice_runs(session, &selection)
            {
                selection.partition_slice_across_readers(session.driver.readers);
            }
            selection.raw_read_windows().collect::<Result<_>>()?
        } else {
            vec![(0..len as u64, selection)]
        };
        group
            .read_coalesced_ranges(session, key, parts, Some(len as u64))
            .await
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
        let decode = |target: &mut ArrayBytesTarget<'_>| {
            let bytes = CowBytes::Shared(bytes).into();
            self.codec
                .decode_into(bytes, shape, target, &self.options, compute)
        };
        if let Some(mut target) = selection.decode_target()? {
            return decode(&mut target);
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
        decode(&mut ArrayBytesTarget::Fixed(view))?;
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
