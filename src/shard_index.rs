//! Where an innermost chunk lives inside its shard, through any number of sharding levels.

use std::sync::Arc;

use pyo3::PyResult;
use zarrs::array::codec::array_to_bytes::sharding::{ShardingCodecBound, ShardingPartialDecoder};
use zarrs::array::{
    ChunkShape, CodecChainBound, CodecOptions, Resources, SyncBytesPartialDecoderTraits,
};

use crate::utils::PyCodecErrExt as _;

/// A sharding level's decoder over any byte source.
pub(crate) type ShardDecoder = ShardingPartialDecoder<dyn SyncBytesPartialDecoderTraits>;

pub(crate) struct ShardInfo {
    /// Outermost first; empty when not sharded.
    levels: Vec<ShardingCodecBound>,
    /// The codecs that decode an innermost chunk.
    pub inner_chain: Arc<CodecChainBound>,
}

impl ShardInfo {
    /// A sharding level with a codec beside it is not descended into: its whole chunk is the
    /// innermost chunk, decoded by the chain from that level down.
    pub fn from_codec_chain(chain: &Arc<CodecChainBound>) -> Self {
        let mut levels = Vec::new();
        let mut current = chain.clone();
        while let Some(sharding) = current
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
        {
            if !current.array_to_array_codecs().is_empty()
                || !current.bytes_to_bytes_codecs().is_empty()
            {
                break;
            }
            levels.push(sharding.clone());
            current = sharding.inner_codecs().clone();
        }
        Self {
            levels,
            inner_chain: current,
        }
    }

    /// The innermost chunk shape, `None` when not sharded.
    pub fn subchunk_shape(&self) -> Option<&ChunkShape> {
        self.levels.last().map(ShardingCodecBound::subchunk_shape)
    }

    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    pub fn subchunk_shape_at(&self, depth: usize) -> &ChunkShape {
        self.levels[depth].subchunk_shape()
    }

    /// A partial decoder for one level of one shard.
    pub fn level_decoder(
        &self,
        depth: usize,
        input: Arc<dyn SyncBytesPartialDecoderTraits>,
        shard_shape: ChunkShape,
        options: &CodecOptions,
        resources: &Resources,
    ) -> PyResult<ShardDecoder> {
        let level = &self.levels[depth];
        ShardingPartialDecoder::new(
            input,
            &shard_shape,
            level.subchunk_shape().clone(),
            self.inner_chain.clone(),
            level.index_codecs(),
            level.index_location(),
            options,
            resources,
            level.options().clone(),
        )
        .map_codec_err()
    }
}
