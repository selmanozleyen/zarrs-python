use pyo3::PyResult;
use zarrs::array::{
    ArrayCodecTraits, CodecOptions, RecommendedConcurrency,
    concurrency::calc_concurrency_outer_inner,
};

use crate::{CodecPipelineImpl, chunk_item::ChunkItem, utils::PyCodecErrExt as _};

pub trait ChunkConcurrentLimitAndCodecOptions {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions)>>;
}

impl ChunkConcurrentLimitAndCodecOptions for Vec<ChunkItem> {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions)>> {
        chunk_concurrent_limit_and_codec_options(codec_pipeline_impl, self.len(), self.first())
    }
}

/// The items of a read, grouped by chunk: the chunks are what is read concurrently.
impl ChunkConcurrentLimitAndCodecOptions for Vec<Vec<ChunkItem>> {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions)>> {
        chunk_concurrent_limit_and_codec_options(
            codec_pipeline_impl,
            self.len(),
            self.first().and_then(|items| items.first()),
        )
    }
}

fn chunk_concurrent_limit_and_codec_options(
    codec_pipeline_impl: &CodecPipelineImpl,
    num_chunks: usize,
    item: Option<&ChunkItem>,
) -> PyResult<Option<(usize, CodecOptions)>> {
    let Some(item) = item else {
        return Ok(None);
    };

    let codec_concurrency = codec_pipeline_impl
        .codec_chain
        .recommended_concurrency(&item.shape, &codec_pipeline_impl.data_type)
        .map_codec_err()?;

    let min_concurrent_chunks =
        std::cmp::min(codec_pipeline_impl.chunk_concurrent_minimum, num_chunks);
    let max_concurrent_chunks =
        std::cmp::max(codec_pipeline_impl.chunk_concurrent_maximum, num_chunks);
    let (chunk_concurrent_limit, codec_concurrent_limit) = calc_concurrency_outer_inner(
        codec_pipeline_impl.num_threads,
        &RecommendedConcurrency::new(min_concurrent_chunks..max_concurrent_chunks),
        &codec_concurrency,
    );
    let codec_options = codec_pipeline_impl
        .codec_options
        .with_concurrent_target(codec_concurrent_limit);
    Ok(Some((chunk_concurrent_limit, codec_options)))
}
