use pyo3::PyResult;
use zarrs::array::{
    ArrayCodecTraits, CodecOptions, RecommendedConcurrency, Resources,
    concurrency::calc_concurrency_outer_inner,
};

use crate::{CodecPipelineImpl, chunk_item::ChunkItem, utils::PyCodecErrExt as _};

pub trait ChunkConcurrentLimitAndCodecOptions {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions, Resources)>>;
}

impl ChunkConcurrentLimitAndCodecOptions for Vec<ChunkItem> {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions, Resources)>> {
        let num_chunks = self.len();
        let Some(item) = self.first() else {
            return Ok(None);
        };

        let codec_concurrency = codec_pipeline_impl
            .codec_chain
            .recommended_concurrency(&item.shape)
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
        // zarrs 0.24: the compute target moved out of CodecOptions into per-call Resources.
        let codec_options = codec_pipeline_impl.codec_options.clone();
        let resources = Resources::default().with_compute_target(codec_concurrent_limit);
        Ok(Some((chunk_concurrent_limit, codec_options, resources)))
    }
}
