use pyo3::PyResult;
use std::sync::{Arc, Condvar, Mutex, Weak};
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
        let num_chunks = self.len();
        let Some(item) = self.first() else {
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
}

/// Share readers across pipelines configured with the same concurrency.
/// The last pipeline to close releases its workers.
pub(crate) fn reader_pool(
    workers: usize,
) -> Result<Arc<rayon::ThreadPool>, rayon::ThreadPoolBuildError> {
    use std::collections::BTreeMap;

    static POOLS: Mutex<BTreeMap<usize, Weak<rayon::ThreadPool>>> = Mutex::new(BTreeMap::new());
    let mut pools = POOLS.lock().unwrap();
    if let Some(pool) = pools.get(&workers).and_then(Weak::upgrade) {
        return Ok(pool);
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?,
    );
    pools.retain(|_, pool| pool.strong_count() > 0);
    pools.insert(workers, Arc::downgrade(&pool));
    Ok(pool)
}

struct Capacity {
    pending_reads: usize,
    free_decoders: usize,
}

struct Slots {
    state: Mutex<PyResult<Capacity>>,
    ready: Condvar,
}

/// Release capacity even when decoding unwinds.
struct Permit<'a>(&'a Slots);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if let Ok(state) = &mut *self.0.state.lock().unwrap() {
            state.free_decoders += 1;
            self.0.ready.notify_one();
        }
    }
}

impl Slots {
    /// Decide before waiting. A reader that had to wait always hands off.
    fn finish_read(&self) -> Option<(Permit<'_>, bool)> {
        let mut guard = self.state.lock().unwrap();
        let state = guard.as_mut().ok()?;
        state.pending_reads -= 1;
        let inline = state.free_decoders > 0 && state.pending_reads == 0;
        let mut guard = self
            .ready
            .wait_while(
                guard,
                |state| matches!(state, Ok(capacity) if capacity.free_decoders == 0),
            )
            .unwrap();
        guard.as_mut().ok()?.free_decoders -= 1;
        Some((Permit(self), inline))
    }

    fn fail(&self, error: pyo3::PyErr) {
        let mut state = self.state.lock().unwrap();
        if state.is_ok() {
            *state = Err(error);
            self.ready.notify_all();
        }
    }
}

/// Only the last completed read may decode on its reader. Other readers
/// submit to the decode pool, holding at most one extra chunk each.
pub(crate) fn read_ahead<I: Sync, B: Send>(
    readers: &rayon::ThreadPool,
    items: &[I],
    decode_limit: usize,
    fetch: impl Fn(&I) -> PyResult<B> + Sync,
    decode: impl Fn(&I, B) -> PyResult<()> + Sync,
) -> PyResult<()> {
    let per_reader = items.len().div_ceil(readers.current_num_threads()).max(1);
    let available = items.len().min(rayon::current_num_threads());
    let width = if decode_limit == 0 {
        available
    } else {
        available.min(decode_limit)
    };
    let slots = Slots {
        state: Mutex::new(Ok(Capacity {
            pending_reads: items.len(),
            free_decoders: width,
        })),
        ready: Condvar::new(),
    };
    let (fetch, decode, capacity) = (&fetch, &decode, &slots);
    rayon::in_place_scope(|decoders| {
        readers.in_place_scope(|scope| {
            for group in items.chunks(per_reader) {
                scope.spawn(move |_| {
                    for item in group {
                        let bytes = match fetch(item) {
                            Ok(bytes) => bytes,
                            Err(error) => return capacity.fail(error),
                        };
                        let Some((permit, inline)) = capacity.finish_read() else {
                            return;
                        };
                        let run = move || {
                            let _permit = permit;
                            if let Err(error) = decode(item, bytes) {
                                capacity.fail(error);
                            }
                        };
                        if inline {
                            run();
                        } else {
                            decoders.spawn(move |_| run());
                        }
                    }
                });
            }
        });
    });
    slots.state.into_inner().unwrap().map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn final_read_that_waited_must_still_dispatch() {
        let slots = Slots {
            state: Mutex::new(Ok(Capacity {
                pending_reads: 2,
                free_decoders: 1,
            })),
            ready: Condvar::new(),
        };
        let (first, inline) = slots.finish_read().unwrap();
        assert!(!inline);
        std::thread::scope(|scope| {
            let release = scope.spawn(|| {
                let start = Instant::now();
                while slots.state.lock().unwrap().as_ref().unwrap().pending_reads != 0 {
                    assert!(start.elapsed() < Duration::from_secs(3));
                    std::thread::yield_now();
                }
                drop(first);
            });
            let (_permit, inline) = slots.finish_read().unwrap();
            assert!(!inline);
            release.join().unwrap();
        });
    }
}
