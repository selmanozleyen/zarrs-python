//! Scoped storage reads and independent decoding for a Python output buffer.
use crate::{ChunkItem, CodecPipelineImpl, store::ReadBackend};
use std::mem::MaybeUninit;
use zarrs::array::CodecError;
use zarrs::storage::storage_adapter::async_to_sync::AsyncToSyncBlockOn;

use zarrs::storage::AsyncReadableStorage;
use zarrs::storage::{Bytes, StoreKey, SyncReadableStorage, byte_range::ByteRange};

use futures::StreamExt;
use rayon::{Scope, ThreadPool, ThreadPoolBuilder};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tokio::sync::{Semaphore, oneshot};

type Result<T> = std::result::Result<T, CodecError>;
// Keep whole reads on get(). For partial reads retain the reported object size
// so a suffix index can be validated without a second storage request.
#[ambisync::ambisync(sync(name = "read_range", types(AsyncReadableStorage => SyncReadableStorage)))]
async fn async_read_range(
    store: &AsyncReadableStorage,
    key: &StoreKey,
    range: ByteRange,
) -> Result<Option<(Bytes, Option<u64>)>> {
    if range == ByteRange::FromStart(0, None) {
        return Ok(store.get(key).await?.map(|bytes| {
            let size = bytes.len() as u64;
            (bytes, Some(size))
        }));
    }
    let Some(mut parts) = store
        .get_partial_many(key, Box::new(std::iter::once(range)))
        .await?
    else {
        return Ok(None);
    };
    let bytes = parts.values.next().await.ok_or("missing range")??;
    let size = match (parts.size, range) {
        (None, ByteRange::Suffix(_)) => store.size_key(key).await?,
        (size, _) => size,
    };
    Ok(Some((bytes, size)))
}

// Share a pool across live arrays of the same width, without fixing settings
// to those of the first call or retaining every configuration forever.
fn shared_worker_pool(kind: &'static str, width: usize) -> Result<Arc<ThreadPool>> {
    #[derive(Default)]
    struct Registry {
        live: HashMap<(&'static str, usize), Weak<ThreadPool>>,
        // Keep only the most recently created pool per stage warm between arrays.
        warm: HashMap<&'static str, Arc<ThreadPool>>,
    }
    static POOLS: OnceLock<Mutex<Registry>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(pool) = pools.live.get(&(kind, width)).and_then(Weak::upgrade) {
        return Ok(pool);
    }
    pools.live.retain(|_, pool| pool.strong_count() > 0);
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(move |i| format!("zarrs-{kind}-{i}"))
            .build()
            .map_err(|e| CodecError::Other(e.to_string()))?,
    );
    pools.live.insert((kind, width), Arc::downgrade(&pool));
    pools.warm.insert(kind, pool.clone());
    Ok(pool)
}

pub(crate) struct ReadDriver {
    readers: usize,
    decoders: usize,
    ahead: usize,
    reader: ChunkReader,
    pools: OnceLock<Pools>,
}

// The chunks or shards of all calls in progress. Arrays share the worker pools,
// so they share the count. A stale value only picks the slower of two correct paths.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

struct ActiveJobs {
    jobs: usize,
    others: usize,
}

impl ActiveJobs {
    fn add(jobs: usize) -> Self {
        let others = ACTIVE.fetch_add(jobs, Ordering::Relaxed);
        Self { jobs, others }
    }
}

impl Drop for ActiveJobs {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(self.jobs, Ordering::Relaxed);
    }
}

struct Pools {
    read: Option<Arc<ThreadPool>>,
    decode: Arc<ThreadPool>,
    requests: Semaphore,
}

impl ReadDriver {
    pub(crate) fn new(
        readers: Option<usize>,
        decoders: Option<usize>,
        ahead: usize,
        reader: ChunkReader,
        threads: usize,
        chunk_maximum: usize,
    ) -> Self {
        Self {
            readers: readers.unwrap_or(threads.min(chunk_maximum).max(1)),
            decoders: decoders.unwrap_or(threads.max(1)),
            ahead,
            reader,
            pools: OnceLock::new(),
        }
    }

    fn pools(&self, blocking: bool) -> Result<&Pools> {
        if let Some(pools) = self.pools.get() {
            return Ok(pools);
        }
        if self.readers > rayon::max_num_threads() || self.decoders > rayon::max_num_threads() {
            return Err("invalid read pipeline limits".into());
        }
        let pools = Pools {
            read: blocking
                .then(|| shared_worker_pool("read", self.readers))
                .transpose()?,
            decode: shared_worker_pool("decode", self.decoders)?,
            requests: Semaphore::new(self.readers),
        };
        Ok(self.pools.get_or_init(|| pools))
    }
}

impl CodecPipelineImpl {
    pub(crate) fn read_projections(
        &self,
        items: Vec<ChunkItem>,
        shape: &[u64],
        data: &mut [MaybeUninit<u8>],
        coalescing: Option<(u64, u64)>,
    ) -> Result<()> {
        let driver = &self.read_driver;
        let budget = Budget::new(driver.ahead);
        self.read_scope(|source, decode| {
            // Older callers may omit array limits. Only local files have a second ceiling.
            let (gap, mut limit) = coalescing.unwrap_or((1 << 20, 1 << 20));
            if let (ReadSource::Sync(..), Some(local)) = (source, self.local_max_coalesced_bytes) {
                limit = limit.min(local);
            }
            let session = ReadSession {
                driver,
                source,
                decode,
                budget: &budget,
                coalescing: (gap, limit),
                jobs: usize::MAX,
                others: 0,
            };
            let read = driver
                .reader
                .read_projections_into(session, items, shape, data);
            match source {
                ReadSource::Async(..) => crate::runtime::tokio_block_on().block_on(read),
                ReadSource::Sync(..) => futures::executor::block_on(read),
            }
        })
    }

    // Both scopes drain all borrowed writers, including on errors.
    fn read_scope<'env>(
        &'env self,
        run: impl FnOnce(ReadSource<'_, 'env>, &Scope<'env>) -> Result<()>,
    ) -> Result<()> {
        let pools = self
            .read_driver
            .pools(matches!(self.read_backend, ReadBackend::Local(_)))?;
        pools
            .decode
            .in_place_scope(|decode| match &self.read_backend {
                ReadBackend::Async(store) => run(ReadSource::Async(store, &pools.requests), decode),
                ReadBackend::Local(reader) => pools
                    .read
                    .as_ref()
                    .ok_or("missing reader pool")?
                    .in_place_scope(|read| {
                        run(
                            ReadSource::Sync(&self.readable_store, read, reader.as_ref()),
                            decode,
                        )
                    }),
            })
    }
}

#[derive(Clone, Copy)]
enum ReadSource<'a, 'env> {
    Sync(
        &'env SyncReadableStorage,
        &'a Scope<'env>,
        Option<&'env zarrs::filesystem::FilesystemReader>,
    ),
    Async(&'a AsyncReadableStorage, &'a Semaphore),
}

impl ReadSource<'_, '_> {
    fn supports_get_partial(self) -> bool {
        match self {
            Self::Sync(store, ..) => store.supports_get_partial(),
            Self::Async(store, _) => store.supports_get_partial(),
        }
    }
}

#[derive(Clone, Copy)]
struct ReadSession<'s, 'env> {
    driver: &'s ReadDriver,
    source: ReadSource<'s, 'env>,
    decode: &'s Scope<'env>,
    budget: &'env Budget,
    coalescing: (u64, u64),
    // Independent reads of this call, each followed by one decode or copy,
    // and the jobs of other calls when this one started.
    jobs: usize,
    others: usize,
}

async fn run_on_worker<'env, T: Send + 'env>(
    scope: &Scope<'env>,
    f: impl FnOnce() -> Result<T> + Send + 'env,
) -> Result<T> {
    let (send, recv) = oneshot::channel();
    scope.spawn(move |_| {
        let _ = send.send(f());
    });
    recv.await
        .map_err(|_| CodecError::from("read pipeline worker stopped"))?
}

impl<'env> ReadSession<'_, 'env> {
    // Each job can have a reader and a decoder to itself.
    fn has_free_workers(self) -> bool {
        let workers = self.driver.readers.min(self.driver.decoders);
        self.jobs.saturating_add(self.others) <= workers
    }

    // A sole job has nothing to overlap with, so the calling thread runs it.
    async fn run_on_reader<T: Send + 'env>(
        self,
        scope: &Scope<'env>,
        f: impl FnOnce() -> Result<T> + Send + 'env,
    ) -> Result<T> {
        if self.jobs == 1 && self.has_free_workers() {
            return f();
        }
        run_on_worker(scope, f).await
    }

    fn with_reads(self, reads: usize) -> Self {
        Self {
            jobs: self.jobs.saturating_mul(reads),
            ..self
        }
    }

    fn max_in_flight(self) -> usize {
        self.driver.readers + self.driver.decoders
    }
    async fn fetch_range(
        self,
        key: &StoreKey,
        range: ByteRange,
        estimate: usize,
    ) -> Result<Option<ReadBlock<'env>>> {
        self.fetch_map(key, range, estimate, Ok).await
    }

    // Handing a block to a decoder pays off only if its reader has another read
    // to start. Finish on the reader if a decoder is available for every job, or
    // if the caller asks for it because consuming costs less than reading.
    // Keep callbacks off the executor that polls native storage futures.
    async fn read_and_consume(
        self,
        key: &StoreKey,
        range: ByteRange,
        estimate: usize,
        on_reader: bool,
        consume: impl FnOnce(Option<ReadBlock<'env>>) -> Result<()> + Send + 'env,
    ) -> Result<()> {
        if (on_reader || self.has_free_workers()) && matches!(self.source, ReadSource::Sync(..)) {
            self.fetch_map(key, range, estimate, consume).await
        } else {
            let block = self.fetch_range(key, range, estimate).await?;
            run_on_worker(self.decode, move || consume(block)).await
        }
    }

    async fn fetch_map<T: Send + 'env>(
        self,
        key: &StoreKey,
        range: ByteRange,
        estimate: usize,
        consume: impl FnOnce(Option<ReadBlock<'env>>) -> Result<T> + Send + 'env,
    ) -> Result<T> {
        let n = match range {
            ByteRange::FromStart(_, Some(n)) | ByteRange::Suffix(n) => {
                usize::try_from(n).map_err(|_| "range too large")?
            }
            ByteRange::FromStart(_, None) => estimate.max(1),
        };
        let permit = self.budget.reserve_bytes(n).await;
        let finish = move |result: Option<(Bytes, Option<u64>)>| {
            let Some((bytes, size)) = result else {
                return consume(None);
            };
            if !matches!(range, ByteRange::FromStart(_, None)) && bytes.len() != n {
                return Err("incorrect range length".into());
            }
            consume(Some(ReadBlock {
                bytes,
                size,
                _permit: permit,
            }))
        };
        match self.source {
            ReadSource::Sync(store, read, _) => {
                let key = key.clone();
                self.run_on_reader(read, move || finish(read_range(store, &key, range)?))
                    .await
            }

            ReadSource::Async(store, requests) => {
                let _request = requests.acquire().await.map_err(|_| "closed pipeline")?;
                let value = async_read_range(store, key, range).await?;
                finish(value)
            }
        }
    }
}

use tokio::sync::SemaphorePermit;
// One reservation covers the backing allocation, including any gaps between
// the logical ranges. An over-budget request is admitted alone.
struct Budget {
    bytes: Semaphore,
    limit: usize,
    quantum: usize,
}

impl Budget {
    fn new(limit: usize) -> Self {
        let quantum = limit
            .div_ceil(Semaphore::MAX_PERMITS.min(u32::MAX as usize))
            .max(1);
        let limit = limit.div_ceil(quantum);
        Self {
            bytes: Semaphore::new(limit),
            limit,
            quantum,
        }
    }
    async fn reserve_bytes(&self, bytes: usize) -> SemaphorePermit<'_> {
        let n = bytes.div_ceil(self.quantum).min(self.limit);
        self.bytes
            .acquire_many(u32::try_from(n).expect("budget fits"))
            .await
            .expect("open budget")
    }
}

struct ReadBlock<'a> {
    bytes: Bytes,
    size: Option<u64>,
    _permit: SemaphorePermit<'a>,
}
mod chunks;
pub(crate) use chunks::ChunkReader;
