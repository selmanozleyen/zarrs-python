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
fn shared_worker_pool(kind: &'static str, width: usize) -> Result<Arc<WorkerPool>> {
    #[derive(Default)]
    struct Registry {
        live: HashMap<(&'static str, usize), Weak<WorkerPool>>,
        // Keep only the most recently created pool per stage warm between arrays.
        warm: HashMap<&'static str, Arc<WorkerPool>>,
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
    let pool = Arc::new(WorkerPool {
        pool: ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(move |i| format!("zarrs-{kind}-{i}"))
            .build()
            .map_err(|e| CodecError::Other(e.to_string()))?,
        width,
        tasks: AtomicUsize::new(0),
    });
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

/// The threads of one stage, shared by every array that uses the same width.
struct WorkerPool {
    pool: ThreadPool,
    width: usize,
    /// Queued and running tasks.
    tasks: AtomicUsize,
}

struct Task<'a>(&'a WorkerPool);

impl Drop for Task<'_> {
    fn drop(&mut self) {
        self.0.tasks.fetch_sub(1, Ordering::Relaxed);
    }
}

// The counts only pick a thread for work that is correct on any of them.
impl WorkerPool {
    fn enter(&self) -> Task<'_> {
        self.tasks.fetch_add(1, Ordering::Relaxed);
        Task(self)
    }

    /// Count a task that runs on another thread, unless every worker is taken.
    fn try_enter(&self) -> Option<Task<'_>> {
        let add = |n| (n < self.width).then_some(n + 1);
        self.tasks
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, add)
            .ok()?;
        Some(Task(self))
    }

    fn has_waiting_tasks(&self) -> bool {
        self.tasks.load(Ordering::Relaxed) > self.width
    }
}

/// A pool and the scope that lets its tasks borrow from the current call.
#[derive(Clone, Copy)]
struct Workers<'s, 'env> {
    pool: &'env WorkerPool,
    scope: &'s Scope<'env>,
}

impl<'env> Workers<'_, 'env> {
    async fn run<T: Send + 'env>(self, f: impl FnOnce() -> Result<T> + Send + 'env) -> Result<T> {
        let (send, recv) = oneshot::channel();
        let task = self.pool.enter();
        self.scope.spawn(move |_| {
            let result = f();
            drop(task);
            let _ = send.send(result);
        });
        recv.await
            .map_err(|_| CodecError::from("read pipeline worker stopped"))?
    }
}

struct Pools {
    read: Option<Arc<WorkerPool>>,
    decode: Arc<WorkerPool>,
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
                sole: false,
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
        run: impl FnOnce(ReadSource<'_, 'env>, Workers<'_, 'env>) -> Result<()>,
    ) -> Result<()> {
        let pools = self
            .read_driver
            .pools(matches!(self.read_backend, ReadBackend::Local(_)))?;
        let decode = &*pools.decode;
        decode.pool.in_place_scope(|scope| {
            let decode = Workers {
                pool: decode,
                scope,
            };
            match &self.read_backend {
                ReadBackend::Async(store) => run(ReadSource::Async(store, &pools.requests), decode),
                ReadBackend::Local(reader) => {
                    let pool = pools.read.as_deref().ok_or("missing reader pool")?;
                    pool.pool.in_place_scope(|scope| {
                        let read = Workers { pool, scope };
                        let source = ReadSource::Sync(&self.readable_store, read, reader.as_ref());
                        run(source, decode)
                    })
                }
            }
        })
    }
}

#[derive(Clone, Copy)]
enum ReadSource<'a, 'env> {
    Sync(
        &'env SyncReadableStorage,
        Workers<'a, 'env>,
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
    decode: Workers<'s, 'env>,
    budget: &'env Budget,
    coalescing: (u64, u64),
    // The call consists of a single read.
    sole: bool,
}

impl<'env> ReadSession<'_, 'env> {
    // A sole read has nothing to overlap with, so the calling thread can run it
    // in place of an idle reader.
    async fn run_on_reader<T: Send + 'env>(
        self,
        read: Workers<'_, 'env>,
        f: impl FnOnce() -> Result<T> + Send + 'env,
    ) -> Result<T> {
        if self.sole
            && let Some(_task) = read.pool.try_enter()
        {
            return f();
        }
        read.run(f).await
    }

    fn max_in_flight(self) -> usize {
        self.driver.readers + self.driver.decoders
    }

    // A block is consumed by its reader if no other read waits for the thread,
    // in place of an idle decoder. Only the decode pool runs work that is
    // parallel in itself. Keep callbacks off the executor that polls native
    // storage futures.
    async fn read_and_consume<T: Send + 'env>(
        self,
        key: &StoreKey,
        range: ByteRange,
        estimate: usize,
        consumer: Consumer,
        consume: impl FnOnce(Option<ReadBlock<'env>>) -> Result<T> + Send + 'env,
    ) -> Result<T> {
        let n = match range {
            ByteRange::FromStart(_, Some(n)) | ByteRange::Suffix(n) => {
                usize::try_from(n).map_err(|_| "range too large")?
            }
            ByteRange::FromStart(_, None) => estimate.max(1),
        };
        let permit = self.budget.reserve_bytes(n).await;
        let block = move |value: Option<(Bytes, Option<u64>)>| {
            let Some((bytes, size)) = value else {
                return Ok(None);
            };
            if !matches!(range, ByteRange::FromStart(_, None)) && bytes.len() != n {
                return Err(CodecError::from("incorrect range length"));
            }
            Ok(Some(ReadBlock {
                bytes,
                size,
                _permit: permit,
            }))
        };
        let (block, consume) = match self.source {
            ReadSource::Sync(store, read, _) => {
                let key = key.clone();
                let (readers, decoders) = (read.pool, self.decode.pool);
                let on_reader = move || {
                    let block = block(read_range(store, &key, range)?)?;
                    let _decoder = match consumer {
                        Consumer::Reader => None,
                        Consumer::Any if !readers.has_waiting_tasks() => {
                            let Some(task) = decoders.try_enter() else {
                                return Ok(Err((block, consume)));
                            };
                            Some(task)
                        }
                        _ => return Ok(Err((block, consume))),
                    };
                    consume(block).map(Ok)
                };
                match self.run_on_reader(read, on_reader).await? {
                    Ok(consumed) => return Ok(consumed),
                    Err(block) => block,
                }
            }
            ReadSource::Async(store, requests) => {
                let _request = requests.acquire().await.map_err(|_| "closed pipeline")?;
                (block(async_read_range(store, key, range).await?)?, consume)
            }
        };
        self.decode.run(move || consume(block)).await
    }
}

/// Who may consume a block of a local read.
#[derive(Clone, Copy)]
enum Consumer {
    /// Copying costs less than handing the block over.
    Reader,
    Decoder,
    Any,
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
