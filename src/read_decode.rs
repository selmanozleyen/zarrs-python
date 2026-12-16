//! Reading and decoding the innermost chunks of one call, concurrently.
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use futures::StreamExt as _;
use futures::stream::FuturesUnordered;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::{PyResult, Python};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::chunk_grid::api::iterators::ContiguousLinearisedIndices;
use zarrs::array::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset,
    ArrayToBytesCodecDecodeIntoExt, CodecChainBound, CowBytes, Resources,
    SyncBytesPartialDecoderTraits, ravel_indices,
};
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{Bytes, StoreKey};

use crate::CodecPipelineImpl;
use crate::chunk_item::ReadItem;
use crate::pool::{Batch, QueuePool, batch, cores, default_widths, keep_first};
use crate::shard_index::{ShardDecoder, ShardInfo};
use crate::store::AsyncReadableStorage;
use tokio::sync::Semaphore;
use zarrs::array::codec::api::ByteIntervalPartialDecoder;

use crate::utils::{PyCodecErrExt as _, PyErrExt as _, key_partial_decoder};

/// Add `$n` to a counter that the `stats` read-back functions report. Compiled out without the
/// `stats` feature, so a released build keeps no counters.
macro_rules! count {
    ($counter:ident, $n:expr) => {
        #[cfg(feature = "stats")]
        $counter.fetch_add($n, Ordering::Relaxed);
    };
}

/// The per-array state a decode needs, shared by every job of a call.
struct JobContext<'a> {
    raw: bool,
    pipeline: &'a CodecPipelineImpl,
    shard: &'a ShardInfo,
    /// One decode per job: the decode pool, not the codec, is the parallelism.
    resources: Resources,
    element_size: usize,
    /// The inner chunk when sharded, the chunk when not.
    decode_shape: &'a [NonZeroU64],
    whole_chunk: ArraySubset,
    output: UnsafeCellSlice<'a, u8>,
    /// Undecoded bytes the readers may hold ahead of the decoders.
    read_ahead: ReadAhead,
}

/// Bytes read but not yet decoded, bounded so the read pool cannot run arbitrarily far ahead
/// of the decode pool: a reader waits until its chunk fits. A chunk larger than the whole
/// budget still goes, alone, so nothing waits forever.
struct ReadAhead {
    limit: usize,
    held: Mutex<usize>,
    freed: std::sync::Condvar,
    /// `freed` for the async reader, which waits on landed reads and freed bytes at once.
    freed_async: tokio::sync::Notify,
}

impl ReadAhead {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            held: Mutex::new(0),
            freed: std::sync::Condvar::new(),
            freed_async: tokio::sync::Notify::new(),
        }
    }

    /// Wait for room for `want` bytes and hold them until the guard is dropped, which a panic
    /// does too: a leaked hold would leave every later reader waiting forever.
    fn acquire(&self, want: usize) -> Held<'_> {
        let want = want.min(self.limit);
        let mut held = self.held.lock().expect("read-ahead poisoned");
        while *held > 0 && *held + want > self.limit {
            held = self.freed.wait(held).expect("read-ahead poisoned");
        }
        *held += want;
        Held {
            ahead: self,
            bytes: want,
        }
    }

    /// `acquire` if there is room now, else `None`.
    fn try_acquire(&self, want: usize) -> Option<Held<'_>> {
        let want = want.min(self.limit);
        let mut held = self.held.lock().expect("read-ahead poisoned");
        if *held > 0 && *held + want > self.limit {
            return None;
        }
        *held += want;
        Some(Held {
            ahead: self,
            bytes: want,
        })
    }
}

/// Read-ahead bytes held by one read and its decodes; given back on drop.
struct Held<'a> {
    ahead: &'a ReadAhead,
    bytes: usize,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        *self
            .ahead
            .held
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) -= self.bytes;
        self.ahead.freed.notify_all();
        // Stored if nobody waits yet, so a release between `try_acquire` and the wait is kept.
        self.ahead.freed_async.notify_one();
    }
}

/// The default read-ahead: enough for the read pool to keep many small chunks in flight, few
/// enough large ones that undecoded bytes stay a fraction of a typical output.
pub(crate) const READ_AHEAD_BYTES: usize = 256 << 20;

/// Shard index decoders: by shard key, then by the subchunk path to the level (empty for 0).
pub(crate) type IndexCache = HashMap<StoreKey, HashMap<Vec<u64>, Arc<ShardDecoder>>>;

/// Where an innermost chunk's bytes are in its store value: `(offset, length)`, the length
/// `None` for a whole unsharded chunk of unknown size.
type Extent = (u64, Option<u64>);

/// The inner chunk is stored as its elements in this machine's order: no codec to run.
fn is_raw(chain: &CodecChainBound, shape: &[NonZeroU64]) -> PyResult<bool> {
    Ok(chain.array_to_array_codecs().is_empty()
        && chain.bytes_to_bytes_codecs().is_empty()
        && chain
            .array_to_bytes_codec()
            .is_decode_passthrough(shape)
            .map_codec_err()?)
}

impl CodecPipelineImpl {
    /// Read and decode `items`: one read per shard (or a few MiB of it when there are fewer
    /// shards than readers: read threads, or request permits for an async store), one decode
    /// per inner chunk.
    pub(crate) fn retrieve_chunk_units(
        &self,
        shard: &ShardInfo,
        items: &[ReadItem],
        output: UnsafeCellSlice<'_, u8>,
        (read_pool, decode_pool): &(Arc<QueuePool>, Arc<QueuePool>),
        config: ReadConfig,
    ) -> PyResult<()> {
        let element_size = self.element_size()?;
        let Some(first) = items.first() else {
            return prove_boxes(&[], &[], output.len(), element_size);
        };
        // Unsharded: chunk shapes are uniform, so any item's will do.
        let decode_shape = shard
            .subchunk_shape()
            .map_or(first.layout.shard_shape.as_slice(), Vec::as_slice);
        let ctx = JobContext {
            raw: is_raw(&shard.inner_chain, decode_shape)?,
            pipeline: self,
            shard,
            resources: Resources::default().with_compute_target(1),
            element_size,
            decode_shape,
            whole_chunk: ArraySubset::new_with_shape(
                bytemuck::must_cast_slice(decode_shape).to_vec(),
            ),
            output,
            read_ahead: ReadAhead::new(config.read_ahead_bytes),
        };

        prove_boxes(items, decode_shape, output.len(), element_size)?;
        // An async store's readers are requests in flight, not read threads.
        let futures = self
            .async_store
            .as_ref()
            .map(|store| (store, in_flight(config.read_in_flight)));
        let index_reads = futures
            .as_ref()
            .map(|(store, (_, permits))| (*store, &**permits));
        let located = self.locate_chunks(items, &ctx, read_pool, index_reads)?;
        let readers = futures
            .as_ref()
            .map_or(read_pool.width(), |(_, (width, _))| *width);
        // Small pieces keep every reader busy. Skip them only when every decoder is busy (calls
        // running at once) and decodes, not reads, are the slower side.
        let split_small = decode_pool.free() > 0
            || reads_are_slower(readers, decode_pool.width(), futures.is_some());
        // Jobs come in output order; interleave them so the decoders running at once write
        // far-apart parts of the output.
        let jobs = spread(
            jobs(&located, &ctx, readers, split_small)?,
            decode_pool.width(),
        );

        // One-unit jobs read and decode on a free decoder, saving the handoff. All or none: an
        // inline job waiting on read-ahead held by a queued decode could hold that decode's worker.
        let inline = futures.is_none()
            && jobs.iter().all(|job| job.units.len() == 1)
            && jobs.len() <= decode_pool.free();

        let failure: Mutex<Option<String>> = Mutex::new(None);
        // Every job is queued at once, bounded by the pool widths (or, for an async store, by the
        // request permits) and the read-ahead budget. A reader hands each chunk it read to the
        // decode pool, and `batch` returns once both have run.
        batch(|b| {
            if let Some((store, (_, permits))) = &futures {
                read_async(jobs, store, permits, decode_pool, &b, &failure, &ctx);
                return;
            }
            for job in jobs {
                let (failure, ctx, task_b) = (&failure, &ctx, b.clone());
                let pool = if inline { &**decode_pool } else { &**read_pool };
                // SAFETY: `jobs`, `failure`, `ctx` and the pools all outlive this `batch` call.
                unsafe {
                    b.spawn(pool, move || {
                        read_one(job, decode_pool, &task_b, failure, ctx, inline);
                    });
                };
            }
        });

        if let Some(e) = failure.lock().expect("failure slot poisoned").take() {
            return Err(PyRuntimeError::new_err(e));
        }
        Ok(())
    }

    /// Only for a read-only store: a write moves the bytes an index addresses.
    fn cache_shard_indexes(&self) -> bool {
        self.writable_store.is_none()
    }

    /// The decoder of one level of one shard: from `call_cache`, then the array's cache, or
    /// built and put in both.
    fn index_decoder(
        &self,
        call_cache: &mut IndexCache,
        key: &StoreKey,
        path: &[u64],
        build: impl FnOnce() -> PyResult<ShardDecoder>,
    ) -> PyResult<Arc<ShardDecoder>> {
        if let Some(found) = call_cache.get(key).and_then(|levels| levels.get(path)) {
            count!(INDEX_CALL_HITS, 1);
            return Ok(found.clone());
        }
        let cached = if self.cache_shard_indexes() {
            self.shard_indexes
                .lock()
                .expect("shard index cache poisoned")
                .get(key)
                .and_then(|levels| levels.get(path))
                .cloned()
        } else {
            None
        };
        let decoder = if let Some(found) = cached {
            count!(INDEX_ARRAY_HITS, 1);
            found
        } else {
            count!(INDEX_BUILDS, 1);
            let built = Arc::new(build()?);
            if self.cache_shard_indexes() {
                self.shard_indexes
                    .lock()
                    .expect("shard index cache poisoned")
                    .entry(key.clone())
                    .or_default()
                    .insert(path.to_vec(), built.clone());
            }
            built
        };
        call_cache
            .entry(key.clone())
            .or_default()
            .insert(path.to_vec(), decoder.clone());
        Ok(decoder)
    }

    /// Where `item`'s innermost chunk is in its store value, or `None` if any level says it
    /// was never written.
    fn locate(
        &self,
        item: &ReadItem,
        ctx: &JobContext<'_>,
        decoders: &mut IndexCache,
    ) -> PyResult<Option<Extent>> {
        let shard = ctx.shard;
        // Not sharded: the store value is the chunk.
        if shard.depth() == 0 {
            return Ok(Some((0, None)));
        }
        let mut shard_shape = item.layout.shard_shape.clone();
        let mut offset: Vec<u64> = item.origin.clone();
        // (offset, length) of the level being descended into, absolute in the store value.
        let mut extent: Option<(u64, u64)> = None;
        let mut path: Vec<u64> = Vec::new();

        for depth in 0..shard.depth() {
            let level_shape = shard.subchunk_shape_at(depth);
            if level_shape.len() != shard_shape.len() || level_shape.len() != offset.len() {
                return Err(PyRuntimeError::new_err(format!(
                    "{}: level {depth} has {} axes against a chunk of {} and a position of {}",
                    item.layout.key,
                    level_shape.len(),
                    shard_shape.len(),
                    offset.len()
                )));
            }
            let mut grid_index = vec![0u64; level_shape.len()];
            for axis in 0..level_shape.len() {
                let subchunk = level_shape[axis].get();
                grid_index[axis] = offset[axis] / subchunk;
                offset[axis] %= subchunk;
            }

            let decoder = self.index_decoder(decoders, &item.layout.key, &path, || {
                let file = key_partial_decoder(&self.readable_store, &item.layout.key);
                let input: Arc<dyn SyncBytesPartialDecoderTraits> = match extent {
                    None => file,
                    Some((base, len)) => Arc::new(ByteIntervalPartialDecoder::new(file, base, len)),
                };
                shard.level_decoder(
                    depth,
                    input,
                    shard_shape.clone(),
                    &self.codec_options,
                    &ctx.resources,
                )
            })?;

            let Some(range) = decoder.subchunk_byte_range(&grid_index).map_codec_err()? else {
                return Ok(None);
            };
            // Always `FromStart` with an explicit length, so the `size` argument is unused.
            let base = extent.map_or(0, |(base, _)| base);
            extent = Some((base + range.start(0), range.length(0)));

            shard_shape.clone_from(shard.subchunk_shape_at(depth));
            if depth + 1 < shard.depth() {
                path.extend_from_slice(&grid_index);
            }
        }
        Ok(extent.map(|(base, len)| (base, Some(len))))
    }

    /// Where each item's innermost chunk lives, from its shard's own offset/size table. The
    /// outermost indexes missing from the cache are read in parallel first, on the read pool.
    fn locate_chunks<'a>(
        &self,
        items: &'a [ReadItem],
        ctx: &JobContext<'_>,
        read_pool: &QueuePool,
        index_reads: Option<(&AsyncReadableStorage, &Semaphore)>,
    ) -> PyResult<Vec<(&'a ReadItem, Option<Extent>)>> {
        let mut decoders = IndexCache::new();
        if ctx.shard.depth() > 0 {
            self.prefetch_indexes(items, ctx, read_pool, index_reads, &mut decoders)?;
        }
        items
            .iter()
            .map(|item| Ok((item, self.locate(item, ctx, &mut decoders)?)))
            .collect()
    }

    /// Build every outermost shard index the call needs and the array has not cached, in
    /// parallel, into `decoders`: on the read pool, or for an async store as requests under
    /// its permits.
    fn prefetch_indexes(
        &self,
        items: &[ReadItem],
        ctx: &JobContext<'_>,
        read_pool: &QueuePool,
        index_reads: Option<(&AsyncReadableStorage, &Semaphore)>,
        decoders: &mut IndexCache,
    ) -> PyResult<()> {
        let mut missing: Vec<&ReadItem> = Vec::new();
        {
            let cached = self.cache_shard_indexes().then(|| {
                self.shard_indexes
                    .lock()
                    .expect("shard index cache poisoned")
            });
            let mut seen = std::collections::HashSet::new();
            for item in items {
                let have = cached.as_ref().is_some_and(|c| {
                    c.get(&item.layout.key)
                        .is_some_and(|l| l.contains_key(&[][..]))
                });
                if !have && seen.insert(&item.layout.key) {
                    missing.push(item);
                }
            }
        }
        if let Some((store, permits)) = index_reads
            && !missing.is_empty()
        {
            return self.read_indexes_async(&missing, ctx, store, permits, decoders);
        }
        if missing.len() < 2 {
            return Ok(());
        }
        let built: Mutex<Vec<(&StoreKey, PyResult<ShardDecoder>)>> =
            Mutex::new(Vec::with_capacity(missing.len()));
        batch(|b| {
            for item in &missing {
                let built = &built;
                // SAFETY: `missing`, `built`, `ctx` and `self` outlive this `batch` call.
                unsafe {
                    b.spawn(read_pool, move || {
                        let decoder = ctx.shard.level_decoder(
                            0,
                            key_partial_decoder(&self.readable_store, &item.layout.key),
                            item.layout.shard_shape.clone(),
                            &self.codec_options,
                            &ctx.resources,
                        );
                        built
                            .lock()
                            .expect("index slot poisoned")
                            .push((&item.layout.key, decoder));
                    });
                }
            }
        });
        for (key, decoder) in built.into_inner().expect("index slot poisoned") {
            let decoder = decoder?;
            self.index_decoder(decoders, key, &[], || Ok(decoder))?;
        }
        Ok(())
    }

    /// `prefetch_indexes` for an async store: every shard's index read as a request under the
    /// permits, on this thread, then each decoder built over its bytes in memory.
    fn read_indexes_async(
        &self,
        missing: &[&ReadItem],
        ctx: &JobContext<'_>,
        store: &AsyncReadableStorage,
        permits: &Semaphore,
        decoders: &mut IndexCache,
    ) -> PyResult<()> {
        let level_decoder = |item: &ReadItem, input: Arc<dyn SyncBytesPartialDecoderTraits>| {
            ctx.shard.level_decoder(
                0,
                input,
                item.layout.shard_shape.clone(),
                &self.codec_options,
                &ctx.resources,
            )
        };
        // Where the index sits depends only on the shard shape; asking costs no read.
        let mut ranges: Vec<(zarrs::array::ChunkShape, ByteRange)> = Vec::new();
        let mut range_of = |item: &ReadItem| -> PyResult<ByteRange> {
            let shape = &item.layout.shard_shape;
            if let Some((_, range)) = ranges.iter().find(|(s, _)| s == shape) {
                return Ok(*range);
            }
            let asked = Arc::new(crate::read_index::IndexRange::default());
            level_decoder(item, asked.clone())?;
            let range = asked.take().ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "{}: the shard index decoder read no index",
                    item.layout.key
                ))
            })?;
            ranges.push((shape.clone(), range));
            Ok(range)
        };
        let wanted: Vec<ByteRange> = missing
            .iter()
            .map(|item| range_of(item))
            .collect::<PyResult<_>>()?;

        let read = missing
            .iter()
            .zip(&wanted)
            .map(|(item, &range)| async move {
                let _permit = permits.acquire().await.map_err(|e| e.to_string())?;
                let start = std::time::Instant::now();
                let got = store
                    .get_partial(&item.layout.key, range)
                    .await
                    .map_err(|e| e.to_string());
                add_since(&READ_ASYNC_NS, start);
                got
            });
        let read = crate::runtime::handle().block_on(futures::future::join_all(read));

        for ((item, range), got) in missing.iter().zip(wanted).zip(read) {
            let key = &item.layout.key;
            let bytes =
                got.map_err(|e| PyRuntimeError::new_err(format!("read {key} index failed: {e}")))?;
            let input = Arc::new(crate::read_index::ReadIndex::new(
                range,
                bytes,
                key_partial_decoder(&self.readable_store, key),
            ));
            let decoder = level_decoder(item, input)?;
            self.index_decoder(decoders, key, &[], || Ok(decoder))?;
        }
        Ok(())
    }
}

#[cfg(feature = "stats")]
pub(crate) static RAW_RUNS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stats")]
pub(crate) static CHUNK_UNITS: AtomicU64 = AtomicU64::new(0);

/// A read split from a shard never takes more of it than this.
// Fixed at 4 MiB, a Lustre RPC's size; measured off Lustre only.
const JOB_BYTES: u64 = 4 << 20;
/// Reads per reader a call aims for, so a small call still keeps every reader busy and its
/// first decodes start early. Calls running at once are seen only through idle decoders, and
/// only matter while decodes, not reads, are the slower side.
const READS_PER_READER: u64 = 4;

/// Read calls, the bytes they asked for, and the store reads they made.
#[cfg(feature = "stats")]
pub(crate) static READ_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stats")]
pub(crate) static READ_BYTES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stats")]
pub(crate) static READS: AtomicU64 = AtomicU64::new(0);
/// Time spent in `fetch` and in `decode_one`, summed over threads.
static READ_NS: AtomicU64 = AtomicU64::new(0);
static DECODE_NS: AtomicU64 = AtomicU64::new(0);
/// Time async-store requests held their permits, summed over permits. Kept apart from
/// `READ_NS`: a permit's time overlaps others on one thread, and its readers are permits.
static READ_ASYNC_NS: AtomicU64 = AtomicU64::new(0);

/// Whether the readers, per reader, have spent longer than the decoders: reads, not decodes,
/// hold the call up, so a call keeps its small pieces even while every decoder is busy.
/// `readers` are read threads, or permits for an async store, whose time is summed apart.
// The times are summed since the first read: a process that moves to a different store of the
// same kind keeps the old verdict until the new times outweigh it. Decay the sums if that matters.
fn reads_are_slower(readers: usize, decoders: usize, async_store: bool) -> bool {
    let read_ns = if async_store {
        &READ_ASYNC_NS
    } else {
        &READ_NS
    };
    u128::from(read_ns.load(Ordering::Relaxed)) * decoders as u128
        > u128::from(DECODE_NS.load(Ordering::Relaxed)) * readers as u128
}

/// `f`, with its time added to `total`.
fn timed<T>(total: &AtomicU64, f: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = f();
    add_since(total, start);
    out
}

/// Add the time since `start` to `total`, in nanoseconds.
fn add_since(total: &AtomicU64, start: std::time::Instant) {
    let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    total.fetch_add(ns, Ordering::Relaxed);
}

/// Every output box of the call is inside one output, no two overlap, and together they hold
/// exactly the output's elements: every byte is written exactly once. The views the jobs build
/// over the output take disjointness on trust, so this is what makes them sound. Bounds are
/// checked by the views themselves.
fn prove_boxes(
    items: &[ReadItem],
    decode_shape: &[NonZeroU64],
    output_len: usize,
    element_size: usize,
) -> PyResult<()> {
    let bad = |message: String| PyRuntimeError::new_err(message);
    let mut boxes: Vec<(&StoreKey, &[u64], &[u64])> = Vec::new();
    let mut total = 0u64;
    for item in items {
        if item.layout.output_shape != items[0].layout.output_shape {
            return Err(bad(format!(
                "{}: a different output shape",
                item.layout.key
            )));
        }
        if item.layout.inner_shape != bytemuck::must_cast_slice::<_, u64>(decode_shape) {
            return Err(bad(format!(
                "{}: a different inner chunk shape",
                item.layout.key
            )));
        }
        for (_, out_box) in item.boxes.iter() {
            total += out_box.num_elements();
            boxes.push((&item.layout.key, out_box.start(), out_box.shape()));
        }
    }
    if usize::try_from(total)
        .ok()
        .and_then(|t| t.checked_mul(element_size))
        != Some(output_len)
    {
        return Err(bad(format!(
            "the boxes hold {total} elements, the output {output_len} bytes; the rest would be \
             returned uninitialised"
        )));
    }
    // Disjoint, by a sweep along axis 0: only boxes still open there can overlap the next.
    let end = |(_, start, shape): &(&StoreKey, &[u64], &[u64]), k: usize| start[k] + shape[k];
    boxes.sort_unstable_by_key(|b| b.1.first().copied());
    let mut open: Vec<usize> = Vec::new();
    for i in 0..boxes.len() {
        let (key, start, _) = boxes[i];
        if start.is_empty() {
            continue;
        }
        open.retain(|&j| end(&boxes[j], 0) > start[0]);
        if let Some(&j) = open.iter().find(|&&j| {
            (0..start.len())
                .all(|k| start[k] < end(&boxes[j], k) && boxes[j].1[k] < end(&boxes[i], k))
        }) {
            return Err(bad(format!(
                "{key} and {} write overlapping output boxes",
                boxes[j].0
            )));
        }
        open.push(i);
    }
    Ok(())
}

/// One decode: an inner chunk and the items it serves, or on the raw path one item's runs.
struct Unit<'a> {
    /// One range for a chunk; on the raw path every run of the item's boxes, in box order.
    ranges: Vec<Extent>,
    items: Vec<&'a ReadItem>,
}

/// One read: units of one store key, fetched in one call so the value is opened once.
struct Job<'a> {
    key: &'a StoreKey,
    units: Vec<Unit<'a>>,
}

/// `items` in the order `ways` workers would start them if each took one contiguous run, as
/// rayon splits a range: the first of each run, then the second of each, and so on. Workers
/// running at once then touch far-apart items, here far-apart parts of the output, rather
/// than neighbours that share pages.
fn spread<T>(items: Vec<T>, ways: usize) -> Vec<T> {
    let n = items.len();
    let ways = ways.clamp(1, n.max(1));
    if ways == 1 {
        return items;
    }
    let mut slots: Vec<Option<T>> = items.into_iter().map(Some).collect();
    let run = n.div_ceil(ways);
    let mut out = Vec::with_capacity(n);
    for i in 0..run {
        for w in 0..ways {
            if let Some(slot) = slots.get_mut(w * run + i) {
                out.extend(slot.take());
            }
        }
    }
    out
}

/// The decode units, then grouped into reads by store key: one read per shard when the call
/// has at least as many shards as readers, else about `READS_PER_READER` reads per reader for
/// the whole call, each at most `JOB_BYTES` and at least one unit. An absent chunk is filled
/// here and needs no read.
fn jobs<'a>(
    located: &[(&'a ReadItem, Option<Extent>)],
    ctx: &JobContext<'_>,
    readers: usize,
    split_small: bool,
) -> PyResult<Vec<Job<'a>>> {
    let shape = ctx.whole_chunk.shape();
    let size = ctx.element_size as u64;
    let mut units: Vec<(&'a StoreKey, Unit<'a>)> = Vec::with_capacity(located.len());
    let mut by_chunk: HashMap<(&StoreKey, u64), usize> = HashMap::new();
    for &(item, extent) in located {
        let Some((base, len)) = extent else {
            fill_boxes(item, ctx).map_py_err::<PyRuntimeError>()?;
            continue;
        };
        if ctx.raw {
            let mut ranges = Vec::new();
            for (chunk_box, _) in &item.boxes {
                let runs = ContiguousLinearisedIndices::new(chunk_box, shape)
                    .map_py_err::<PyRuntimeError>()?;
                ranges.extend(
                    runs.iter()
                        .map(|(at, n)| (base + at * size, Some(n * size))),
                );
            }
            count!(RAW_RUNS, ranges.len() as u64);
            units.push((
                &item.layout.key,
                Unit {
                    ranges,
                    items: vec![item],
                },
            ));
            continue;
        }
        // Items on the same chunk share one read and decode.
        if let Some(&u) = by_chunk.get(&(&item.layout.key, base)) {
            units[u].1.items.push(item);
            continue;
        }
        by_chunk.insert((&item.layout.key, base), units.len());
        count!(CHUNK_UNITS, 1);
        units.push((
            &item.layout.key,
            Unit {
                ranges: vec![(base, len)],
                items: vec![item],
            },
        ));
    }

    // A shard's units in file order, so adjacent chunks merge into one range.
    units.sort_by_key(|(key, unit)| (*key, unit.ranges.first().map(|r| r.0)));
    let unit_bytes = |unit: &Unit<'_>| -> u64 {
        unit.ranges
            .iter()
            .map(|(_, len)| len.unwrap_or(JOB_BYTES))
            .sum()
    };
    let total: u64 = units.iter().map(|(_, unit)| unit_bytes(unit)).sum();
    // Split a shard only so that no reader idles. With a shard per reader every reader already
    // has a read, and each piece costs a read and a buffer that the decoders free on another
    // thread: measured 7% of a whole-array read of 64 shards on 4 cores.
    let shards = units.chunk_by(|a, b| a.0 == b.0).count();
    // Without `split_small`, small pieces only add reads and handoffs; pieces of `JOB_BYTES`
    // still bound a read of a big shard.
    let cut = if shards >= readers.max(1) {
        u64::MAX
    } else if !split_small {
        JOB_BYTES
    } else {
        (total / (READS_PER_READER * readers.max(1) as u64)).clamp(1, JOB_BYTES)
    };
    let mut jobs: Vec<Job<'a>> = Vec::new();
    let mut bytes = 0u64;
    for (key, unit) in units {
        let unit_bytes = unit_bytes(&unit);
        match jobs.last_mut() {
            Some(job) if job.key == key && bytes + unit_bytes <= cut => {
                bytes += unit_bytes;
                job.units.push(unit);
            }
            _ => {
                bytes = unit_bytes;
                jobs.push(Job {
                    key,
                    units: vec![unit],
                });
            }
        }
    }
    count!(READ_CALLS, 1);
    count!(READ_BYTES, total);
    count!(READS, jobs.len() as u64);
    // In output order, so that `spread` can then hand the workers far-apart parts of it.
    jobs.sort_by_key(|job| {
        job.units
            .iter()
            .flat_map(|u| &u.items)
            .map(|i| output_offset(i))
            .min()
    });
    Ok(jobs)
}

/// A view of `out_box` in the output.
///
/// # Safety
/// `prove_boxes` must have accepted the call's boxes, and each box viewed by one job only.
unsafe fn out_view<'a>(
    item: &ReadItem,
    out_box: &ArraySubset,
    ctx: &JobContext<'a>,
) -> Result<ArrayBytesFixedDisjointView<'a>, String> {
    let shape: &[u64] = bytemuck::must_cast_slice(&item.layout.output_shape);
    // SAFETY: passed on from the caller.
    unsafe {
        ArrayBytesFixedDisjointView::new(ctx.output, ctx.element_size, shape, out_box.clone())
    }
    .map_err(|e| e.to_string())
}

/// An absent chunk contributes only fill value.
fn fill_boxes(item: &ReadItem, ctx: &JobContext<'_>) -> Result<(), String> {
    for (_, out_box) in item.boxes.iter() {
        // SAFETY: `prove_boxes` holds, and an absent item has no job.
        let mut view = unsafe { out_view(item, out_box, ctx)? };
        view.fill(ctx.pipeline.fill_value.as_ne_bytes())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Where an item's output starts, as a flat element offset. Orders jobs only.
fn output_offset(item: &ReadItem) -> u64 {
    let shape = bytemuck::must_cast_slice::<_, u64>(&item.layout.output_shape);
    item.boxes
        .first()
        .and_then(|(_, out_box)| ravel_indices(out_box.start(), shape))
        .unwrap_or(u64::MAX)
}

/// Shard indexes the call had already, the array had cached, and that were built.
#[cfg(feature = "stats")]
pub(crate) static INDEX_CALL_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stats")]
pub(crate) static INDEX_ARRAY_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stats")]
pub(crate) static INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);

static READ_POOL: OnceLock<Arc<QueuePool>> = OnceLock::new();

static DECODE_POOL: OnceLock<Arc<QueuePool>> = OnceLock::new();

/// `(read, decode)` pools, sized by the first call of the process and never resized.
///
/// Takes the `Python` token so it is called with the GIL held.
pub(crate) fn pools(
    _py: Python<'_>,
    config: ReadConfig,
) -> PyResult<(Arc<QueuePool>, Arc<QueuePool>)> {
    // Inherited pools have queues but no threads, so a forked child would wait forever.
    crate::fork::check()?;
    let io = pool(&READ_POOL, config.read_workers, "read")?;
    let cpu = pool(&DECODE_POOL, config.decode_workers, "decode")?;
    Ok((io, cpu))
}

/// The pool in `cell`, built at `width` by the first caller.
fn pool(
    cell: &OnceLock<Arc<QueuePool>>,
    width: usize,
    name: &'static str,
) -> PyResult<Arc<QueuePool>> {
    if let Some(p) = cell.get() {
        return Ok(p.clone());
    }
    let built = Arc::new(QueuePool::new(width, name)?);
    Ok(cell.get_or_init(|| built).clone())
}

static IN_FLIGHT: OnceLock<(usize, Arc<Semaphore>)> = OnceLock::new();

/// `(width, permits)` for async-store reads, sized by the first such call and never resized,
/// as the pools are.
fn in_flight(width: usize) -> (usize, Arc<Semaphore>) {
    IN_FLIGHT
        .get_or_init(|| (width, Arc::new(Semaphore::new(width))))
        .clone()
}

/// `(width, free permits)` of async-store reads, `None` before the first one.
#[cfg(feature = "stats")]
pub(crate) fn in_flight_now() -> Option<(usize, usize)> {
    IN_FLIGHT
        .get()
        .map(|(width, permits)| (*width, permits.available_permits()))
}

#[cfg(any(test, feature = "stats"))]
pub(crate) fn pool_sizes() -> (Option<usize>, Option<usize>) {
    (
        READ_POOL.get().map(|p| p.width()),
        DECODE_POOL.get().map(|p| p.width()),
    )
}

/// Warn, or raise under `strict`, when a call asks for other widths than the pools have.
pub(crate) fn check_workers_arrived(
    py: Python<'_>,
    config: ReadConfig,
    (io, dec): &(Arc<QueuePool>, Arc<QueuePool>),
    async_store: bool,
) -> PyResult<()> {
    // Sizes the request permits on the first async-store call, as `pools` sized the pools.
    let in_flight = async_store.then(|| {
        (
            in_flight(config.read_in_flight).0,
            config.read_in_flight,
            "read_in_flight",
            "request permits",
        )
    });
    for (limit, asked, knob, unit) in [
        (io.width(), config.read_workers, "read_workers", "workers"),
        (
            dec.width(),
            config.decode_workers,
            "decode_workers",
            "workers",
        ),
    ]
    .into_iter()
    .chain(in_flight)
    {
        if asked == limit {
            continue;
        }
        let message = format!(
            "codec_pipeline.{knob} = {asked} but this process built {limit} {unit}, \
             so {limit} will be used. They are sized by the first call and cannot change."
        );
        if config.strict {
            return Err(PyValueError::new_err(message));
        }
        crate::utils::warn(py, &message)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct ReadConfig {
    pub(crate) read_workers: usize,
    pub(crate) decode_workers: usize,
    pub(crate) read_ahead_bytes: usize,
    /// Requests in flight at once to an async store (HTTP, obstore), over the process.
    pub(crate) read_in_flight: usize,
    pub(crate) strict: bool,
}

/// The default requests in flight to an async store, over the process.
// Measured on MinIO behind toxiproxy, 1024 sparse rows a read, 4 cores: at 50 ms 256
// was as fast as 1024 and 4x faster than 64; at 5 ms 64 was best and 256 within 20%. Set
// `codec_pipeline.read_in_flight` for a store far from that; it is sized once per process.
pub(crate) const READ_IN_FLIGHT: usize = 256;

impl ReadConfig {
    /// Zero or absent means the default for this machine.
    pub(crate) fn from_call(
        read_workers: Option<usize>,
        decode_workers: Option<usize>,
        read_ahead_bytes: Option<usize>,
        read_in_flight: Option<usize>,
        strict: bool,
    ) -> Self {
        let (read, decode) = default_widths(cores());
        Self {
            read_workers: read_workers.filter(|n| *n > 0).unwrap_or(read),
            decode_workers: decode_workers.filter(|n| *n > 0).unwrap_or(decode),
            read_ahead_bytes: read_ahead_bytes
                .filter(|n| *n > 0)
                .unwrap_or(READ_AHEAD_BYTES),
            // The semaphore's own ceiling: larger panics, and leaves the width unset for good.
            read_in_flight: read_in_flight
                .filter(|n| *n > 0)
                .unwrap_or(READ_IN_FLIGHT)
                .min(Semaphore::MAX_PERMITS),
            strict,
        }
    }
}

// Per-worker decode scratch, reused so a decode does not pay an mmap and page faults.
thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One read of a shard's units, then one decode per unit handed to the decode pool.
fn read_one<'env>(
    job: Job<'env>,
    dec: &'env QueuePool,
    b: &Batch,
    failure: &'env Mutex<Option<String>>,
    ctx: &'env JobContext<'_>,
    inline: bool,
) {
    let held = ctx.read_ahead.acquire(expected_bytes(&job, ctx));
    let fetched = timed(&READ_NS, || fetch(&job, ctx));
    let Some(parts) = landed(&job, fetched, failure, ctx) else {
        return;
    };
    if inline {
        // Already on a decode worker, and `inline` means one unit: decode it here.
        let result = timed(&DECODE_NS, || {
            SCRATCH.with(|cell| decode_one(&job.units[0], &parts[0], ctx, &mut cell.borrow_mut()))
        });
        drop(held);
        if let Err(e) = result {
            keep_first(failure, format!("{}: {e}", job.key));
        }
        return;
    }
    decode_all(job, parts, held, dec, b, failure, ctx);
}

/// Every job's reads as futures polled on this thread, at most the semaphore's permits in
/// flight over the process. Each job that lands goes to the decode pool as on the thread path,
/// and decodes straight into the output: the output outlives this call, so no read or decode
/// needs a `'static` copy.
fn read_async<'env>(
    jobs: Vec<Job<'env>>,
    store: &'env AsyncReadableStorage,
    permits: &'env Semaphore,
    dec: &'env QueuePool,
    b: &Batch,
    failure: &'env Mutex<Option<String>>,
    ctx: &'env JobContext<'_>,
) {
    let runtime = crate::runtime::handle();
    let mut jobs = jobs.into_iter().peekable();
    let mut in_flight = FuturesUnordered::new();
    loop {
        // Start jobs while read-ahead has room; with none in flight, wait for decodes to free
        // some. The permits, not this loop, bound the requests.
        let mut waiting_for_room = false;
        while let Some(job) = jobs.peek() {
            let want = expected_bytes(job, ctx);
            let held = if in_flight.is_empty() {
                ctx.read_ahead.acquire(want)
            } else if let Some(held) = ctx.read_ahead.try_acquire(want) {
                held
            } else {
                waiting_for_room = true;
                break;
            };
            let job = jobs.next().expect("peeked");
            in_flight.push(async move {
                let fetched = fetch_async(&job, store, permits).await;
                (job, held, fetched)
            });
        }
        // Wait for a read to land or, while a job waits for room, for decodes to free some:
        // one slow request must not hold back every start behind it.
        let next = runtime.block_on(async {
            if !waiting_for_room {
                return Some(in_flight.next().await);
            }
            let freed = std::pin::pin!(ctx.read_ahead.freed_async.notified());
            match futures::future::select(in_flight.next(), freed).await {
                futures::future::Either::Left((landed, _)) => Some(landed),
                futures::future::Either::Right(((), _)) => None,
            }
        });
        let Some((job, held, fetched)) = (match next {
            None => continue,
            Some(landed) => landed,
        }) else {
            break;
        };
        if let Some(parts) = landed(&job, fetched, failure, ctx) {
            decode_all(job, parts, held, dec, b, failure, ctx);
        }
    }
}

/// A job's parts once read, or `None` after filling an absent unsharded chunk or keeping the
/// error.
fn landed(
    job: &Job<'_>,
    fetched: Result<Option<Vec<Vec<Bytes>>>, String>,
    failure: &Mutex<Option<String>>,
    ctx: &JobContext<'_>,
) -> Option<Vec<Vec<Bytes>>> {
    match fetched {
        Ok(Some(parts)) => Some(parts),
        Ok(None) => {
            // An unsharded chunk may be missing; a chunk its shard index names may not.
            let filled = if ctx.shard.depth() == 0 {
                job.units
                    .iter()
                    .flat_map(|u| &u.items)
                    .try_for_each(|item| fill_boxes(item, ctx))
            } else {
                Err("vanished between index and read".to_string())
            };
            if let Err(e) = filled {
                keep_first(failure, format!("{}: {e}", job.key));
            }
            None
        }
        Err(e) => {
            keep_first(failure, format!("read {} failed: {e}", job.key));
            None
        }
    }
}

/// One decode per unit of a job that was read, on the decode pool.
fn decode_all<'env>(
    job: Job<'env>,
    parts: Vec<Vec<Bytes>>,
    held: Held<'env>,
    dec: &'env QueuePool,
    b: &Batch,
    failure: &'env Mutex<Option<String>>,
    ctx: &'env JobContext<'_>,
) {
    let key = job.key;
    // The last decode of the job to finish, or to panic, gives its read-ahead back.
    let held = Arc::new(held);
    for (unit, parts) in job.units.into_iter().zip(parts) {
        let held = held.clone();
        // Raw units too: a reader that copies inline stops issuing reads.
        // SAFETY: the unit and `failure` borrow from the caller of `batch`, which outlives it.
        unsafe {
            b.spawn(dec, move || {
                let result = timed(&DECODE_NS, || {
                    SCRATCH.with(|cell| decode_one(&unit, &parts, ctx, &mut cell.borrow_mut()))
                });
                drop(held);
                if let Err(e) = result {
                    keep_first(failure, format!("{key}: {e}"));
                }
            });
        }
    }
}

/// Every unit's ranges, adjacent ones merged, each merged range read into a pooled buffer; per
/// unit, its ranges' bytes, sliced without a copy. `None` if the value is absent.
fn fetch(job: &Job<'_>, ctx: &JobContext<'_>) -> Result<Option<Vec<Vec<Bytes>>>, String> {
    let merged = merged_ranges(job);
    let mut blocks = Vec::with_capacity(merged.len());
    for &(at, len) in &merged {
        // Wrapped first, so an early return gives it back to the pool too.
        let mut buf = new_buffer(len)?;
        if !ctx
            .pipeline
            .readable_store
            .get_partial_into(job.key, ByteRange::FromStart(at, len), &mut buf.0)
            .map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        blocks.push(Bytes::from_owner(buf));
    }
    slice_parts(job, &merged, &blocks).map(Some)
}

/// `fetch` on an async store: the merged ranges are read concurrently, each holding a permit
/// while its request is out. A failed range drops the others, whose buffers go back.
async fn fetch_async(
    job: &Job<'_>,
    store: &AsyncReadableStorage,
    permits: &Semaphore,
) -> Result<Option<Vec<Vec<Bytes>>>, String> {
    let merged = merged_ranges(job);
    let blocks = futures::future::try_join_all(merged.iter().map(|&(at, len)| async move {
        let _permit = permits.acquire().await.map_err(|e| e.to_string())?;
        let start = std::time::Instant::now();
        let mut buf = new_buffer(len)?;
        let found = store
            .get_partial_into(job.key, ByteRange::FromStart(at, len), &mut buf.0)
            .await
            .map_err(|e| e.to_string());
        // A permit's time counts as a reader's: readers here are permits.
        add_since(&READ_ASYNC_NS, start);
        Ok::<_, String>(found?.then(|| Bytes::from_owner(buf)))
    }))
    .await?;
    let Some(blocks) = blocks.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    slice_parts(job, &merged, &blocks).map(Some)
}

/// A job's ranges in file order, touching ones folded together. A whole-value range is alone
/// in its job.
fn merged_ranges(job: &Job<'_>) -> Vec<Extent> {
    let mut merged: Vec<Extent> = job
        .units
        .iter()
        .flat_map(|unit| unit.ranges.iter().copied())
        .collect();
    merged.sort_unstable_by_key(|range| range.0);
    // Fold touching ranges into the previous retained range.
    merged.dedup_by(|next, (start, previous_len)| {
        let (at, len) = *next;
        match (previous_len, len) {
            (Some(n), Some(len)) if *start + *n >= at => {
                *n = (*n).max(at + len - *start);
                true
            }
            _ => false,
        }
    });
    merged
}

/// A pooled buffer for one range. A whole unsharded chunk has no known encoded length: its
/// range is open, and the store reads to the end of the value with no separate size request.
fn new_buffer(len: Option<u64>) -> Result<Pooled, String> {
    let buf = match len {
        Some(len) => take_buffer(usize::try_from(len).map_err(|e| e.to_string())?),
        None => take_any_buffer(),
    };
    count!(READ_BUFFERS_OUT, 1);
    Ok(Pooled(buf))
}

/// Per unit, its ranges' bytes, sliced out of the merged blocks without a copy.
fn slice_parts(
    job: &Job<'_>,
    merged: &[Extent],
    blocks: &[Bytes],
) -> Result<Vec<Vec<Bytes>>, String> {
    // Each unit's ranges come back in its own order, which is not file order.
    let mut parts: Vec<Vec<Bytes>> = job
        .units
        .iter()
        .map(|u| Vec::with_capacity(u.ranges.len()))
        .collect();
    for (u, unit) in job.units.iter().enumerate() {
        for &(at, len) in &unit.ranges {
            let b = merged.partition_point(|&(start, _)| start <= at) - 1;
            let block = &blocks[b];
            let from = usize::try_from(at - merged[b].0).map_err(|e| e.to_string())?;
            let to = match len {
                Some(len) => from + usize::try_from(len).map_err(|e| e.to_string())?,
                None => block.len(),
            };
            if to > block.len() {
                return Err(format!(
                    "read {} bytes of a range ending at {to}",
                    block.len()
                ));
            }
            parts[u].push(block.slice(from..to));
        }
    }
    Ok(parts)
}

/// Read buffers kept for reuse. The read-ahead budget bounds how many are live at once.
static READ_BUFFERS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
/// Read buffers taken and not yet given back: zero between calls.
#[cfg(feature = "stats")]
pub(crate) static READ_BUFFERS_OUT: AtomicU64 = AtomicU64::new(0);
const READ_BUFFERS_KEPT: usize = 1024;

/// A read buffer that goes back to the pool when the last slice of it is dropped, on whatever
/// thread that is.
struct Pooled(Vec<u8>);

impl AsRef<[u8]> for Pooled {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        #[cfg(feature = "stats")]
        READ_BUFFERS_OUT.fetch_sub(1, Ordering::Relaxed);
        let buf = std::mem::take(&mut self.0);
        let mut pool = READ_BUFFERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.len() < READ_BUFFERS_KEPT {
            pool.push(buf);
        }
    }
}

/// A buffer with room for `n` bytes: one back from an earlier read if one fits, else a new one
/// with room rounded up to a power of two, so that it fits later reads of a similar size. It
/// already fits the read, so the store never grows it: growing would copy it and fault in fresh
/// pages, the costs the pool avoids.
fn take_buffer(n: usize) -> Vec<u8> {
    let mut pool = READ_BUFFERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let found = pool
        .iter()
        .position(|b| b.capacity() >= n)
        .map(|i| pool.swap_remove(i));
    drop(pool);
    found.unwrap_or_else(|| Vec::with_capacity(n.next_power_of_two()))
}

/// Any pooled buffer, for a read whose length is not known until the store reads it; the most
/// recently returned one, whose pages are most likely still resident. The store grows it if
/// the value is larger.
fn take_any_buffer() -> Vec<u8> {
    READ_BUFFERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop()
        .unwrap_or_default()
}

/// What a read will hold until decoded: its byte ranges, or the decoded size when the range is
/// a whole unsharded chunk of unknown encoded length.
fn expected_bytes(job: &Job<'_>, ctx: &JobContext<'_>) -> usize {
    job.units
        .iter()
        .flat_map(|u| &u.ranges)
        .map(|(_, len)| match len {
            Some(len) => usize::try_from(*len).unwrap_or(usize::MAX),
            None => ctx
                .decode_shape
                .iter()
                .map(|d| usize::try_from(d.get()).unwrap_or(usize::MAX))
                .fold(ctx.element_size, usize::saturating_mul),
        })
        .fold(0, usize::saturating_add)
}

/// Decode one inner chunk and copy each item's boxes out of it, or on the raw path copy the
/// item's runs straight into the output.
fn decode_one(
    unit: &Unit<'_>,
    parts: &[Bytes],
    ctx: &JobContext<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), String> {
    let size = ctx.element_size;
    let whole = &ctx.whole_chunk;
    let shape = whole.shape();
    if ctx.raw {
        // The parts are the item's runs in box order, so each box takes the next few.
        let [item] = unit.items[..] else {
            return Err("a raw unit serves one item".to_string());
        };
        let mut parts = parts.iter();
        for (chunk_box, out_box) in item.boxes.iter() {
            let runs = ContiguousLinearisedIndices::new(chunk_box, shape)
                .map_err(|e| e.to_string())?
                .len();
            // SAFETY: `prove_boxes` holds, and this item is this unit's alone.
            let mut view = unsafe { out_view(item, out_box, ctx)? };
            let copied = if runs == 1 {
                view.copy_from_slice(parts.next().ok_or("too few runs read")?)
            } else {
                scratch.clear();
                for part in parts.by_ref().take(runs) {
                    scratch.extend_from_slice(part);
                }
                view.copy_from_slice(scratch)
            };
            copied.map_err(|e| e.to_string())?;
        }
        return Ok(());
    }

    let [bytes] = parts else {
        return Err("a chunk unit reads one range".to_string());
    };
    // One box that is the whole decode unit, and one contiguous run of the output: decode
    // straight into it. Anything else -- a box that is a strided part of the output, a stepped
    // or partial selection, several items -- decodes into this thread's scratch and copies out,
    // so no read allocates a buffer of the chunk's size.
    if let [item] = unit.items[..]
        && let [(chunk_box, out_box)] = &item.boxes[..]
        && chunk_box == whole
    {
        // SAFETY: `prove_boxes` holds, and this box is this unit's alone.
        let view = unsafe { out_view(item, out_box, ctx)? };
        if view.num_contiguous_elements() as u64 == whole.num_elements() {
            return decode_into(bytes, view, ctx);
        }
    }

    let decoded: &[u8] = {
        let needed = usize::try_from(whole.num_elements()).map_err(|e| e.to_string())? * size;
        // Grow only: `decode_into` overwrites it.
        if scratch.len() < needed {
            scratch.resize(needed, 0);
        }
        // SAFETY: `scratch` is this thread's own.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut scratch[..needed]),
                size,
                shape,
                whole.clone(),
            )
        }
        .map_err(|e| e.to_string())?;
        decode_into(bytes, view, ctx)?;
        &scratch[..needed]
    };
    let decoded = ArrayBytes::new_flen(CowBytes::from(decoded));
    for item in &unit.items {
        for (chunk_box, out_box) in item.boxes.iter() {
            let runs =
                ContiguousLinearisedIndices::new(chunk_box, shape).map_err(|e| e.to_string())?;
            // SAFETY: `prove_boxes` holds, and each item is in exactly one unit.
            let view = unsafe { out_view(item, out_box, ctx)? };
            decoded
                .extract_runs_into(&runs, &mut ArrayBytesTarget::Fixed(view))
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Decode one inner chunk into `view`, straight into it when the codecs can (zarrs #517).
fn decode_into(
    bytes: &[u8],
    view: ArrayBytesFixedDisjointView<'_>,
    ctx: &JobContext<'_>,
) -> Result<(), String> {
    ctx.shard
        .inner_chain
        .decode_into(
            CowBytes::from(bytes).into(),
            ctx.decode_shape,
            &mut ArrayBytesTarget::Fixed(view),
            &ctx.pipeline.codec_options,
            ctx.resources.compute(),
        )
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn spread_starts_each_worker_on_its_own_run() {
        let order = super::spread((0..10).collect(), 4);
        assert_eq!(
            order,
            vec![0, 3, 6, 9, 1, 4, 7, 2, 5, 8],
            "runs of 3: 0..3, 3..6, 6..9, 9"
        );
        assert_eq!(
            super::spread((0..3).collect::<Vec<u32>>(), 8),
            vec![0, 1, 2],
            "more ways than items"
        );
        assert_eq!(super::spread(Vec::<u32>::new(), 4), Vec::<u32>::new());
    }

    use super::*;

    /// Boxes that overlap, or leave part of the output unwritten, are refused before any view
    /// is built over the output.
    #[test]
    fn prove_boxes_refuses_overlaps_and_gaps() -> PyResult<()> {
        use numpy::{PyArray1, PyArrayMethods as _};

        Python::initialize();
        Python::attach(|py| {
            let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
            // Rows `rows` of an 8 x 4 chunk, all columns, to output row `out` of 4 x 4.
            let items = |boxes: &[(i64, i64, i64)]| -> PyResult<_> {
                let mut handle = crate::chunk_item::ChunkItems::new();
                for &(start, len, out) in boxes {
                    handle.push_box(
                        "c/0",
                        vec![8, 4],
                        vec![4, 4],
                        vec![4, 4],
                        vec![
                            (a(&[start]), a(&[len]), a(&[out])),
                            (a(&[0]), a(&[4]), a(&[0])),
                        ],
                    )?;
                }
                Ok(handle)
            };
            let check = |handle: &crate::chunk_item::ChunkItems| {
                prove_boxes(
                    handle.as_slice(),
                    &[NonZeroU64::MIN.saturating_add(3); 2],
                    16 * 2,
                    2,
                )
            };
            assert!(
                check(&items(&[(0, 2, 0), (5, 2, 2)])?).is_ok(),
                "disjoint, covering"
            );
            assert!(
                check(&items(&[(0, 3, 0), (5, 1, 2)])?).is_err(),
                "overlap at row 2"
            );
            assert!(
                check(&items(&[(0, 2, 0), (5, 1, 2)])?).is_err(),
                "row 3 never written"
            );
            Ok(())
        })
    }

    /// A reader waits while its chunk does not fit, and one chunk larger than the budget goes
    /// alone rather than never.
    #[test]
    fn read_ahead_holds_readers_back_until_bytes_are_decoded() {
        let ahead = ReadAhead::new(10);
        let first = ahead.acquire(6);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| tx.send(ahead.acquire(6).bytes).unwrap());
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(100))
                    .is_err(),
                "6 more bytes do not fit beside 6 of 10"
            );
            drop(first);
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(6));
        });
        assert_eq!(
            ahead.acquire(25).bytes,
            10,
            "an oversized chunk holds the whole budget"
        );
    }

    /// Freed bytes wake the async reader even when the release comes before it waits.
    #[test]
    fn a_release_wakes_the_async_reader_waiting_or_not() {
        let ahead = ReadAhead::new(10);
        drop(ahead.acquire(10));
        // A stored wake makes the wait ready on its first poll.
        let woke = futures::FutureExt::now_or_never(ahead.freed_async.notified());
        assert!(woke.is_some(), "a release before the wait was lost");
    }

    /// A width past the semaphore's ceiling is clamped, not a panic that leaves it unset.
    #[test]
    fn read_in_flight_is_clamped_to_what_a_semaphore_holds() {
        let config = ReadConfig::from_call(None, None, None, Some(usize::MAX), false);
        assert_eq!(config.read_in_flight, Semaphore::MAX_PERMITS);
        let config = ReadConfig::from_call(None, None, None, Some(0), false);
        assert_eq!(
            config.read_in_flight, READ_IN_FLIGHT,
            "zero means the default"
        );
    }

    /// The async reader's non-blocking take: the same room rule as `acquire`, answered now.
    #[test]
    fn try_acquire_takes_only_what_fits_now() {
        let ahead = ReadAhead::new(10);
        let first = ahead.try_acquire(6).expect("an empty budget has room");
        assert!(
            ahead.try_acquire(6).is_none(),
            "6 more do not fit beside 6 of 10"
        );
        let second = ahead.try_acquire(4).expect("4 more fit exactly");
        drop((first, second));
        assert_eq!(
            ahead.try_acquire(25).map(|h| h.bytes),
            Some(10),
            "with nothing held an oversized job still starts, holding the whole budget"
        );
    }

    /// A decode that panics still gives its job's read-ahead back, so the readers waiting on
    /// it run and the panic reaches the caller instead of a hang.
    #[test]
    fn a_panicking_decode_gives_its_read_ahead_back() {
        let ahead = ReadAhead::new(10);
        let pool = QueuePool::new(2, "test-panic").expect("pool");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch(|b| {
                let held = Arc::new(ahead.acquire(10));
                for fails in [false, true] {
                    let held = held.clone();
                    // SAFETY: `ahead` outlives the batch.
                    unsafe {
                        b.spawn(&pool, move || {
                            let _held = held;
                            assert!(!fails, "decode failed");
                        });
                    }
                }
            });
        }));
        assert!(caught.is_err(), "the panic reaches the caller");
        assert_eq!(*ahead.held.lock().unwrap(), 0, "the bytes were given back");
    }

    /// The pools are built at the size asked for, and the size is one-shot.
    #[test]
    fn the_io_pool_is_wider_than_the_cpu_pool_and_both_report_what_they_built() {
        Python::initialize();
        Python::attach(|py| {
            let config = ReadConfig::from_call(None, None, None, None, true);
            let (io, cpu) = pools(py, config).expect("the pools must be buildable");
            assert_eq!(
                (io.width(), cpu.width()),
                default_widths(cores()),
                "with nothing asked, the pools are the defaults for this machine"
            );
            assert_eq!(
                pool_sizes(),
                (Some(io.width()), Some(cpu.width())),
                "what is reported is read off the pools, not computed a second time"
            );
            assert!(io.width() > cpu.width());

            // A later call naming a different width is answered by the pool that exists.
            let narrower = ReadConfig::from_call(Some(1), Some(1), None, None, false);
            let (io2, cpu2) = pools(py, narrower).expect("already built");
            assert_eq!(io2.width(), io.width());
            assert_eq!(cpu2.width(), cpu.width());
        });
    }
}
