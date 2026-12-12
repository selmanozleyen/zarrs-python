//! Reading and decoding the innermost chunks of one call, concurrently.
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::{PyResult, Python};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::chunk_grid::api::iterators::ContiguousLinearisedIndices;
use zarrs::array::{
    ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset,
    ArrayToBytesCodecDecodeIntoExt, CodecChainBound, CodecOptions, CowBytes, FillValue, Resources,
    SyncBytesPartialDecoderTraits, ravel_indices,
};
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{Bytes, StoreKey, SyncReadableStorage as ReadableStorage};

use crate::CodecPipelineImpl;
use crate::chunk_item::ChunkItem;
use crate::shard_index::{ShardDecoder, ShardInfo};
use zarrs::array::codec::api::ByteIntervalPartialDecoder;

use crate::utils::{PyCodecErrExt as _, PyErrExt as _, key_partial_decoder};

/// The per-array state a decode needs, shared by every job of a call.
struct JobContext {
    raw: bool,
    shard: Arc<ShardInfo>,
    store: ReadableStorage,
    codec_options: CodecOptions,
    /// One decode per job: the decode pool, not the codec, is the parallelism.
    resources: Resources,
    element_size: usize,
    fill_value: FillValue,
    /// The inner chunk when sharded, the chunk when not.
    decode_shape: Vec<NonZeroU64>,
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
}

impl ReadAhead {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            held: Mutex::new(0),
            freed: std::sync::Condvar::new(),
        }
    }

    /// Wait for room for `want` bytes and hold them; returns what to give back.
    fn acquire(&self, want: usize) -> usize {
        let want = want.min(self.limit);
        let mut held = self.held.lock().expect("read-ahead poisoned");
        while *held > 0 && *held + want > self.limit {
            held = self.freed.wait(held).expect("read-ahead poisoned");
        }
        *held += want;
        want
    }

    fn release(&self, n: usize) {
        *self.held.lock().expect("read-ahead poisoned") -= n;
        self.freed.notify_all();
    }
}

/// The default read-ahead: enough for the read pool to keep many small chunks in flight, few
/// enough large ones that undecoded bytes stay a fraction of a typical output.
pub(crate) const READ_AHEAD_BYTES: usize = 256 << 20;

/// Shard and subshard decoders built during one call.
impl JobContext {
    /// An unsharded chunk may be missing; a chunk its shard index names may not.
    fn may_be_absent(&self) -> bool {
        self.shard.depth() == 0
    }
}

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
    /// shards than readers), one decode per inner chunk.
    pub(crate) fn retrieve_chunk_units(
        &self,
        shard: &Arc<ShardInfo>,
        items: &[ChunkItem],
        output: UnsafeCellSlice<'_, u8>,
        (read_pool, decode_pool): &(Arc<QueuePool>, Arc<QueuePool>),
        read_ahead_bytes: usize,
    ) -> PyResult<()> {
        let element_size = self.element_size()?;
        let Some(first) = items.first() else {
            return prove_boxes(&[], output.len(), element_size);
        };
        // Unsharded: chunk shapes are uniform, so any item's will do.
        let decode_shape = shard
            .subchunk_shape()
            .map_or_else(|| first.shape.clone(), |shape| shape.to_vec());
        let ctx = JobContext {
            raw: is_raw(&shard.inner_chain, &decode_shape)?,
            shard: shard.clone(),
            store: self.readable_store.clone(),
            codec_options: self.codec_options.clone(),
            resources: Resources::default().with_compute_target(1),
            element_size,
            fill_value: self.fill_value.clone(),
            decode_shape,
            read_ahead: ReadAhead::new(read_ahead_bytes),
        };

        let located = self.locate_chunks(items, &ctx, read_pool)?;
        prove_boxes(&located, output.len(), element_size)?;
        // Interleave so the decoders running at once write far-apart parts of the output.
        let jobs = spread(
            jobs(&located, output, &ctx, read_pool.width())?,
            decode_pool.width(),
        );

        // A handoff from reader to decoder costs a wakeup, and pays off only when the read
        // overlaps other work. When every job is one unit and a decoder is free for each, a
        // job reads and decodes on that decoder at once, as a one-pool reader would. When the
        // decoders are busy, the job reads now on the read pool, so its read overlaps the wait
        // for a decoder. The count of free decoders is a snapshot: a stale one only picks the
        // slower of two correct paths. All or none: an inline job that waited on read-ahead
        // held by a queued decode could hold the worker that decode needs.
        let inline =
            jobs.iter().all(|job| job.units.len() == 1) && jobs.len() <= decode_pool.free();

        let failure: Mutex<Option<String>> = Mutex::new(None);
        // Every job is queued at once and the pool widths are the only bound. A reader hands each
        // chunk it read to the decode pool, and `batch` returns once both have run.
        batch(|b| {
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
            INDEX_CALL_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(found.clone());
        }
        let cached = self
            .cache_shard_indexes
            .then(|| {
                let indexes = self
                    .shard_indexes
                    .lock()
                    .expect("shard index cache poisoned");
                indexes
                    .get(key)
                    .and_then(|levels| levels.get(path))
                    .cloned()
            })
            .flatten();
        let decoder = if let Some(found) = cached {
            INDEX_ARRAY_HITS.fetch_add(1, Ordering::Relaxed);
            found
        } else {
            INDEX_BUILDS.fetch_add(1, Ordering::Relaxed);
            let built = Arc::new(build()?);
            if self.cache_shard_indexes {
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
        item: &ChunkItem,
        ctx: &JobContext,
        decoders: &mut IndexCache,
    ) -> PyResult<Option<Extent>> {
        let shard = &ctx.shard;
        // Not sharded: the store value is the chunk.
        if shard.depth() == 0 {
            return Ok(Some((0, None)));
        }
        let mut shard_shape = item.shape.clone();
        let mut offset: Vec<u64> = item.chunk_subset.start().to_vec();
        // (offset, length) of the level being descended into, absolute in the store value.
        let mut extent: Option<(u64, u64)> = None;
        let mut path: Vec<u64> = Vec::new();

        for depth in 0..shard.depth() {
            let level_shape = shard.subchunk_shape_at(depth);
            if level_shape.len() != shard_shape.len() || level_shape.len() != offset.len() {
                return Err(PyRuntimeError::new_err(format!(
                    "{}: level {depth} has {} axes against a chunk of {} and a position of {}",
                    item.key,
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

            let decoder = self.index_decoder(decoders, &item.key, &path, || {
                let file = key_partial_decoder(&self.readable_store, &item.key);
                let input: Arc<dyn SyncBytesPartialDecoderTraits> = match extent {
                    None => file,
                    Some((base, len)) => Arc::new(ByteIntervalPartialDecoder::new(file, base, len)),
                };
                shard.level_decoder(
                    depth,
                    input,
                    shard_shape.clone(),
                    &ctx.codec_options,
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
        // `push_box` takes arbitrary arguments, and an item overflowing its inner chunk would
        // read the wrong elements.
        let held = item.chunk_subset.shape();
        if held.len() != offset.len()
            || held
                .iter()
                .zip(offset.iter())
                .zip(shard_shape.iter())
                .any(|((want, at), extent)| at + want > extent.get())
        {
            return Err(PyRuntimeError::new_err(format!(
                "{}: the item spans {} from {:?} within an inner chunk of {:?}, so it is not \
                 one decode unit",
                item.key,
                item.chunk_subset,
                offset,
                shard_shape.iter().map(|d| d.get()).collect::<Vec<_>>()
            )));
        }
        Ok(extent.map(|(base, len)| (base, Some(len))))
    }

    /// Where each item's innermost chunk lives, from its shard's own offset/size table. The
    /// outermost indexes missing from the cache are read in parallel first, on the read pool.
    fn locate_chunks<'a>(
        &self,
        items: &'a [ChunkItem],
        ctx: &JobContext,
        read_pool: &QueuePool,
    ) -> PyResult<Vec<(&'a ChunkItem, Option<Extent>)>> {
        let mut decoders = IndexCache::new();
        if ctx.shard.depth() > 0 {
            self.prefetch_indexes(items, ctx, read_pool, &mut decoders)?;
        }
        items
            .iter()
            .map(|item| Ok((item, self.locate(item, ctx, &mut decoders)?)))
            .collect()
    }

    /// Build every outermost shard index the call needs and the array has not cached, in
    /// parallel, into `decoders`.
    fn prefetch_indexes(
        &self,
        items: &[ChunkItem],
        ctx: &JobContext,
        read_pool: &QueuePool,
        decoders: &mut IndexCache,
    ) -> PyResult<()> {
        let mut missing: Vec<&ChunkItem> = Vec::new();
        {
            let cached = self
                .shard_indexes
                .lock()
                .expect("shard index cache poisoned");
            let mut seen = std::collections::HashSet::new();
            for item in items {
                let have = self.cache_shard_indexes
                    && cached
                        .get(&item.key)
                        .is_some_and(|l| l.contains_key(&[][..]));
                if !have && seen.insert(&item.key) {
                    missing.push(item);
                }
            }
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
                            key_partial_decoder(&self.readable_store, &item.key),
                            item.shape.clone(),
                            &ctx.codec_options,
                            &ctx.resources,
                        );
                        built
                            .lock()
                            .expect("index slot poisoned")
                            .push((&item.key, decoder));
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
}

pub(crate) static RAW_JOBS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CHUNK_JOBS: AtomicU64 = AtomicU64::new(0);

/// Past this many reads per chunk, reading the whole chunk is cheaper...
const RAW_MAX_READS: usize = 2;
/// ...unless the runs are this long on average, when the bytes skipped outweigh the reads.
// ponytail: fixed at 64 KiB from one SSD; measured off Lustre only, where an RPC is 1-4 MiB.
const RAW_MIN_RUN_BYTES: u64 = 64 * 1024;

/// Read an uncompressed item's runs as their own byte ranges, rather than its whole chunk.
pub(crate) fn read_runs_raw(runs: usize, elements: u64, element_size: usize) -> bool {
    let bytes = elements.saturating_mul(element_size as u64);
    runs <= RAW_MAX_READS || bytes / runs.max(1) as u64 >= RAW_MIN_RUN_BYTES
}

/// A read split from a shard never takes more of it than this.
// ponytail: fixed at 4 MiB, a Lustre RPC's size; measured off Lustre only.
const JOB_BYTES: u64 = 4 << 20;
/// Reads per reader a call aims for, so a small call still keeps every reader busy and its
/// first decodes start early.
// ponytail: 4 is a guess; calls running at once share the readers, which this does not see.
const READS_PER_READER: u64 = 4;

pub(crate) static READ_CALLS: AtomicU64 = AtomicU64::new(0);
pub(crate) static READ_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static READS: AtomicU64 = AtomicU64::new(0);

/// Every output box of the call is inside one output, no two overlap, and together they hold
/// exactly the output's elements: every byte is written exactly once. The views the jobs build
/// over the output take disjointness on trust, so this is what makes them sound. Bounds are
/// checked by the views themselves.
fn prove_boxes(
    located: &[(&ChunkItem, Option<Extent>)],
    output_len: usize,
    element_size: usize,
) -> PyResult<()> {
    let bad = |message: String| PyRuntimeError::new_err(message);
    let mut boxes: Vec<(&StoreKey, &[u64], &[u64])> = Vec::new();
    let mut total = 0u64;
    for (item, _) in located {
        if item.array_shape != located[0].0.array_shape {
            return Err(bad(format!("{}: a different output shape", item.key)));
        }
        for (_, out_box) in item.boxes.iter() {
            total += out_box.num_elements();
            boxes.push((&item.key, out_box.start(), out_box.shape()));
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
    raw: bool,
    items: Vec<&'a ChunkItem>,
}

/// One read: units of one store key, fetched in one call so the value is opened once.
struct Job<'a> {
    key: &'a StoreKey,
    units: Vec<Unit<'a>>,
    output: UnsafeCellSlice<'a, u8>,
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
    located: &[(&'a ChunkItem, Option<Extent>)],
    output: UnsafeCellSlice<'a, u8>,
    ctx: &'a JobContext,
    readers: usize,
) -> PyResult<Vec<Job<'a>>> {
    let shape: Vec<u64> = ctx.decode_shape.iter().map(|d| d.get()).collect();
    let size = ctx.element_size as u64;
    let mut units: Vec<(&'a StoreKey, Unit<'a>)> = Vec::with_capacity(located.len());
    let mut by_chunk: HashMap<(&StoreKey, u64), usize> = HashMap::new();
    for &(item, extent) in located {
        let Some((base, len)) = extent else {
            fill_boxes(item, output, ctx).map_py_err::<PyRuntimeError>()?;
            continue;
        };
        if ctx.raw {
            let runs = item
                .boxes
                .iter()
                .map(|(chunk_box, _)| ContiguousLinearisedIndices::new(chunk_box, &shape))
                .collect::<Result<Vec<_>, _>>()
                .map_py_err::<PyRuntimeError>()?;
            let count = runs.iter().map(ContiguousLinearisedIndices::len).sum();
            let elements = item.boxes.iter().map(|(b, _)| b.num_elements()).sum();
            if read_runs_raw(count, elements, ctx.element_size) {
                let ranges = runs
                    .iter()
                    .flatten()
                    .map(|(at, n)| (base + at * size, Some(n * size)))
                    .collect();
                RAW_JOBS.fetch_add(count as u64, Ordering::Relaxed);
                units.push((
                    &item.key,
                    Unit {
                        ranges,
                        raw: true,
                        items: vec![item],
                    },
                ));
                continue;
            }
        }
        // Items on the same chunk share one read and decode.
        if let Some(&u) = by_chunk.get(&(&item.key, base)) {
            units[u].1.items.push(item);
            continue;
        }
        by_chunk.insert((&item.key, base), units.len());
        CHUNK_JOBS.fetch_add(1, Ordering::Relaxed);
        units.push((
            &item.key,
            Unit {
                ranges: vec![(base, len)],
                raw: false,
                items: vec![item],
            },
        ));
    }

    // A shard's units in file order, so adjacent chunks merge into one range.
    units.sort_by_key(|(key, unit)| (*key, unit.ranges[0].0));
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
    let cut = if shards >= readers.max(1) {
        u64::MAX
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
                    output,
                });
            }
        }
    }
    READ_CALLS.fetch_add(1, Ordering::Relaxed);
    READ_BYTES.fetch_add(total, Ordering::Relaxed);
    READS.fetch_add(jobs.len() as u64, Ordering::Relaxed);
    // Queued in output order, so on high-latency storage chunks arrive roughly as wanted.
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
    output: UnsafeCellSlice<'a, u8>,
    item: &ChunkItem,
    out_box: &ArraySubset,
    ctx: &JobContext,
) -> Result<ArrayBytesFixedDisjointView<'a>, String> {
    let shape: &[u64] = bytemuck::must_cast_slice(&item.array_shape);
    // SAFETY: passed on from the caller.
    unsafe { ArrayBytesFixedDisjointView::new(output, ctx.element_size, shape, out_box.clone()) }
        .map_err(|e| e.to_string())
}

/// An absent chunk contributes only fill value.
fn fill_boxes(
    item: &ChunkItem,
    output: UnsafeCellSlice<'_, u8>,
    ctx: &JobContext,
) -> Result<(), String> {
    for (_, out_box) in item.boxes.iter() {
        // SAFETY: `prove_boxes` holds, and an absent item has no job.
        let mut view = unsafe { out_view(output, item, out_box, ctx)? };
        view.fill(ctx.fill_value.as_ne_bytes())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Where an item's output starts, as a flat element offset. Orders jobs only.
fn output_offset(item: &ChunkItem) -> u64 {
    let shape = bytemuck::must_cast_slice::<_, u64>(&item.array_shape);
    item.boxes
        .first()
        .and_then(|(_, out_box)| ravel_indices(out_box.start(), shape))
        .unwrap_or(u64::MAX)
}

pub(crate) static INDEX_CALL_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDEX_ARRAY_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);

/// The cores this process may use, looked up once: on Linux each lookup reads the cgroup
/// quota files, which every read call would otherwise pay.
fn default_pool_size() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES
        .get_or_init(|| std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get))
}

/// Reads kept in flight however few the cores; an idle reader is a parked thread.
const READ_FLOOR: usize = 64;

/// Default `(read, decode)` widths: decoders get every core up to 16 and half of them past that.
fn default_widths(cores: usize) -> (usize, usize) {
    (
        cores.max(READ_FLOOR),
        if cores <= 16 { cores } else { cores / 2 },
    )
}

static READ_POOL: OnceLock<Arc<QueuePool>> = OnceLock::new();

type QueueTask = Box<dyn FnOnce() + Send + 'static>;
type Panic = Box<dyn std::any::Any + Send>;

/// Worker threads serving one queue, built once and never resized.
///
/// An idle worker waits on a stack, and a new task wakes the one that went idle last. A light
/// load (one chunk per call) then stays on the few threads whose stacks, caches and malloc
/// arenas are warm, rather than rotating through every thread of a 64-wide read pool; a
/// backlog still wakes as many as there are tasks.
pub(crate) struct QueuePool {
    shared: Arc<PoolShared>,
    width: usize,
}

struct PoolShared {
    state: Mutex<PoolState>,
    threads: OnceLock<Vec<std::thread::Thread>>,
}

#[derive(Default)]
struct PoolState {
    tasks: std::collections::VecDeque<QueueTask>,
    /// Idle workers, most recently idle last.
    idle: Vec<usize>,
    /// Whether each worker is on `idle`, so a spurious wakeup neither pushes it twice nor
    /// leaves a busy worker there to be woken in place of an idle one.
    parked: Vec<bool>,
    /// Workers woken and not yet back at the queue, and which they are: a task already has a
    /// worker on its way while there are no more queued tasks than these.
    waking: usize,
    woken: Vec<bool>,
}

impl QueuePool {
    fn new(width: usize, name: &'static str) -> PyResult<Self> {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                parked: vec![false; width],
                woken: vec![false; width],
                ..PoolState::default()
            }),
            threads: OnceLock::new(),
        });
        let mut threads = Vec::with_capacity(width);
        for i in 0..width {
            let shared = shared.clone();
            let handle = std::thread::Builder::new()
                .name(format!("zarrs-{name}-{i}"))
                .spawn(move || shared.work(i))
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("could not create the {name} pool: {e}"))
                })?;
            threads.push(handle.thread().clone());
        }
        // Workers park until a task names them, which needs every handle first.
        let _ = shared.threads.set(threads);
        Ok(Self { shared, width })
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Workers parked with no task on its way to them: free to start a task now. A snapshot,
    /// stale as soon as the lock is released, so use it only to choose between correct paths.
    pub(crate) fn free(&self) -> usize {
        self.shared
            .state
            .lock()
            .expect("pool queue poisoned")
            .idle
            .len()
    }

    fn send(&self, task: QueueTask) {
        let wake = {
            let mut state = self.shared.state.lock().expect("pool queue poisoned");
            state.tasks.push_back(task);
            let wake = if state.tasks.len() > state.waking {
                state.idle.pop()
            } else {
                None
            };
            if let Some(i) = wake {
                state.parked[i] = false;
                state.woken[i] = true;
                state.waking += 1;
            }
            wake
        };
        if let (Some(i), Some(threads)) = (wake, self.shared.threads.get()) {
            threads[i].unpark();
        }
    }
}

impl PoolShared {
    fn work(&self, me: usize) {
        loop {
            let task = {
                let mut state = self.state.lock().expect("pool queue poisoned");
                if state.woken[me] {
                    state.woken[me] = false;
                    state.waking -= 1;
                }
                match state.tasks.pop_front() {
                    Some(task) => {
                        if state.parked[me] {
                            state.parked[me] = false;
                            state.idle.retain(|&i| i != me);
                        }
                        Some(task)
                    }
                    None => {
                        if !state.parked[me] {
                            state.parked[me] = true;
                            state.idle.push(me);
                        }
                        None
                    }
                }
            };
            match task {
                Some(task) => task(),
                // Woken by `send` (which took this worker off the stack) or spuriously; either
                // way the loop looks at the queue again.
                None => std::thread::park(),
            }
        }
    }
}

/// The handle every task of one `batch` carries; the batch returns once all are dropped.
#[derive(Clone)]
pub(crate) struct Batch {
    /// Held, not read: `batch` waits until every clone is dropped.
    _wg: crossbeam_utils::sync::WaitGroup,
    panic: Arc<Mutex<Option<Panic>>>,
}

impl Batch {
    /// # Safety
    /// Whatever `task` borrows must outlive the `batch` call this handle came from.
    unsafe fn spawn<'a>(&self, pool: &QueuePool, task: impl FnOnce() + Send + 'a) {
        let b = self.clone();
        let task: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            // The whole handle: a 2021 closure naming only `b.panic` captures just that field,
            // and the `WaitGroup` would be dropped before the task had run.
            let b = b;
            if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)) {
                keep_first(&b.panic, p);
            }
        });
        // SAFETY: `b` goes when the task finishes, and `batch` waits for every clone of it.
        let task: QueueTask = unsafe { std::mem::transmute(task) };
        pool.send(task);
    }
}

/// Run `submit`, which queues tasks through the handle it is given, and return once every one
/// has finished, including tasks queued by other tasks. Re-raises the first task panic.
pub(crate) fn batch<R>(submit: impl FnOnce(Batch) -> R) -> R {
    struct WaitOnDrop(crossbeam_utils::sync::WaitGroup);
    impl Drop for WaitOnDrop {
        fn drop(&mut self) {
            std::mem::take(&mut self.0).wait();
        }
    }
    let root = crossbeam_utils::sync::WaitGroup::new();
    let panic = Arc::new(Mutex::new(None));
    let b = Batch {
        _wg: root.clone(),
        panic: panic.clone(),
    };
    // Waits on drop as well, so an unwind out of `submit` still cannot outlive a task.
    let wait = WaitOnDrop(root);
    let r = submit(b);
    drop(wait);
    if let Some(p) = panic.lock().expect("panic slot poisoned").take() {
        std::panic::resume_unwind(p);
    }
    r
}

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
) -> PyResult<()> {
    for (limit, asked, knob) in [
        (io.width(), config.read_workers, "read_workers"),
        (dec.width(), config.decode_workers, "decode_workers"),
    ] {
        if asked == limit {
            continue;
        }
        let message = format!(
            "codec_pipeline.{knob} = {asked} but this process built {limit} workers, \
             so {limit} will be used. The pools are sized by the first call and cannot change."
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
    pub(crate) strict: bool,
}

impl ReadConfig {
    /// Zero or absent means the default for this machine.
    pub(crate) fn from_call(
        read_workers: Option<usize>,
        decode_workers: Option<usize>,
        read_ahead_bytes: Option<usize>,
        strict: bool,
    ) -> Self {
        let (read, decode) = default_widths(default_pool_size());
        Self {
            read_workers: read_workers.filter(|n| *n > 0).unwrap_or(read),
            decode_workers: decode_workers.filter(|n| *n > 0).unwrap_or(decode),
            read_ahead_bytes: read_ahead_bytes
                .filter(|n| *n > 0)
                .unwrap_or(READ_AHEAD_BYTES),
            strict,
        }
    }
}

/// Keep the first failure; later ones are usually consequences of it.
fn keep_first<T>(slot: &Mutex<Option<T>>, value: T) {
    slot.lock()
        .expect("failure slot poisoned")
        .get_or_insert(value);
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
    ctx: &'env JobContext,
    inline: bool,
) {
    let held = ctx.read_ahead.acquire(expected_bytes(&job, ctx));
    let parts = match fetch(&job, ctx) {
        Ok(Some(parts)) => parts,
        Ok(None) => {
            let filled = if ctx.may_be_absent() {
                job.units
                    .iter()
                    .flat_map(|u| &u.items)
                    .try_for_each(|item| fill_boxes(item, job.output, ctx))
            } else {
                Err("vanished between index and read".to_string())
            };
            ctx.read_ahead.release(held);
            if let Err(e) = filled {
                keep_first(failure, format!("{}: {e}", job.key));
            }
            return;
        }
        Err(e) => {
            ctx.read_ahead.release(held);
            keep_first(failure, format!("read {} failed: {e}", job.key));
            return;
        }
    };
    // The last decode of the job gives its read-ahead back.
    let left = Arc::new(std::sync::atomic::AtomicUsize::new(job.units.len()));
    let (key, output) = (job.key, job.output);
    if inline {
        // Already on a decode worker: decode here, on the thread that read the bytes.
        for (unit, parts) in job.units.iter().zip(&parts) {
            let result =
                SCRATCH.with(|cell| decode_one(unit, parts, output, ctx, &mut cell.borrow_mut()));
            if let Err(e) = result {
                keep_first(failure, format!("{key}: {e}"));
            }
        }
        ctx.read_ahead.release(held);
        return;
    }
    for (unit, parts) in job.units.into_iter().zip(parts) {
        let left = left.clone();
        // Raw units too: a reader that copies inline stops issuing reads.
        // SAFETY: the unit and `failure` borrow from the caller of `batch`, which outlives it.
        unsafe {
            b.spawn(dec, move || {
                let result = SCRATCH
                    .with(|cell| decode_one(&unit, &parts, output, ctx, &mut cell.borrow_mut()));
                if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    ctx.read_ahead.release(held);
                }
                if let Err(e) = result {
                    keep_first(failure, format!("{key}: {e}"));
                }
            });
        }
    }
}

/// Every unit's ranges, adjacent ones merged, each merged range read into a pooled buffer; per
/// unit, its ranges' bytes, sliced without a copy. `None` if the value is absent.
fn fetch(job: &Job<'_>, ctx: &JobContext) -> Result<Option<Vec<Vec<Bytes>>>, String> {
    // (offset, length, unit, range) in file order; a whole-value range is alone in its job.
    let mut wanted: Vec<(u64, Option<u64>, usize)> = job
        .units
        .iter()
        .enumerate()
        .flat_map(|(u, unit)| unit.ranges.iter().map(move |&(at, len)| (at, len, u)))
        .collect();
    wanted.sort_by_key(|w| w.0);
    let mut merged: Vec<(u64, Option<u64>)> = Vec::new();
    for &(at, len, _) in &wanted {
        match (merged.last_mut(), len) {
            (Some((start, Some(n))), Some(len)) if *start + *n >= at => {
                *n = (*n).max(at + len - *start);
            }
            _ => merged.push((at, len)),
        }
    }
    // Each coalesced range is read into a buffer from the pool, which returns to it once the
    // decode that holds the last slice of it is done -- on whatever thread that is.
    let mut blocks = Vec::with_capacity(merged.len());
    for &(at, len) in &merged {
        // A whole unsharded chunk has no known encoded length: its range is open, and the store
        // reads to the end of the value with no separate size request.
        let mut buf = match len {
            Some(len) => take_buffer(usize::try_from(len).map_err(|e| e.to_string())?),
            None => take_any_buffer(),
        };
        if !ctx
            .store
            .get_partial_into(job.key, ByteRange::FromStart(at, len), &mut buf)
            .map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        blocks.push(Bytes::from_owner(Pooled(buf)));
    }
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
    Ok(Some(parts))
}

/// Read buffers kept for reuse. The read-ahead budget bounds how many are live at once.
static READ_BUFFERS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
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
/// with room rounded up to a power of two, so that it fits later reads of a similar size. A
/// pooled buffer is never grown: that would copy it and fault in fresh pages, the costs the
/// pool avoids.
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
/// recently returned one, whose pages are most likely still resident.
fn take_any_buffer() -> Vec<u8> {
    READ_BUFFERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop()
        .unwrap_or_default()
}

/// What a read will hold until decoded: its byte ranges, or the decoded size when the range is
/// a whole unsharded chunk of unknown encoded length.
fn expected_bytes(job: &Job<'_>, ctx: &JobContext) -> usize {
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

/// Decode one inner chunk, then copy each item's boxes out of it into the output.
fn decode_one(
    unit: &Unit<'_>,
    parts: &[Bytes],
    output: UnsafeCellSlice<'_, u8>,
    ctx: &JobContext,
    scratch: &mut Vec<u8>,
) -> Result<(), String> {
    let size = ctx.element_size;
    if unit.raw {
        // The parts are the item's runs in box order, so each box takes the next few.
        let [item] = unit.items[..] else {
            return Err("a raw unit serves one item".to_string());
        };
        let shape: Vec<u64> = ctx.decode_shape.iter().map(|s| s.get()).collect();
        let mut parts = parts.iter();
        for (chunk_box, out_box) in item.boxes.iter() {
            let runs = ContiguousLinearisedIndices::new(chunk_box, &shape)
                .map_err(|e| e.to_string())?
                .len();
            // SAFETY: `prove_boxes` holds, and this item is this unit's alone.
            let mut view = unsafe { out_view(output, item, out_box, ctx)? };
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
    let shape: Vec<u64> = ctx.decode_shape.iter().map(|s| s.get()).collect();
    let whole = ArraySubset::new_with_shape(shape.clone());
    // One box that is the whole decode unit, and one contiguous run of the output: decode
    // straight into it. Anything else -- a box that is a strided part of the output, a stepped
    // or partial selection, several items -- decodes into this thread's scratch and copies out,
    // so no read allocates a buffer of the chunk's size.
    if let [item] = unit.items[..]
        && let [(chunk_box, out_box)] = &item.boxes[..]
        && *chunk_box == whole
    {
        // SAFETY: `prove_boxes` holds, and this box is this unit's alone.
        let view = unsafe { out_view(output, item, out_box, ctx)? };
        if view.num_contiguous_elements() as u64 == whole.num_elements() {
            return decode_into(bytes, view, ctx);
        }
    }

    let decoded: &[u8] = if ctx.raw {
        bytes
    } else {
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
                &shape,
                whole,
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
                ContiguousLinearisedIndices::new(chunk_box, &shape).map_err(|e| e.to_string())?;
            // SAFETY: `prove_boxes` holds, and each item is in exactly one unit.
            let view = unsafe { out_view(output, item, out_box, ctx)? };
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
    ctx: &JobContext,
) -> Result<(), String> {
    ctx.shard
        .inner_chain
        .decode_into(
            CowBytes::from(bytes).into(),
            &ctx.decode_shape,
            &mut ArrayBytesTarget::Fixed(view),
            &ctx.codec_options,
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
                        vec![a(&[start]), a(&[0])],
                        vec![a(&[len]), a(&[4])],
                        vec![a(&[out]), a(&[0])],
                    )?;
                }
                Ok(handle)
            };
            let check = |handle: &crate::chunk_item::ChunkItems| {
                let located: Vec<_> = handle.as_slice().iter().map(|i| (i, None)).collect();
                prove_boxes(&located, 16 * 2, 2)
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

    /// A batch returns only after every task, including ones queued by other tasks on the
    /// other pool, and a panic comes back to the caller without costing a pool a thread.
    #[test]
    fn batch_waits_for_nested_tasks_and_survives_a_panic() {
        let (reads, decodes) = (
            QueuePool::new(4, "t-read").unwrap(),
            QueuePool::new(2, "t-dec").unwrap(),
        );
        let mut out = vec![0u64; 1000];
        batch(|b| {
            for (i, c) in out.chunks_mut(10).enumerate() {
                let (inner, decodes) = (b.clone(), &decodes);
                // SAFETY: `out` and `decodes` outlive the batch.
                unsafe {
                    b.spawn(&reads, move || {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                        inner.spawn(decodes, move || {
                            // Slow enough that a batch returning early is always caught.
                            std::thread::sleep(std::time::Duration::from_millis(2));
                            c.iter_mut().for_each(|x| *x = i as u64 + 1);
                        });
                    });
                }
            }
        });
        assert!(
            out.chunks(10)
                .enumerate()
                .all(|(i, c)| c.iter().all(|&x| x == i as u64 + 1))
        );

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch(|b| unsafe { b.spawn(&decodes, || panic!("decode failed")) });
        }));
        assert!(caught.is_err(), "the task's panic reaches the caller");
        let mut ran = [false; 8];
        batch(|b| {
            for r in ran.iter_mut() {
                // SAFETY: `ran` outlives the batch.
                unsafe { b.spawn(&decodes, move || *r = true) };
            }
        });
        assert!(
            ran.iter().all(|&r| r),
            "both decode workers are still there"
        );
    }

    /// A reader waits while its chunk does not fit, and one chunk larger than the budget goes
    /// alone rather than never.
    #[test]
    fn read_ahead_holds_readers_back_until_bytes_are_decoded() {
        let ahead = Arc::new(ReadAhead::new(10));
        assert_eq!(ahead.acquire(6), 6);
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = {
            let ahead = ahead.clone();
            std::thread::spawn(move || {
                let got = ahead.acquire(6);
                tx.send(got).unwrap();
            })
        };
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "6 more bytes do not fit beside 6 of 10"
        );
        ahead.release(6);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(6));
        waiter.join().unwrap();
        ahead.release(6);
        assert_eq!(
            ahead.acquire(25),
            10,
            "an oversized chunk holds the whole budget"
        );
        ahead.release(10);
    }

    #[test]
    fn a_light_load_stays_on_one_worker_and_a_burst_wakes_them_all() {
        let pool = QueuePool::new(32, "test").expect("a pool");
        // 32 tasks that each wait for all 32: only done if every worker runs.
        let barrier = std::sync::Barrier::new(32);
        batch(|b| {
            for _ in 0..32 {
                unsafe {
                    b.spawn(&pool, || {
                        barrier.wait();
                    })
                };
            }
        });
        // Every worker has started; let the last of them go back to the idle stack.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // One task at a time: a worker that just went idle takes the next. The one that ran the
        // last task may not be back on the stack yet, so two or three alternate -- not 32.
        let names = Mutex::new(std::collections::HashSet::new());
        for _ in 0..100 {
            batch(|b| unsafe {
                b.spawn(&pool, || {
                    names
                        .lock()
                        .unwrap()
                        .insert(std::thread::current().name().map(str::to_owned));
                });
            });
        }
        assert!(
            names.lock().unwrap().len() <= 4,
            "{:?}",
            names.lock().unwrap()
        );
    }

    /// The defaults at the sizes they were measured on.
    #[test]
    fn default_widths_follow_the_measured_rule() {
        for (cores, want) in [
            (1, (64, 1)),
            (4, (64, 4)),
            (8, (64, 8)),
            (16, (64, 16)),
            (32, (64, 16)),
            (90, (90, 45)),
            (200, (200, 100)),
        ] {
            assert_eq!(default_widths(cores), want, "{cores} cpus");
        }
    }

    /// The pools are built at the size asked for, and the size is one-shot.
    #[test]
    fn the_io_pool_is_wider_than_the_cpu_pool_and_both_report_what_they_built() {
        Python::initialize();
        Python::attach(|py| {
            let config = ReadConfig::from_call(None, None, None, true);
            let (io, cpu) = pools(py, config).expect("the pools must be buildable");
            assert_eq!(
                (io.width(), cpu.width()),
                default_widths(default_pool_size()),
                "with nothing asked, the pools are the defaults for this machine"
            );
            assert_eq!(
                pool_sizes(),
                (Some(io.width()), Some(cpu.width())),
                "what is reported is read off the pools, not computed a second time"
            );
            assert!(io.width() > cpu.width());
            assert!(config.read_workers <= io.width());
            assert!(config.decode_workers <= cpu.width());

            // A later call naming a different width is answered by the pool that exists.
            let narrower = ReadConfig::from_call(Some(1), Some(1), None, false);
            let (io2, cpu2) = pools(py, narrower).expect("already built");
            assert_eq!(io2.width(), io.width());
            assert_eq!(cpu2.width(), cpu.width());
        });
    }
}
