//! Reading and decoding the innermost chunks of one call, concurrently.
use std::cell::Cell;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::PyAnyMethods;
use pyo3::{PyResult, Python};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::{
    ArrayBytesTarget, ArrayBytesFixedDisjointView, ArraySubset,
    ArrayToBytesCodecDecodeIntoExt, CodecOptions, CowBytes, FillValue, Resources, ravel_indices,
};
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{MaybeBytes, SyncReadableStorage, StoreKey};

use crate::CodecPipelineImpl;
use crate::chunk_item::ChunkItem;
use crate::shard_index::ShardInfo;
use zarrs::array::codec::api::ByteIntervalPartialDecoder;
use crate::ShardingPartialDecoder;

use crate::utils::{
    PyCodecErrExt as _, PyErrExt as _, coord_runs, gather, gather_pieces, key_partial_decoder,
};

/// The per-array state a decode needs, shared by every job of a call.
struct JobContext {
    raw: bool,
    shard: Arc<ShardInfo>,
    store: SyncReadableStorage,
    codec_options: CodecOptions,
    /// zarrs 0.24: per-call compute resources; a job decodes on one thread.
    resources: Resources,
    element_size: usize,
    fill_value: FillValue,
    /// An unsharded chunk may be missing; a chunk its shard index names may not.
    may_be_absent: bool,
    /// The inner chunk when sharded, the chunk when not.
    decode_shape: Vec<NonZeroU64>,
    /// Undecoded bytes the readers may hold ahead of the decoders.
    read_ahead: ReadAhead,
    /// The array's whole chain, sharding included: decodes a shard read whole.
    full_chain: Arc<zarrs::array::CodecChainBound>,
    /// How many decodes run at once: below this many whole shards, a shard job would idle
    /// the pool, so the call keeps one job per inner chunk.
    decode_width: usize,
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
        Self { limit: limit.max(1), held: Mutex::new(0), freed: std::sync::Condvar::new() }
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
#[derive(Default)]
struct CallDecoders {
    shards: HashMap<StoreKey, Arc<ShardingPartialDecoder>>,
    subshards: HashMap<(StoreKey, Vec<u64>), Arc<ShardingPartialDecoder>>,
}

impl CodecPipelineImpl {
    /// Read and decode `items`, one job per innermost chunk.
    pub(crate) fn retrieve_chunk_units(
        &self,
        shard: &Arc<ShardInfo>,
        items: &[ChunkItem],
        output: UnsafeCellSlice<'_, u8>,
        output_len: usize,
        pools: &(Arc<QueuePool>, Arc<QueuePool>),
        read_ahead_bytes: usize,
    ) -> PyResult<()> {
        let element_size = self.element_size()?;
        let ctx = JobContext {
            raw: self.inner_chunk_is_raw,
            shard: shard.clone(),
            store: self.readable_store.clone(),
            codec_options: self.codec_options.clone(),
            resources: Resources::default().with_compute_target(1),
            element_size,
            fill_value: self.fill_value.clone(),
            may_be_absent: shard.depth() == 0,
            // Unsharded: chunk shapes are uniform, so any item's will do.
            decode_shape: shard.subchunk_shape.as_ref().map_or_else(
                || items.first().map(|i| i.shape.clone()).unwrap_or_default(),
                |shape| shape.to_vec(),
            ),
            read_ahead: ReadAhead::new(read_ahead_bytes),
            full_chain: self.codec_chain.clone(),
            decode_width: pools.1.width(),
        };

        let located = self.locate_chunks(shard, items, &ctx)?;

        let disjoint = DisjointBytes::new(output, output_len);
        let (jobs, absent) = if let Some(jobs) = box_jobs(&located, output, output_len, &ctx)? {
            (jobs, Vec::new())
        } else {
            let (jobs, absent) = carve(&disjoint, &located, element_size, &ctx)?;
            // The output is `np.empty`, so a byte no job owns would be returned uninitialised.
            if disjoint.covered() != output_len {
                return Err(PyRuntimeError::new_err(format!(
                    "the batch covers {} of {output_len} output bytes; the rest would be \
                     returned uninitialised",
                    disjoint.covered()
                )));
            }
            (jobs, absent)
        };

        for piece in absent {
            fill(piece, &self.fill_value, element_size).map_py_err::<PyRuntimeError>()?;
        }
        if jobs.is_empty() {
            return Ok(());
        }

        let failure: Mutex<Option<String>> = Mutex::new(None);

        // Every job is queued at once and the pool widths are the only bound. A reader hands its
        // chunk to the decode pool, and `batch` returns once both have run.
        let (read_pool, decode_pool) = pools;
        batch(|b| {
            for job in jobs {
                let (failure, ctx, task_b) = (&failure, &ctx, b.clone());
                // SAFETY: `jobs`, `failure`, `ctx` and the pools all outlive this `batch` call.
                unsafe { b.spawn(read_pool, move || read_one(job, decode_pool, &task_b, failure, ctx)) };
            }
        });

        if let Some(e) = failure.lock().expect("failure slot poisoned").take() {
            return Err(PyRuntimeError::new_err(e));
        }
        Ok(())
    }

    /// A decoder from `call_cache`, then `array_cache`, or built and inserted into both.
    fn decoder_or_read<K, B>(
        &self,
        array_cache: &Mutex<HashMap<K, Arc<ShardingPartialDecoder>>>,
        call_cache: &mut HashMap<K, Arc<ShardingPartialDecoder>>,
        key: &K,
        build: B,
    ) -> PyResult<Arc<ShardingPartialDecoder>>
    where
        K: Eq + std::hash::Hash + Clone,
        B: FnOnce() -> PyResult<ShardingPartialDecoder>,
    {
        if let Some(found) = call_cache.get(key) {
            INDEX_CALL_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(found.clone());
        }
        if self.cache_shard_indexes {
            let found = array_cache
                .lock()
                .expect("shard index cache poisoned")
                .get(key)
                .cloned();
            if let Some(found) = found {
                INDEX_ARRAY_HITS.fetch_add(1, Ordering::Relaxed);
                call_cache.insert(key.clone(), found.clone());
                return Ok(found);
            }
        }
        INDEX_BUILDS.fetch_add(1, Ordering::Relaxed);
        let decoder = Arc::new(build()?);
        call_cache.insert(key.clone(), decoder.clone());
        if self.cache_shard_indexes {
            array_cache
                .lock()
                .expect("shard index cache poisoned")
                .insert(key.clone(), decoder.clone());
        }
        Ok(decoder)
    }

    /// The absolute byte range of the innermost chunk holding element `start`, or `None` if
    /// any level says it was never written.
    fn locate(
        &self,
        shard: &ShardInfo,
        item: &ChunkItem,
        start: &[u64],
        ctx: &JobContext,
        decoders: &mut CallDecoders,
    ) -> PyResult<Option<ByteRange>> {
        // Not sharded: the store value is the chunk.
        if shard.depth() == 0 {
            return Ok(Some(ByteRange::FromStart(0, None)));
        }
        let file = key_partial_decoder(&self.readable_store, &item.key);
        let mut shard_shape = item.shape.clone();
        let mut offset: Vec<u64> = start.to_vec();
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

            let decoder = if depth == 0 {
                self.decoder_or_read(&self.shard_indexes, &mut decoders.shards, &item.key, || {
                    shard.level_decoder(
                        0,
                        key_partial_decoder(&self.readable_store, &item.key),
                        item.shape.clone(),
                        &ctx.codec_options,
                        &ctx.resources,
                    )
                })?
            } else {
                let (base, len) = extent.expect("a level below 0 has a parent extent");
                let key = (item.key.clone(), path.clone());
                self.decoder_or_read(
                    &self.subshard_indexes,
                    &mut decoders.subshards,
                    &key,
                    || {
                        let input =
                            Arc::new(ByteIntervalPartialDecoder::new(file.clone(), base, len));
                        shard.level_decoder(
                            depth,
                            input,
                            shard_shape.clone(),
                            &ctx.codec_options,
                            &ctx.resources,
                        )
                    },
                )?
            };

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
        Ok(extent.map(|(base, len)| ByteRange::FromStart(base, Some(len))))
    }

    /// Where each item's innermost chunk lives, from its shard's own offset/size table.
    #[allow(clippy::type_complexity)]
    fn locate_chunks<'a>(
        &self,
        shard: &ShardInfo,
        items: &'a [ChunkItem],
        ctx: &JobContext,
    ) -> PyResult<Vec<(&'a ChunkItem, Option<ByteRange>)>> {
        let mut located = Vec::with_capacity(items.len());
        let mut decoders = CallDecoders::default();

        for item in items {
            coords_of(item)?;
            let start = item.chunk_subset.start().to_vec();
            located.push((item, self.locate(shard, item, &start, ctx, &mut decoders)?));
        }
        Ok(located)
    }
}

/// The disjoint output pieces one item writes, in the order its coordinates fill them: offset
/// order for a box, coordinate order for runs with their own output offsets.
fn output_pieces(item: &ChunkItem, element_size: usize) -> PyResult<Vec<(usize, usize)>> {
    if let Some(offsets) = &item.out_offsets {
        let too_large =
            || PyRuntimeError::new_err(format!("{}: output offset too large", item.key));
        let width = usize::try_from(item.run_len)
            .ok()
            .and_then(|r| r.checked_mul(element_size))
            .ok_or_else(too_large)?;
        // Runs that land back to back in the output share one piece; the gather fills pieces
        // in coordinate order, so where one ends is where the next begins.
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        for &at in offsets.iter() {
            let at = usize::try_from(at)
                .ok()
                .and_then(|at| at.checked_mul(element_size))
                .ok_or_else(too_large)?;
            match pieces.last_mut() {
                Some((start, len)) if *start + *len == at => *len += width,
                _ => pieces.push((at, width)),
            }
        }
        return Ok(pieces);
    }
    let full: Vec<u64> = item.array_shape.iter().map(|d| d.get()).collect();
    let start = item.subset.start();
    let shape = item.subset.shape();
    if start.len() != full.len() || shape.len() != full.len() {
        return Err(PyRuntimeError::new_err(format!(
            "{}: subset {} does not match an output of {full:?}",
            item.key, item.subset
        )));
    }
    box_pieces(item, &item.subset, &full, element_size)
}

fn box_pieces(
    item: &ChunkItem,
    subset: &ArraySubset,
    full: &[u64],
    element_size: usize,
) -> PyResult<Vec<(usize, usize)>> {
    let runs = subset
        .contiguous_linearised_indices(full)
        .map_err(|e| PyRuntimeError::new_err(format!("{}: {e}", item.key)))?;
    let width = usize::try_from(runs.contiguous_elements())
        .ok()
        .and_then(|r| r.checked_mul(element_size))
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!("{}: output run too large to address", item.key))
        })?;
    runs.iter()
        .map(|(index, _)| {
            usize::try_from(index)
                .ok()
                .and_then(|i| i.checked_mul(element_size))
                .map(|at| (at, width))
                .ok_or_else(|| {
                    PyRuntimeError::new_err(format!(
                        "{}: output offset too large to address",
                        item.key
                    ))
                })
        })
        .collect()
}

fn carve<'a>(
    output: &'a DisjointBytes<'a>,
    located: &[(&'a ChunkItem, Option<ByteRange>)],
    element_size: usize,
    ctx: &'a JobContext,
) -> PyResult<(Vec<Job<'a>>, Vec<&'a mut [u8]>)> {
    // Pass 1: what each item needs, and the element-count agreement. Nothing is vended yet.
    let mut plan: Vec<(usize, Vec<(usize, usize)>)> = Vec::with_capacity(located.len());
    // `decode_shape` is empty for an empty unsharded batch; the caller's coverage check reports it.
    if located.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let real_inner = (
        ctx.decode_shape[0].get(),
        ctx.decode_shape[1..].iter().map(|d| d.get()).product::<u64>(),
    );
    for (i, (item, _)) in located.iter().enumerate() {
        let coords = coords_of(item)?;
        // The coordinates are only right against the inner chunk they were built for.
        if item.claimed_inner != real_inner {
            return Err(PyRuntimeError::new_err(format!(
                "{} was described against an inner chunk of split {} and row stride {}, but \
                 this array decodes {} by {}; its coordinates would address the wrong elements",
                item.key,
                item.claimed_inner.0,
                item.claimed_inner.1,
                real_inner.0,
                real_inner.1,
            )));
        }
        let wanted = match &item.out_offsets {
            Some(offsets) if offsets.len() == coords.len() => {
                (offsets.len() as u64).checked_mul(item.run_len)
            }
            Some(_) => None,
            None => Some(item.subset.num_elements()),
        };
        if (coords.len() as u64).checked_mul(item.run_len) != wanted {
            return Err(PyRuntimeError::new_err(format!(
                "{} wants {} coordinates of {} elements but its output subset holds {}",
                item.key,
                coords.len(),
                item.run_len,
                item.subset.num_elements()
            )));
        }
        plan.push((i, output_pieces(item, element_size)?));
    }

    // Pass 2: vend every piece of every item in ascending output order.
    let mut vend: Vec<(usize, usize, usize, usize)> = plan
        .iter()
        .flat_map(|(i, pieces)| {
            pieces.iter().enumerate().map(move |(j, &(at, len))| (at, len, *i, j))
        })
        .collect();
    vend.sort_unstable_by_key(|&(at, _, _, _)| at);
    // Slot `j` of item `i`: a scattered item's pieces are vended out of address order.
    let mut slots: Vec<Vec<Option<&'a mut [u8]>>> = plan
        .iter()
        .map(|(_, pieces)| (0..pieces.len()).map(|_| None).collect())
        .collect();
    for (at, len, i, j) in vend {
        let Some(piece) = output.take(at, len) else {
            return Err(PyRuntimeError::new_err(format!(
                "{} claims output bytes {at}..{}, which run backwards into a piece already \
                 handed out or past the buffer",
                located[i].0.key,
                at.saturating_add(len)
            )));
        };
        slots[i][j] = Some(piece);
    }
    let mut taken: Vec<Vec<&'a mut [u8]>> = slots
        .into_iter()
        .map(|item| item.into_iter().map(|p| p.expect("every piece is vended or refused")).collect())
        .collect();

    let mut jobs: Vec<Job<'a>> = Vec::with_capacity(located.len());
    let mut absent: Vec<&'a mut [u8]> = Vec::new();
    let mut by_chunk: HashMap<(StoreKey, u64, u64), usize> = HashMap::new();
    // Queued in output order, so on high-latency storage chunks arrive roughly as wanted.
    let mut order: Vec<usize> = (0..located.len()).collect();
    order.sort_by_key(|&i| output_offset(located[i].0));
    for i in order {
        let (item, range) = &located[i];
        let pieces = std::mem::take(&mut taken[i]);
        match range {
            // Uncompressed: read each run as its own byte range, if that is few reads.
            Some(range)
                if ctx.raw && raw_pays(coords_of(item)?, item.run_len, ctx) =>
            {
                raw_row_jobs(
                    item,
                    *range,
                    pieces,
                    coords_of(item)?,
                    element_size,
                    ctx,
                    &mut jobs,
                )?;
            }
            Some(range) => {
                let coords = coords_of(item)?;
                // Items on the same chunk share one read and decode.
                let chunk = (item.key.clone(), range.start(0), range.length(0));
                if let Some(&j) = by_chunk.get(&chunk) {
                    jobs[j].shared.push(Part {
                        out: pieces,
                        coords,
                        run_len: item.run_len,
                    });
                    continue;
                }
                by_chunk.insert(chunk, jobs.len());
                CHUNK_JOBS.fetch_add(1, Ordering::Relaxed);
                jobs.push(Job {
                    key: item.key.clone(),
                    range: *range,
                    raw: false,
                    out: pieces,
                    coords,
                    run_len: item.run_len,
                    shared: Vec::new(),
                    ctx,
                    direct: item.out_box.as_ref().map(|_| (output.slice, *item)),
                    shard_box: None,
                });
            }
            None => absent.extend(pieces),
        }
    }
    Ok((jobs, absent))
}

/// When every item is one whole inner chunk landing as one box of the output, a job per box
/// with no pieces: the boxes are proved inside the output, pairwise disjoint and covering it,
/// box by box, instead of handing out every row. `None` if any item is not such a box.
fn box_jobs<'a>(
    located: &[(&'a ChunkItem, Option<ByteRange>)],
    output: UnsafeCellSlice<'a, u8>,
    output_len: usize,
    ctx: &'a JobContext,
) -> PyResult<Option<Vec<Job<'a>>>> {
    let Some((first, _)) = located.first() else {
        return Ok(None);
    };
    if located.iter().any(|(item, _)| item.out_box.is_none()) {
        return Ok(None);
    }
    let bad = |message: String| PyRuntimeError::new_err(message);
    let shape: Vec<u64> = first.array_shape.iter().map(|d| d.get()).collect();
    let mut boxes: Vec<(Vec<u64>, Vec<u64>)> = Vec::with_capacity(located.len());
    let mut total = 0u64;
    for (item, _) in located {
        let out_box = item.out_box.as_ref().expect("checked above");
        let end = out_box.end_exc();
        if item.array_shape != first.array_shape
            || end.len() != shape.len()
            || end.iter().zip(&shape).any(|(e, s)| e > s)
        {
            return Err(bad(format!("{}: output box {out_box} is outside {shape:?}", item.key)));
        }
        total += out_box.num_elements();
        boxes.push((out_box.start().to_vec(), end.to_vec()));
    }
    if usize::try_from(total).ok().and_then(|t| t.checked_mul(ctx.element_size)) != Some(output_len)
    {
        return Err(bad(format!(
            "the boxes hold {total} elements, the output {output_len} bytes"
        )));
    }
    // Disjoint, by a sweep along axis 0: only boxes still open there can overlap the next.
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_unstable_by_key(|&i| boxes[i].0[0]);
    let mut open: Vec<usize> = Vec::new();
    for &i in &order {
        open.retain(|&j| boxes[j].1[0] > boxes[i].0[0]);
        if let Some(&j) = open.iter().find(|&&j| {
            (0..shape.len()).all(|k| boxes[i].0[k] < boxes[j].1[k] && boxes[j].0[k] < boxes[i].1[k])
        }) {
            return Err(bad(format!(
                "{} and {} write overlapping output boxes",
                located[i].0.key, located[j].0.key
            )));
        }
        open.push(i);
    }
    // Disjoint, inside, and as many elements as the output: every byte is written exactly once.
    let mut jobs = Vec::with_capacity(located.len());
    order.sort_by_key(|&i| output_offset(located[i].0));
    if ctx.raw {
        let present = located.iter().filter(|(_, range)| range.is_some()).count();
        RAW_JOBS.fetch_add(present as u64, Ordering::Relaxed);
    }
    let mut whole = whole_shards(located, ctx);
    for i in order {
        let (item, range) = &located[i];
        if let Some(entry) = whole.get_mut(&item.key) {
            // The shard's first item stands for all of it; the rest are already covered.
            if let Some(shard_box) = entry.take() {
                SHARD_JOBS.fetch_add(1, Ordering::Relaxed);
                jobs.push(Job {
                    key: item.key.clone(),
                    range: ByteRange::FromStart(0, None),
                    raw: false,
                    out: Vec::new(),
                    coords: coords_of(item)?,
                    run_len: item.run_len,
                    shared: Vec::new(),
                    ctx,
                    direct: Some((output, *item)),
                    shard_box: Some(shard_box),
                });
            }
            continue;
        }
        match range {
            Some(range) => jobs.push(Job {
                key: item.key.clone(),
                range: *range,
                // Uncompressed: the read is the chunk's bytes, copied straight into the box.
                raw: ctx.raw,
                out: Vec::new(),
                coords: coords_of(item)?,
                run_len: item.run_len,
                shared: Vec::new(),
                ctx,
                direct: Some((output, *item)),
                shard_box: None,
            }),
            None => fill_box(output, item, ctx).map_py_err::<PyRuntimeError>()?,
        }
    }
    Ok(Some(jobs))
}

pub(crate) static SHARD_JOBS: AtomicU64 = AtomicU64::new(0);

/// The shards every one of whose inner chunks the call wants whole, as boxes that together
/// make the shard's own box of the output: each maps to that box. Such a shard is read once
/// and decoded by zarrs' sharding codec, not as one read and one decode per inner chunk.
fn whole_shards(
    located: &[(&ChunkItem, Option<ByteRange>)],
    ctx: &JobContext,
) -> HashMap<StoreKey, Option<ArraySubset>> {
    let mut found: HashMap<StoreKey, Option<ArraySubset>> = HashMap::new();
    if ctx.shard.depth() == 0 {
        return found;
    }
    let inner: Vec<u64> = ctx.decode_shape.iter().map(|d| d.get()).collect();
    let inner_elements: u64 = inner.iter().product();
    // Per shard: its output origin, the items seen, whether every one fits, and whether any
    // inner chunk is stored (an inner chunk never written is filled by the sharding codec; a
    // shard never written is filled here, with no read).
    let mut seen: HashMap<&StoreKey, (Vec<u64>, u64, bool, bool)> = HashMap::new();
    for (item, range) in located {
        let entry = seen.entry(&item.key);
        let fits = item.run_len == inner_elements
            && item.coords.as_deref() == Some(&[0][..])
            && item.out_box.as_ref().is_some_and(|b| b.shape() == inner.as_slice())
            && item.chunk_subset.shape() == inner.as_slice();
        let origin: Option<Vec<u64>> = item.out_box.as_ref().and_then(|b| {
            b.start()
                .iter()
                .zip(item.chunk_subset.start())
                .map(|(o, c)| o.checked_sub(*c))
                .collect()
        });
        let state = entry.or_insert_with(|| (origin.clone().unwrap_or_default(), 0, true, false));
        state.1 += 1;
        state.2 &= fits && origin.as_ref() == Some(&state.0);
        state.3 |= range.is_some();
    }
    for (key, (origin, count, fits, stored)) in seen {
        let Some((item, _)) = located.iter().find(|(i, _)| &i.key == key) else { continue };
        let shape: Vec<u64> = item.shape.iter().map(|d| d.get()).collect();
        // Shards that inner chunks tile exactly, and the call holds every one of them.
        let tiled = shape.len() == inner.len() && shape.iter().zip(&inner).all(|(s, i)| s % i == 0);
        let chunks: u64 = shape.iter().zip(&inner).map(|(s, i)| s / i).product();
        if fits && stored && tiled && count == chunks {
            found.insert(
                key.clone(),
                Some(ArraySubset::new_with_start_shape(origin, shape).expect("one per axis")),
            );
        }
    }
    // A shard job decodes on one thread: with fewer shards than decoders, the pool would idle
    // while one shard's inner chunks decode in turn. One job per inner chunk keeps it busy.
    if found.len() < ctx.decode_width {
        found.clear();
    }
    found
}

/// Copy one whole uncompressed inner chunk's bytes straight into its box of the output.
fn copy_into_box(
    bytes: &[u8],
    output: UnsafeCellSlice<'_, u8>,
    item: &ChunkItem,
    ctx: &JobContext,
) -> Result<(), String> {
    let out_box = item.out_box.as_ref().ok_or("a direct job needs an output box")?;
    let array_shape: Vec<u64> = item.array_shape.iter().map(|d| d.get()).collect();
    let mut view = unsafe {
        // SAFETY: as for `decode_into_box`: the box is this job's alone.
        ArrayBytesFixedDisjointView::new(output, ctx.element_size, &array_shape, out_box.clone())
            .map_err(|e| e.to_string())?
    };
    view.copy_from_slice(bytes).map_err(|e| e.to_string())
}

/// Write the fill value over one item's output box.
fn fill_box(output: UnsafeCellSlice<'_, u8>, item: &ChunkItem, ctx: &JobContext) -> Result<(), String> {
    let out_box = item.out_box.as_ref().ok_or("filling a box needs an output box")?;
    let array_shape: Vec<u64> = item.array_shape.iter().map(|d| d.get()).collect();
    let mut view = unsafe {
        // SAFETY: as for `decode_into_box`: the box is this job's alone.
        ArrayBytesFixedDisjointView::new(output, ctx.element_size, &array_shape, out_box.clone())
            .map_err(|e| e.to_string())?
    };
    view.fill(ctx.fill_value.as_ne_bytes()).map_err(|e| e.to_string())
}

pub(crate) static RAW_JOBS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CHUNK_JOBS: AtomicU64 = AtomicU64::new(0);

/// How many reads this chunk's rows become once consecutive ones are merged.
pub(crate) fn raw_runs(coords: &[u64], run_len: u64) -> usize {
    coord_runs(coords, run_len).count()
}

/// What one read costs beyond its bytes, in bytes: a seek, a request or a server round trip.
/// Between 174 and 354 KiB this keeps the plates' 366 KB inner chunks at the two reads they
/// were tuned to; 256 KiB is inside that and lets a 32 MiB uncompressed chunk be read as its rows.
const RAW_READ_COST: u64 = 256 << 10;

/// Whether reading an item's rows as their own byte ranges beats reading its whole chunk:
/// `reads` reads of the needed bytes against one read of the chunk.
fn raw_pays(coords: &[u64], run_len: u64, ctx: &JobContext) -> bool {
    let size = ctx.element_size as u64;
    let chunk = ctx.decode_shape.iter().map(|d| d.get()).fold(size, u64::saturating_mul);
    let needed = (coords.len() as u64).saturating_mul(run_len).saturating_mul(size);
    let extra_reads = (raw_runs(coords, run_len) as u64).saturating_sub(1);
    extra_reads.saturating_mul(RAW_READ_COST).saturating_add(needed) < chunk
}

/// One job per run of consecutive rows, each reading exactly its own bytes.
fn raw_row_jobs<'a>(
    item: &'a ChunkItem,
    range: ByteRange,
    pieces: Vec<&'a mut [u8]>,
    coords: &'a [u64],
    element_size: usize,
    ctx: &'a JobContext,
    jobs: &mut Vec<Job<'a>>,
) -> PyResult<()> {
    let ByteRange::FromStart(base, _) = range else {
        return Err(PyRuntimeError::new_err(format!(
            "{}: the raw path needs a FromStart range, got {range:?}",
            item.key
        )));
    };
    let row_bytes = usize::try_from(item.run_len)
        .ok()
        .and_then(|r| r.checked_mul(element_size))
        .ok_or_else(|| PyRuntimeError::new_err(format!("{}: row too large", item.key)))?;
    // One piece for the whole item, or one per row when scattered: take `span` bytes either way.
    let mut rest: std::collections::VecDeque<&'a mut [u8]> = pieces.into();
    for run in coord_runs(coords, item.run_len) {
        let span = row_bytes
            .checked_mul(run.len())
            .ok_or_else(|| PyRuntimeError::new_err(format!("{}: run too large", item.key)))?;
        let mut run_out = Vec::new();
        let mut need = span;
        while need > 0 {
            let Some(piece) = rest.pop_front() else {
                return Err(PyRuntimeError::new_err(format!(
                    "{}: the output pieces run out {need} bytes short of row run {run:?}",
                    item.key
                )));
            };
            if piece.len() > need {
                let (head, tail) = piece.split_at_mut(need);
                rest.push_front(tail);
                run_out.push(head);
                need = 0;
            } else {
                need -= piece.len();
                run_out.push(piece);
            }
        }
        let at = base
            .checked_add(coords[run.start] * element_size as u64)
            .ok_or_else(|| PyRuntimeError::new_err(format!("{}: offset overflow", item.key)))?;
        jobs.push(Job {
            key: item.key.clone(),
            range: ByteRange::FromStart(at, Some(span as u64)),
            raw: true,
            out: run_out,
            coords: &[],
            run_len: item.run_len,
            shared: Vec::new(),
            ctx,
            direct: None,
            shard_box: None,
        });
        RAW_JOBS.fetch_add(1, Ordering::Relaxed);
    }
    if !rest.is_empty() {
        return Err(PyRuntimeError::new_err(format!(
            "{}: {} output bytes left after {} rows",
            item.key,
            rest.iter().map(|p| p.len()).sum::<usize>(),
            coords.len()
        )));
    }
    Ok(())
}

/// Hands out each byte range of the output at most once: `cursor` only moves forward.
struct DisjointBytes<'a> {
    slice: UnsafeCellSlice<'a, u8>,
    len: usize,
    cursor: Cell<usize>,
    /// Bytes actually vended; `cursor` would count a skipped gap.
    covered: Cell<usize>,
}

impl<'a> DisjointBytes<'a> {
    fn new(slice: UnsafeCellSlice<'a, u8>, len: usize) -> Self {
        Self {
            slice,
            len,
            cursor: Cell::new(0),
            covered: Cell::new(0),
        }
    }

    fn covered(&self) -> usize {
        self.covered.get()
    }

    /// `None` if the range runs backwards into one already handed out, or past the buffer.
    #[allow(clippy::mut_from_ref)]
    fn take(&self, start: usize, len: usize) -> Option<&mut [u8]> {
        let end = start.checked_add(len)?;
        if start < self.cursor.get() || end > self.len {
            return None;
        }
        self.cursor.set(end);
        self.covered.set(self.covered.get() + len);
        // SAFETY: `start >= cursor` and `cursor` is the end of the last range handed out, so
        // this range overlaps none of them; `end <= len` keeps it inside the buffer.
        unsafe { self.slice.get_mut(start..end) }
    }
}

/// An absent chunk contributes only fill value, repeated.
fn fill(out: &mut [u8], fill_value: &FillValue, size: usize) -> Result<(), String> {
    let bytes = fill_value.as_ne_bytes();
    if bytes.len() != size {
        return Err("the fill value is not one element wide".to_string());
    }
    for slot in out.chunks_exact_mut(size) {
        slot.copy_from_slice(bytes);
    }
    Ok(())
}

fn coords_of(item: &ChunkItem) -> PyResult<&Arc<[u64]>> {
    item.coords
        .as_ref()
        .ok_or("this path requires chunk-unit items, which carry coordinates")
        .map_py_err::<PyRuntimeError>()
}

/// Where an item's output starts, as a flat element offset. Orders jobs only.
fn output_offset(item: &ChunkItem) -> u64 {
    if let Some(offsets) = &item.out_offsets {
        return offsets.iter().copied().min().unwrap_or(u64::MAX);
    }
    let shape = bytemuck::must_cast_slice::<_, u64>(&item.array_shape);
    ravel_indices(item.subset.start(), shape).unwrap_or(u64::MAX)
}

pub(crate) static INDEX_CALL_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDEX_ARRAY_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);

/// The cores this process may use, looked up once: on Linux each lookup reads the cgroup
/// quota files, which every read call would otherwise pay.
fn default_pool_size() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get))
}

/// Reads kept in flight however few the cores; an idle reader is a parked thread.
const READ_FLOOR: usize = 64;

/// Default `(read, decode)` widths: decoders get every core up to 16 and half of them past that.
fn default_widths(cores: usize) -> (usize, usize) {
    (cores.max(READ_FLOOR), if cores <= 16 { cores } else { cores / 2 })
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
                .map_err(|e| PyRuntimeError::new_err(format!("could not create the {name} pool: {e}")))?;
            threads.push(handle.thread().clone());
        }
        // Workers park until a task names them, which needs every handle first.
        let _ = shared.threads.set(threads);
        Ok(Self { shared, width })
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    fn send(&self, task: QueueTask) {
        let wake = {
            let mut state = self.shared.state.lock().expect("pool queue poisoned");
            state.tasks.push_back(task);
            let wake = if state.tasks.len() > state.waking { state.idle.pop() } else { None };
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
    wg: crossbeam_utils::sync::WaitGroup,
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
                let mut slot = b.panic.lock().expect("panic slot poisoned");
                if slot.is_none() {
                    *slot = Some(p);
                }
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
    let b = Batch { wg: root.clone(), panic: panic.clone() };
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
    let cpu = match DECODE_POOL.get() {
        Some(p) => p.clone(),
        None => {
            let built = Arc::new(QueuePool::new(config.decode_workers, "decode")?);
            DECODE_POOL.get_or_init(|| built).clone()
        }
    };
    let io = match READ_POOL.get() {
        Some(p) => p.clone(),
        None => {
            let built = Arc::new(QueuePool::new(config.read_workers, "read")?);
            READ_POOL.get_or_init(|| built).clone()
        }
    };
    Ok((io, cpu))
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
        py.import("warnings")?.call_method1("warn", (message,))?;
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
            read_ahead_bytes: read_ahead_bytes.filter(|n| *n > 0).unwrap_or(READ_AHEAD_BYTES),
            strict,
        }
    }
}

/// One read: an innermost chunk, or on the raw path one run of rows inside it.
struct Job<'a> {
    key: StoreKey,
    range: ByteRange,
    /// The read is the output bytes: no decode, no gather.
    raw: bool,
    out: Vec<&'a mut [u8]>,
    coords: &'a [u64],
    run_len: u64,
    /// Further items gathered from the same decoded chunk.
    shared: Vec<Part<'a>>,
    ctx: &'a JobContext,
    /// The whole output and the box this job's chunk fills in it, when it fills one.
    direct: Option<(UnsafeCellSlice<'a, u8>, &'a ChunkItem)>,
    /// The output box of a whole shard read in one piece and decoded by the full chain.
    shard_box: Option<ArraySubset>,
}

struct Part<'a> {
    out: Vec<&'a mut [u8]>,
    coords: &'a [u64],
    run_len: u64,
}

/// Keep the first failure; later ones are usually consequences of it.
fn record(failure: &Mutex<Option<String>>, message: String) {
    let mut slot = failure.lock().expect("failure slot poisoned");
    if slot.is_none() {
        *slot = Some(message);
    }
}

// Per-worker decode scratch, reused so a decode does not pay an mmap and page faults.
thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One chunk: one store read, then its decode handed to the decode pool.
fn read_one<'env>(
    job: Job<'env>,
    dec: &'env QueuePool,
    b: &Batch,
    failure: &'env Mutex<Option<String>>,
    ctx: &'env JobContext,
) {
    let held = ctx.read_ahead.acquire(expected_bytes(&job, ctx));
    match ctx.store.get_partial(&job.key, job.range) {
        Ok(bytes) => spawn_decode(dec, b, job, bytes, held, failure),
        Err(e) => {
            ctx.read_ahead.release(held);
            record(failure, format!("read {} failed: {e}", job.key));
        }
    }
}

/// What a read will hold until decoded: its byte range, or the decoded size when the range is
/// a whole unsharded chunk of unknown encoded length.
fn expected_bytes(job: &Job<'_>, ctx: &JobContext) -> usize {
    if let Some(shard_box) = &job.shard_box {
        return usize::try_from(shard_box.num_elements())
            .unwrap_or(usize::MAX)
            .saturating_mul(ctx.element_size);
    }
    match job.range {
        ByteRange::FromStart(_, Some(len)) => usize::try_from(len).unwrap_or(usize::MAX),
        _ => ctx
            .decode_shape
            .iter()
            .map(|d| usize::try_from(d.get()).unwrap_or(usize::MAX))
            .fold(ctx.element_size, usize::saturating_mul),
    }
}

/// One chunk's decode, on the decode pool.
fn spawn_decode<'env>(
    dec: &QueuePool,
    b: &Batch,
    mut job: Job<'env>,
    bytes: MaybeBytes,
    held: usize,
    failure: &'env Mutex<Option<String>>,
) {
    // Raw jobs too: a reader that copies inline stops issuing reads.
    // SAFETY: the job and `failure` borrow from the caller of `batch`, which outlives it.
    unsafe {
        b.spawn(dec, move || {
            SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let ctx = job.ctx;
                let result = decode_one(&mut job, bytes, &mut scratch);
                ctx.read_ahead.release(held);
                if let Err(e) = result {
                    record(failure, e);
                }
            });
        });
    }
}

/// Decode one innermost chunk into scratch, then gather the wanted elements into `out`.
fn decode_one(job: &mut Job<'_>, bytes: MaybeBytes, scratch: &mut Vec<u8>) -> Result<(), String> {
    let ctx = job.ctx;
    let size = ctx.element_size;
    if let (Some(shard_box), Some((output, item))) = (job.shard_box.clone(), job.direct) {
        let bytes = bytes.ok_or_else(|| format!("{} vanished between index and read", job.key))?;
        let array_shape: Vec<u64> = item.array_shape.iter().map(|d| d.get()).collect();
        // SAFETY: `box_jobs` proved the inner boxes disjoint, and this job owns all of them.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(output, ctx.element_size, &array_shape, shard_box)
                .map_err(|e| e.to_string())?
        };
        return ctx
            .full_chain
            .decode_into(
                CowBytes::Borrowed(&bytes).into(),
                &item.shape,
                &mut ArrayBytesTarget::Fixed(view),
                &ctx.codec_options,
                ctx.resources.compute(),
            )
            .map_err(|e| format!("{}: {e}", job.key));
    }
    let Some(bytes) = bytes else {
        if let (Some((output, item)), true) = (job.direct, job.out.is_empty()) {
            if ctx.may_be_absent {
                return fill_box(output, item, ctx);
            }
            return Err(format!("{} vanished between index and read", job.key));
        }
        if ctx.may_be_absent {
            let parts = job.shared.iter_mut().flat_map(|p| p.out.iter_mut());
            for piece in job.out.iter_mut().chain(parts) {
                fill(piece, &ctx.fill_value, size)?;
            }
            return Ok(());
        }
        return Err(format!("{} vanished between index and read", job.key));
    };

    if let (true, Some((output, item))) = (job.raw, job.direct) {
        return copy_into_box(&bytes, output, item, ctx);
    }
    if job.raw {
        let want: usize = job.out.iter().map(|p| p.len()).sum();
        if bytes.len() != want {
            return Err(format!(
                "{}: read {} bytes for an output of {want}",
                job.key,
                bytes.len(),
            ));
        }
        let mut at = 0;
        for piece in job.out.iter_mut() {
            piece.copy_from_slice(&bytes[at..at + piece.len()]);
            at += piece.len();
        }
        return Ok(());
    }

    let shape = ctx.decode_shape.as_slice();
    let elements: u64 = shape.iter().map(|s| s.get()).product();
    let needed = usize::try_from(elements).map_err(|e| e.to_string())? * size;

    // The item is the whole decode unit, landing as one box of the output: decode into it.
    if let (Some((output, item)), true) = (job.direct, job.shared.is_empty()) {
        // The pieces name exactly the box's bytes; drop them so nothing else refers to those.
        job.out.clear();
        return decode_into_box(&bytes, output, item, ctx);
    }
    // The item wants the whole decode unit: decode straight into the output.
    let whole_unit = job.shared.is_empty()
        && job.out.len() == 1
        && job.out[0].len() == needed
        && job.coords.first() == Some(&0)
        && job.coords.len() as u64 * job.run_len == elements
        && coord_runs(job.coords, job.run_len).nth(1).is_none();
    let shape_u64: Vec<u64> = shape.iter().map(|s| s.get()).collect();
    let whole = ArraySubset::new_with_shape(shape_u64.clone());
    if whole_unit {
        let target = UnsafeCellSlice::new(&mut job.out[0][..]);
        // SAFETY: `DisjointBytes` vended that piece to this job alone.
        return unsafe { decode_into(&bytes, target, &shape_u64, whole, ctx) };
    }
    // Grow only: `decode_into` overwrites it.
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }
    let scratch = &mut scratch[..needed];

    // SAFETY: `scratch` is this thread's own.
    unsafe { decode_into(&bytes, UnsafeCellSlice::new(&mut scratch[..]), &shape_u64, whole, ctx)? };
    gather_part(scratch, &mut job.out, job.coords, job.run_len, size)
        .map_err(|e| format!("{}: {e}", job.key))?;
    for part in &mut job.shared {
        gather_part(scratch, &mut part.out, part.coords, part.run_len, size)
            .map_err(|e| format!("{}: {e}", job.key))?;
    }
    Ok(())
}

/// Decode one whole inner chunk straight into its box of the output.
fn decode_into_box(
    bytes: &[u8],
    output: UnsafeCellSlice<'_, u8>,
    item: &ChunkItem,
    ctx: &JobContext,
) -> Result<(), String> {
    let out_box = item.out_box.clone().ok_or("a direct job needs an output box")?;
    let array_shape: Vec<u64> = item.array_shape.iter().map(|d| d.get()).collect();
    // SAFETY: the box is this job's alone: either `DisjointBytes` vended every byte of it to
    // this job, which dropped those pieces first, or `box_jobs` proved the boxes disjoint.
    unsafe { decode_into(bytes, output, &array_shape, out_box, ctx) }
}

/// Decode one inner chunk into `subset` of an array of `array_shape` over `target`.
///
/// # Safety
/// Nothing else may read or write the bytes of `subset` in `target` while this runs.
unsafe fn decode_into(
    bytes: &[u8],
    target: UnsafeCellSlice<'_, u8>,
    array_shape: &[u64],
    subset: ArraySubset,
    ctx: &JobContext,
) -> Result<(), String> {
    // SAFETY: passed on from the caller.
    let view = unsafe {
        ArrayBytesFixedDisjointView::new(target, ctx.element_size, array_shape, subset)
            .map_err(|e| e.to_string())?
    };
    ctx.shard
        .inner_chain
        .decode_into(
            CowBytes::Borrowed(bytes).into(),
            &ctx.decode_shape,
            &mut ArrayBytesTarget::Fixed(view),
            &ctx.codec_options,
            ctx.resources.compute(),
        )
        .map_err(|e| e.to_string())
}

/// Gather what one item wants out of a decoded chunk into its output pieces.
fn gather_part(
    scratch: &[u8],
    out: &mut [&mut [u8]],
    coords: &[u64],
    run_len: u64,
    size: usize,
) -> Result<(), String> {
    if let [piece] = out {
        gather(scratch, coords, run_len, piece, size)
    } else {
        gather_pieces(scratch, coords, run_len, out, size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_pieces_vend_a_box_one_run_at_a_time() {
        let item = |subset: &[std::ops::Range<u64>], array: &[u64]| ChunkItem {
            key: StoreKey::new("c/0".to_string()).expect("a key"),
            chunk_subset: ArraySubset::new_with_ranges(subset),
            subset: ArraySubset::new_with_ranges(subset),
            shape: to_nonzero(array),
            num_elements: array.iter().product(),
            array_shape: to_nonzero(array),
            coords: None,
            run_len: 1,
            claimed_inner: (0, 0),
            out_offsets: None,
            out_box: None,
        };
        let strided = item(&[0..2, 0..5, 0..5], &[6, 10, 10]);
        let pieces = output_pieces(&strided, 8).expect("a strided box");
        assert_eq!(pieces.len(), 10, "one piece per run of the last axis");
        assert_eq!(pieces[1], (10 * 8, 5 * 8));
        let whole = item(&[0..2, 0..10, 0..10], &[6, 10, 10]);
        assert_eq!(output_pieces(&whole, 8).expect("whole"), vec![(0, 200 * 8)]);
    }

    fn to_nonzero(dims: &[u64]) -> Vec<NonZeroU64> {
        dims.iter()
            .map(|d| NonZeroU64::new(*d).expect("non-zero"))
            .collect()
    }

    #[test]
    fn bytes_are_vended_once_and_forwards() {
        let mut buffer = vec![0u8; 16];
        let slice = UnsafeCellSlice::new(buffer.as_mut_slice());
        let bytes = DisjointBytes::new(slice, 16);

        let first = bytes.take(0, 4).expect("in bounds");
        let second = bytes.take(4, 4).expect("adjacent, not overlapping");
        // Two live `&mut` into one buffer, which is the point: they cannot alias.
        first[0] = 1;
        second[0] = 2;

        assert!(bytes.take(4, 4).is_none(), "a range already handed out");
        assert!(
            bytes.take(0, 2).is_none(),
            "backwards into one already handed out"
        );
        assert!(bytes.take(8, 9).is_none(), "past the end of the buffer");
        assert!(bytes.take(usize::MAX, 1).is_none(), "start + len overflows");
        // Vending over a gap is allowed but the gap is not covered.
        assert!(bytes.take(12, 4).is_some(), "forwards over a gap");
        assert_eq!(
            bytes.covered(),
            12,
            "4 + 4 + 4 vended; the 4-byte hole at 8..12 is not covered"
        );

        assert_eq!(buffer[0], 1);
        assert_eq!(buffer[4], 2);
    }

    /// A batch returns only after every task, including ones queued by other tasks on the
    /// other pool, and a panic comes back to the caller without costing a pool a thread.
    #[test]
    fn batch_waits_for_nested_tasks_and_survives_a_panic() {
        let (reads, decodes) = (QueuePool::new(4, "t-read").unwrap(), QueuePool::new(2, "t-dec").unwrap());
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
        assert!(out.chunks(10).enumerate().all(|(i, c)| c.iter().all(|&x| x == i as u64 + 1)));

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
        assert!(ran.iter().all(|&r| r), "both decode workers are still there");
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
            rx.recv_timeout(std::time::Duration::from_millis(100)).is_err(),
            "6 more bytes do not fit beside 6 of 10"
        );
        ahead.release(6);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(6));
        waiter.join().unwrap();
        ahead.release(6);
        assert_eq!(ahead.acquire(25), 10, "an oversized chunk holds the whole budget");
        ahead.release(10);
    }

    #[test]
    fn a_light_load_stays_on_one_worker_and_a_burst_wakes_them_all() {
        let pool = QueuePool::new(32, "test").expect("a pool");
        // 32 tasks that each wait for all 32: only done if every worker runs.
        let barrier = std::sync::Barrier::new(32);
        batch(|b| {
            for _ in 0..32 {
                unsafe { b.spawn(&pool, || { barrier.wait(); }) };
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
                    names.lock().unwrap().insert(std::thread::current().name().map(str::to_owned));
                });
            });
        }
        assert!(names.lock().unwrap().len() <= 4, "{:?}", names.lock().unwrap());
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
                (
                    Some(io.width()),
                    Some(cpu.width())
                ),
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
