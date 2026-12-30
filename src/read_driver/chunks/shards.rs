//! Fetch a shard once when fully covered, otherwise read its index and
//! coalesce just the selected inner chunks. Both paths share the same consumers.
use super::super::{ReadBlock, ReadSource, run_on_worker};
use super::{ChunkReader, ChunkShape, ComputeResources, Destination, ReadSession, Result, WHOLE};
use futures::{TryStreamExt, stream};
use rayon::prelude::*;
use zarrs::array::{
    ArrayToBytesCodecTraits, ChunkGridTraits,
    chunk_grid::RegularBoundedChunkGrid,
    codec::array_to_bytes::sharding::{DecodedShardIndex, ShardingCodecBound},
};
use zarrs::filesystem::{FilesystemReadHandle, FilesystemReader};
use zarrs::storage::{StoreKey, byte_range::ByteRange};

use std::ops::Range;
use std::sync::Arc;

pub(super) type IndexCache =
    quick_cache::sync::Cache<(StoreKey, ChunkShape), Arc<DecodedShardIndex>>;

pub(super) fn sharding_codec(codec: &super::CodecChainBound) -> Option<&ShardingCodecBound> {
    if !codec.array_to_array_codecs().is_empty() || !codec.bytes_to_bytes_codecs().is_empty() {
        return None;
    }
    codec.array_to_bytes_codec().as_any().downcast_ref()
}

impl Group {
    pub(super) async fn read_shard<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        shape: ChunkShape,
        selection: Destination<'env>,
        shard: &ShardingCodecBound,
        raw: bool,
    ) -> Result<()> {
        let grid = RegularBoundedChunkGrid::new(
            bytemuck::must_cast_slice::<_, u64>(&shape).to_vec(),
            self.shape.clone(),
        )?;
        let split = || selection.split_by_subchunk(&grid, &self.shape);
        let partial = session.source.supports_get_partial();
        let direct = raw && session.read_into_storage().is_some();
        // A contiguous source tile spans every trailing dimension after
        // its first non-singleton axis, regardless of the output layout.
        let contiguous_tiles = direct
            && self
                .shape
                .iter()
                .zip(&shape)
                .skip_while(|(n, _)| n.get() == 1)
                .skip(1)
                .all(|(n, extent)| n == extent);
        // Delay expansion until the first fetch confirms the shard exists.
        // Batches and vectors can require grouping to establish coverage.
        let mut planned = None;
        let whole = if !partial {
            true
        } else if let Some(whole) = selection.whole_shard_for_slice(contiguous_tiles) {
            whole
        } else {
            let inner = split()?;
            if inner.is_empty() {
                return Ok(());
            }
            let local_raw = raw && matches!(session.source, ReadSource::Sync(..));
            let whole = inner.len() as u64 == grid.grid_shape().iter().product::<u64>()
                && !(contiguous_tiles && inner.values().all(Destination::slices_only))
                && inner.values().all(|unit| unit.needs_full_chunk(local_raw));
            planned = Some(inner);
            whole
        };
        // A whole read also supplies the index. On subsequent local reads,
        // cached offsets let the readers fetch inner chunks concurrently.
        let cacheable = !whole || (partial && session.parallel_reads());
        // Acquire the load slot before reserving any I/O budget. Dropping
        // the guard on cancellation, a missing shard or an error permits retry.
        let (key, shape, cached, guard) =
            if let Some(cache) = self.reader.indexes.as_ref().filter(|_| cacheable) {
                let id = (key, shape);
                match cache.get_value_or_guard_async(&id).await {
                    Ok(hit) => (id.0, id.1, Some(hit), None),
                    Err(guard) => (id.0, id.1, None, Some(guard)),
                }
            } else {
                (key, shape, None, None)
            };
        let mut loaded = None;
        let (index, whole_block) = if let Some(entry) = cached.as_deref() {
            (entry, None)
        } else {
            let index_range = shard.index_byte_range(&shape)?;
            let request = if whole { WHOLE } else { index_range };
            let estimate = super::chunk_byte_len(&shape, self.reader.element_size()?)?;
            let Some(block) = session.fetch_range(&key, request, estimate).await? else {
                drop(guard); // Never hold a pending load across a consumer callback.
                return run_on_worker(session.decode, move || {
                    selection.consume_decoded_chunk(None)
                })
                .await;
            };
            let options = self.reader.options;
            let resources = self.compute.clone();
            let shard = shard.clone();
            let (index, whole_block) = run_on_worker(session.decode, move || {
                // Keep the reservation with the backing allocation until decoding finishes.
                let bytes = if whole {
                    let range = index_range
                        .checked_range_usize(block.bytes.len())
                        .ok_or("truncated shard")?;
                    &block.bytes[range]
                } else {
                    &block.bytes[..]
                };
                let index =
                    shard.decode_index_bytes(&shape, bytes, block.size, &options, &resources)?;
                Ok((index, whole.then_some(block)))
            })
            .await?;
            (&*loaded.insert(index), whole_block)
        };
        let inner = match planned {
            Some(inner) => inner,
            None => split()?,
        };
        let local = matches!(session.source, ReadSource::Sync(..));
        let encoded_size = self.reader.codec.encoded_representation(&self.shape)?;
        let mut split_slices = Vec::new();
        let mut present = Vec::new();
        let mut missing = Vec::new();
        for (coord, unit) in inner {
            let Some(bounds) = index.subchunk_range(&coord, encoded_size)? else {
                missing.push(unit);
                continue;
            };
            if raw && whole_block.is_none() && (local || unit.slices_only()) {
                if direct
                    && unit.should_split_slice_at_gaps(
                        self.reader.effective_raw_gap(session.coalescing.0),
                    )
                {
                    split_slices.push((bounds.start, unit));
                    continue;
                }
                for part in unit.raw_read_windows(local) {
                    let (window, dest) = part?;
                    if window.end > bounds.end - bounds.start {
                        return Err("raw window outside inner chunk".into());
                    }
                    present.push((bounds.start + window.start..bounds.start + window.end, dest));
                }
            } else {
                present.push((bounds, unit));
            }
        }
        if let (Some(guard), Some(index)) = (guard, loaded) {
            let _ = guard.insert(Arc::new(index));
        }
        if !missing.is_empty() {
            run_on_worker(session.decode, move || {
                missing
                    .into_iter()
                    .try_for_each(|u| u.consume_decoded_chunk(None))
            })
            .await?;
        }
        if let Some(block) = whole_block {
            return run_on_worker(session.decode, move || {
                self.decode_subchunks(&block, 0, present, raw)
            })
            .await;
        }
        if !split_slices.is_empty() {
            session
                .read_slice_runs(key.clone(), None, split_slices)
                .await?;
        }
        self.read_coalesced_ranges(session, key, present, None, raw)
            .await
    }
}

impl<'s, 'env> ReadSession<'s, 'env> {
    pub(super) async fn read_slice_runs(
        self,
        key: StoreKey,
        size: Option<u64>,
        chunk_slices: Vec<(u64, Destination<'env>)>,
    ) -> Result<()> {
        let (store, scope) = self.read_into_storage().ok_or("missing direct reader")?;
        // Wide slices go straight into the result. No encoded buffer or per-row plan.
        let bytes = chunk_slices.iter().map(|(_, d)| d.selected_bytes()).sum();
        let permit = self.budget.reserve_bytes(bytes).await;
        run_on_worker(scope, move || {
            let _permit = permit;
            let Some(file) = store.open_read(&key)? else {
                if size.is_none() {
                    return Err("shard vanished during read".into());
                }
                return chunk_slices
                    .into_iter()
                    .try_for_each(|(_, d)| d.consume_decoded_chunk(None));
            };
            if size.is_some_and(|s| s != file.size()) {
                return Err("unexpected raw chunk size".into());
            }
            chunk_slices
                .into_par_iter()
                .try_for_each(|(offset, d)| d.read_runs_into(file.as_ref(), offset))
        })
        .await
    }

    pub(super) fn read_into_storage(
        self,
    ) -> Option<(&'env FilesystemReader, &'s rayon::Scope<'env>)> {
        let ReadSource::Sync(_, scope, Some(reader)) = self.source else {
            return None;
        };
        Some((reader, scope))
    }
}

// Bound worker scratch before constructing the filesystem's iovecs.
// Contiguous destinations can use the full 1,024 entries in one call.
const OUTPUT_BATCH: usize = 1024;

impl Read<Destination<'_>> {
    fn read_into_output(&mut self, file: &FilesystemReadHandle) -> Result<()> {
        // A hole also consumes an iovec, except at the start of a call.
        // Count only enough full calls to justify staging this many bytes.
        const BYTES_PER_CALL: u64 = 512 << 10;
        let len = self.range.end - self.range.start;
        let mut needed = len.div_ceil(BYTES_PER_CALL).max(1);
        let mut end = self.range.start;
        let mut slots = 0;
        let single = self.parts.len() == 1;
        'probe: for (range, dest) in &mut self.parts {
            if single && dest.slices_only() {
                break;
            }
            for (relative, piece) in dest.direct_view()?.spans()? {
                let start = range.start + relative;
                slots += 1 + usize::from(start != end);
                if slots > OUTPUT_BATCH {
                    needed -= 1;
                    if needed == 0 {
                        break 'probe;
                    }
                    slots = 1;
                }
                end = start + piece.len() as u64;
            }
        }
        if needed == 0 {
            return self.read_buffered(file);
        }
        for parts in self.parts.chunks_mut(OUTPUT_BATCH) {
            let mut views = Vec::with_capacity(parts.len());
            for (range, dest) in parts {
                views.push((range, dest.direct_view()?));
            }
            let capacity = match views.as_slice() {
                [(_, view)] => view.span_count_hint().min(OUTPUT_BATCH),
                _ => views.len(),
            };
            let mut buffers = Vec::with_capacity(capacity);
            let mut gaps = Vec::with_capacity(capacity);
            let mut offset = 0;
            let mut end = 0;
            for (range, view) in &mut views {
                for (relative, piece) in view.spans()? {
                    let start = range.start + relative;
                    if buffers.is_empty() {
                        offset = start;
                        end = start;
                    }
                    gaps.push(usize::try_from(start - end).map_err(|_| "gap too large")?);
                    end = start + piece.len() as u64;
                    buffers.push(piece);
                    if buffers.len() == OUTPUT_BATCH {
                        file.read_exact_vectored_at(offset, &mut buffers, &gaps)?;
                        buffers.clear();
                        gaps.clear();
                    }
                }
                if end != range.end {
                    return Err("unexpected direct read length".into());
                }
            }
            if !buffers.is_empty() {
                file.read_exact_vectored_at(offset, &mut buffers, &gaps)?;
            }
        }
        Ok(())
    }

    fn read_buffered(&mut self, file: &FilesystemReadHandle) -> Result<()> {
        // Keep the same handle, byte reservation and worker. Only this read
        // needs a buffer. Its output spans can be replayed in bounded space.
        let len =
            usize::try_from(self.range.end - self.range.start).map_err(|_| "read too large")?;
        let mut scratch = Vec::<u8>::with_capacity(len);
        let bytes = &mut scratch.spare_capacity_mut()[..len];
        file.read_exact_vectored_at(self.range.start, &mut [bytes], &[])?;
        for (range, dest) in &mut self.parts {
            let start = (range.start - self.range.start) as usize;
            let end = (range.end - self.range.start) as usize;
            let src = bytes.get(start..end).ok_or("invalid read range")?;
            for (offset, piece) in dest.direct_view()?.spans()? {
                let from = offset as usize;
                piece.copy_from_slice(
                    src.get(from..from + piece.len())
                        .ok_or("invalid output span")?,
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Group {
    pub(super) reader: ChunkReader,
    pub(super) shape: ChunkShape,
    pub(super) compute: ComputeResources,
}
impl Group {
    pub(super) async fn read_coalesced_ranges<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        present: Vec<(Range<u64>, Destination<'env>)>,
        raw_object_size: Option<u64>,
        raw: bool,
    ) -> Result<()> {
        // A shard may already be complete after wide reads and missing fills.
        if present.is_empty() {
            return Ok(());
        }
        let gap = self.reader.effective_raw_gap(session.coalescing.0);
        let indexed = present.iter().any(|(_, dest)| dest.stride().is_some());
        if raw
            && (indexed
                || present
                    .iter()
                    .any(|(_, dest)| dest.should_split_slice_at_gaps(gap)))
        {
            use itertools::{Either, Itertools};

            // Share the planning allowance across active keys. Sorting is
            // bounded too, unlike collecting the entire iterator up front.
            let capacity = if indexed && present.iter().all(|(_, d)| d.stride().is_some()) {
                (session.driver.ahead
                    / session.max_in_flight()
                    / size_of::<(Range<u64>, Destination<'_>)>())
                .max(session.max_in_flight())
            } else {
                session.max_in_flight()
            };
            if let [(window, dest)] = present.as_slice()
                && let Some(stride) = dest.stride()
                && dest.ordered_rows()
            {
                let mut runs = dest.sparse_windows(window.start, stride, session.driver.ahead);
                let (gap, limit) = session.coalescing;
                loop {
                    // Limit logical runs before merging. All windows are partial
                    // and mapping positions are consecutive in file order.
                    let reads: Vec<_> = ordered_batch(
                        &mut runs,
                        capacity,
                        self.reader.effective_raw_gap(gap),
                        limit,
                    )
                    .map(|(range, rows)| Read {
                        range: range.clone(),
                        parts: dest.bind_rows(range, rows, stride),
                    })
                    .collect();
                    if reads.is_empty() {
                        return Ok(());
                    }
                    self.clone()
                        .dispatch(session, key.clone(), reads, raw_object_size, true)
                        .await?;
                }
            }
            let streams = present.iter().map(|(range, dest)| {
                dest.explicit_windows(range.clone(), session.driver.ahead, gap)
            });
            // Merge ordered streams before batching so revisits can share a read.
            // Unordered vectors are sorted within each bounded batch.
            let mut rows = if present
                .iter()
                .any(|(_, d)| d.stride().is_some() && !d.ordered_rows())
            {
                Either::Left(streams.flatten())
            } else {
                Either::Right(streams.kmerge_by(|a, b| {
                    a.as_ref().map_or(0, |(r, _)| r.start) < b.as_ref().map_or(0, |(r, _)| r.start)
                }))
            };
            loop {
                let batch = rows.by_ref().take(capacity).collect::<Result<Vec<_>>>()?;
                if batch.is_empty() {
                    return Ok(());
                }
                self.clone()
                    .read_batch(session, key.clone(), batch, raw_object_size, raw)
                    .await?;
            }
        }
        self.read_batch(session, key, present, raw_object_size, raw)
            .await
    }

    async fn read_batch<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        present: Vec<(Range<u64>, Destination<'env>)>,
        raw_object_size: Option<u64>,
        raw: bool,
    ) -> Result<()> {
        let (gap, limit) = session.coalescing;
        let partial = if raw && let Some(max_gap) = self.reader.partial_raw_gap {
            let len = super::chunk_byte_len(&self.shape, self.reader.element_size()?)?;
            Some((len as u64, max_gap))
        } else {
            None
        };
        let reads = coalesce_byte_ranges(present, gap, limit, partial);
        self.dispatch(session, key, reads, raw_object_size, raw)
            .await
    }

    async fn dispatch<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        mut reads: Vec<Read<Destination<'env>>>,
        raw_object_size: Option<u64>,
        raw: bool,
    ) -> Result<()> {
        if raw
            && let Some((store, scope)) = session.read_into_storage()
            && let Some(bytes) = reads.iter().try_fold(0usize, |n, read| {
                n.checked_add(usize::try_from(read.range.end - read.range.start).ok()?)
            })
            && bytes <= session.driver.ahead
            && reads.iter().all(|read| {
                read.parts.iter().all(|(_, d)| d.can_read_directly())
                    && read.parts.windows(2).all(|p| p[0].0.end <= p[1].0.start)
            })
        {
            let reads_per_group = reads.len().div_ceil(session.driver.readers).max(1);
            let permit = session.budget.reserve_bytes(bytes).await;
            return run_on_worker(scope, move || {
                let _permit = permit;
                // All ranges in this group use one key and one positioned-read handle.
                let Some(file) = store.open_read(&key)? else {
                    if raw_object_size.is_none() {
                        return Err("shard vanished during read".into());
                    }
                    // Keep the fill work on the same bounded readers as present ranges.
                    return reads
                        .into_par_iter()
                        .with_min_len(reads_per_group)
                        .flat_map_iter(|read| read.parts)
                        .try_for_each(|(_, unit)| unit.consume_decoded_chunk(None));
                };
                if raw_object_size.is_some_and(|size| size != file.size()) {
                    return Err("unexpected raw chunk size".into());
                }
                // Keep neighbouring file offsets together on each blocking reader.
                reads.par_chunks_mut(reads_per_group).try_for_each(|work| {
                    work.iter_mut()
                        .try_for_each(|read| read.read_into_output(file.as_ref()))
                })
            })
            .await;
        }
        let reads = interleave_reads(reads, session.driver.readers);
        let group = Arc::new(self);
        stream::iter(reads.map(Ok))
            .try_for_each_concurrent(session.max_in_flight(), |read| {
                let request = ByteRange::new(read.range.clone());
                let key = &key;
                let group = Arc::clone(&group);
                session.read_and_consume(key, request, 0, raw, move |block| {
                    let start = read.range.start;
                    let parts = read.parts;
                    let Some(block) = block else {
                        if raw_object_size.is_none() {
                            return Err("shard vanished during read".into());
                        }
                        return parts
                            .into_iter()
                            .try_for_each(|(_, unit)| unit.consume_decoded_chunk(None));
                    };
                    if let Some(size) = raw_object_size
                        && block.size.is_some_and(|n| n != size)
                    {
                        return Err("unexpected raw chunk size".into());
                    }
                    group.decode_subchunks(&block, start, parts, raw)
                })
            })
            .await
    }
    fn decode_subchunks(
        &self,
        block: &ReadBlock<'_>,
        start: u64,
        chunk_slices: Vec<(Range<u64>, Destination<'_>)>,
        raw: bool,
    ) -> Result<()> {
        let resources = ComputeResources::new(
            (self.compute.compute_target() / chunk_slices.len().max(1)).max(1),
        );
        chunk_slices.into_par_iter().try_for_each(|(range, unit)| {
            // The index validated these ranges before grouping. Each read
            // covers its members and fetch verifies the exact returned length.
            let bounds = usize::try_from(range.start - start).map_err(|_| "invalid offset")?
                ..usize::try_from(range.end - start).map_err(|_| "invalid end")?;
            if raw {
                return self.reader.consume_raw(unit, &block.bytes[bounds]);
            }
            let bytes = block.bytes.slice(bounds);
            self.reader
                .decode_chunk(&self.shape, unit, bytes, &resources)
        })
    }
}

// Visit the first read of each contiguous run, then the second, and so on.
// Keep coalescing in file order and leave each read's destinations intact.
fn interleave_reads<T>(reads: Vec<T>, workers: usize) -> impl Iterator<Item = T> {
    let n = reads.len();
    if n <= workers || workers == 1 {
        return itertools::Either::Left(reads.into_iter());
    }
    let run = n.div_ceil(workers);
    let mut slots: Vec<_> = reads.into_iter().map(Some).collect();
    let order = (0..run).flat_map(move |i| (i..n).step_by(run));
    itertools::Either::Right(order.filter_map(move |i| slots[i].take()))
}

// Keep each consumer with its validated range. Neither store needs a
// separate table mapping groups back to the original request order.
struct Read<S> {
    range: Range<u64>,
    parts: Vec<(Range<u64>, S)>,
}
fn coalesce_byte_ranges<S>(
    mut parts: Vec<(Range<u64>, S)>,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
) -> Vec<Read<S>> {
    parts.sort_by_key(|(r, _)| r.start);
    coalesce_ordered(
        parts.into_iter(),
        gap,
        limit,
        partial,
        |units: &mut Vec<_>, range, part| units.push((range, part)),
    )
    .map(|(range, parts)| Read { range, parts })
    .collect()
}

fn ordered_batch(
    runs: &mut impl Iterator<Item = (Range<u64>, Range<usize>)>,
    capacity: usize,
    gap: u64,
    limit: u64,
) -> impl Iterator<Item = (Range<u64>, Range<usize>)> {
    coalesce_ordered(
        runs.take(capacity),
        gap,
        limit,
        None,
        |slots: &mut Range<usize>, _, rows| {
            if slots.start == slots.end {
                slots.start = rows.start;
            } else {
                debug_assert_eq!(slots.end, rows.start);
            }
            slots.end = rows.end;
        },
    )
}

// Ordinary reads keep each consumer. Ordered integer rows need only the
// interval of mapping positions for a completed read.
fn coalesce_ordered<S, T: Default>(
    pieces: impl Iterator<Item = (Range<u64>, S)>,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
    mut add: impl FnMut(&mut T, Range<u64>, S),
) -> impl Iterator<Item = (Range<u64>, T)> {
    let mut pieces = pieces.peekable();
    let small = move |r: &Range<u64>| partial.is_some_and(|(len, _)| r.end - r.start < len);
    std::iter::from_fn(move || {
        let (mut range, first) = pieces.next()?;
        let mut parts = T::default();
        let mut tail = small(&range);
        add(&mut parts, range.clone(), first);
        while let Some((next, part)) = pieces.next_if(|(next, _)| {
            let max_gap = match partial {
                Some((_, raw)) if tail || small(next) => raw.min(gap),
                _ => gap,
            };
            next.start.saturating_sub(range.end) <= max_gap
                && (next.end <= range.end || next.end - range.start <= limit)
        }) {
            // Contained windows do not change the right boundary.
            if next.end > range.end {
                range.end = next.end;
                tail = small(&next);
            }
            add(&mut parts, next, part);
        }
        Some((range, parts))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slices_and_ordered_rows_merge_the_same_partial_ranges() {
        let spans = [0..4, 8..12, 16..20];
        for (gap, limit) in [(3, 20), (4, 12), (4, 20)] {
            let slices = spans.clone().map(|r| (r, ()));
            let reads = coalesce_byte_ranges(slices.into(), 8, limit, Some((64, gap)));
            let mut rows = spans.clone().into_iter().zip((0..).map(|i| i..i + 1));
            let merged = ordered_batch(&mut rows, spans.len(), gap, limit);
            assert!(
                merged
                    .map(|(r, _)| r)
                    .eq(reads.into_iter().map(|r| r.range))
            );
        }
    }

    #[test]
    fn ordered_coalescing_stops_at_the_logical_run_budget() {
        let input = [0..64, 128..192, 256..320, 384..448, 640000..640064];
        let mut runs = input.into_iter().zip((7..).map(|i| i..i + 1));
        let mut next_batch = || ordered_batch(&mut runs, 2, 64, 448).collect::<Vec<_>>();
        assert_eq!(next_batch(), [(0..192, 7..9)]);
        assert_eq!(next_batch(), [(256..448, 9..11)]);
        assert_eq!(next_batch(), [(640000..640064, 11..12)]);
        assert!(next_batch().is_empty());
    }

    #[test]
    fn interleaving_visits_each_read_once() {
        let order = |n, workers| interleave_reads((0..n).collect(), workers).collect::<Vec<_>>();
        assert_eq!(order(10, 4), [0, 3, 6, 9, 1, 4, 7, 2, 5, 8]);
        assert_eq!(order(6, 3), [0, 2, 4, 1, 3, 5]);
        for n in 0..=32 {
            for workers in 1..=16 {
                let mut actual = order(n, workers);
                if n > workers && workers > 1 {
                    actual.sort_unstable();
                }
                assert!(actual.into_iter().eq(0..n));
            }
        }
    }

    #[test]
    fn partial_gap_applies_to_either_edge_of_a_merge() {
        let merge = |ranges: Vec<Range<u64>>, limit| {
            let parts = ranges.into_iter().map(|r| (r, ())).collect();
            coalesce_byte_ranges(parts, 4, limit, Some((8, 2)))
                .into_iter()
                .map(|r| r.range)
                .collect::<Vec<_>>()
        };
        // Full chunks retain the ordinary gap even after a nested window.
        assert_eq!(merge(vec![0..8, 1..3, 12..20], 20), [0..20]);
        assert_eq!(
            merge(vec![0..8, 11..15, 18..26], 26),
            [0..8, 11..15, 18..26]
        );
        assert_eq!(merge(vec![0..4, 6..14, 18..26], 26), [0..26]);
        assert_eq!(merge(vec![0..4, 6..10], 9), [0..4, 6..10]);
        assert_eq!(merge(vec![0..4, 6..10], 10), [0..10]);
    }

    #[test]
    fn partial_windows_cannot_exceed_the_array_gap() {
        let merge = |gap, raw_gap: Option<u64>| {
            let parts = vec![(0..8, ()), (10..14, ()), (16..24, ())];
            coalesce_byte_ranges(parts, gap, 24, raw_gap.map(|n| (8, n))).len()
        };
        assert_eq!(merge(0, Some(4)), 3);
        assert_eq!(merge(1, Some(4)), 3);
        assert_eq!(merge(2, Some(4)), 1);
        assert_eq!(merge(4, Some(1)), 3);
        assert_eq!(merge(2, None), 1);
    }

    #[test]
    fn oversized_reads_share_contained_ranges_but_cannot_grow() {
        let parts = vec![(3..5, 0), (1..9, 1), (1..9, 2), (7..10, 3)];
        let groups = coalesce_byte_ranges(parts, 0, 6, None);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].range, 1..9);
        assert_eq!(groups[0].parts, [(1..9, 1), (1..9, 2), (3..5, 0)]);
        assert_eq!(groups[1].parts, [(7..10, 3)]);

        // A contained partial window must not tighten the next gap limit.
        let parts = vec![(0..8, ()), (2..4, ()), (10..18, ())];
        let groups = coalesce_byte_ranges(parts, 2, 18, Some((8, 0)));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].range, 0..18);

        // Even a one-byte extension past the limit requires a new read.
        let parts = vec![(0..8, ()), (6..9, ())];
        assert_eq!(coalesce_byte_ranges(parts.clone(), 0, 8, None).len(), 2);
        assert_eq!(coalesce_byte_ranges(parts, 0, 9, None).len(), 1);
    }

    #[test]
    fn grouping_preserves_consumers_and_limits() {
        let parts = vec![(4..6, 0), (0..2, 1), (6..8, 2), (4..6, 3)];
        let groups = coalesce_byte_ranges(parts, 2, 6, None);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].range, 0..6);
        assert_eq!(groups[0].parts, [(0..2, 1), (4..6, 0), (4..6, 3)]);
        assert_eq!(groups[1].parts, [(6..8, 2)]);
        let groups =
            coalesce_byte_ranges(vec![(0..5, 0), (5..6, 1), (7..8, 2), (8..9, 3)], 0, 3, None);
        assert_eq!(
            groups.into_iter().map(|g| g.range).collect::<Vec<_>>(),
            [0..5, 5..6, 7..9]
        );
    }
}
