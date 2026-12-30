//! Plan local shard payloads from the index, including on the first read.
//! Remote stores can serve a fully covered shard in a single request.
use super::super::{Consumer, ReadBlock, ReadSource, Workers};
use super::{
    ChunkReader, ChunkShape, ComputeResources, Destination, RawRead, ReadSession, Result, WHOLE,
};
use futures::{TryStreamExt, stream};
use rayon::prelude::*;
use zarrs::array::{
    ArrayCodecTraits, ArrayToBytesCodecTraits,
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
    ) -> Result<()> {
        let split = || selection.split_by_subchunk(&self.shape);
        let local = matches!(session.source, ReadSource::Sync(..));
        // A local cache miss should fetch only the index. On remote stores
        // avoid an extra round trip if the request needs the entire shard.
        let mut planned = None;
        let whole = if !session.source.supports_get_partial() {
            true
        } else if local {
            false
        } else if let Some(whole) = selection.single_slice_covers_shard() {
            whole
        } else {
            let inner = split();
            if inner.is_empty() {
                return Ok(());
            }
            // Encoded inner chunks are fetched completely. The gap limit would
            // also bridge everything a selection skips in a small raw chunk.
            // The caller checked that inner chunks divide the shard evenly.
            let chunks = shape
                .iter()
                .zip(&self.shape)
                .map(|(n, d)| n.get() / d.get());
            let whole = inner.len() as u64 == chunks.product::<u64>()
                && (!self.raw
                    || self.chunk_len as u64 <= session.coalescing.0
                    || inner.values().all(Destination::needs_full_remote_chunk));
            planned = Some(inner);
            whole
        };
        // Acquire the load slot before reserving any I/O budget. Dropping
        // the guard on cancellation, a missing shard or an error permits retry.
        let (key, shape, cached, guard) =
            if let Some(cache) = self.reader.indexes.as_ref().filter(|_| !whole) {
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
            let options = self.reader.options;
            let resources = self.compute.clone();
            let shard = shard.clone();
            let decode = move |block: Option<ReadBlock<'env>>| {
                let Some(block) = block else {
                    return Ok(None);
                };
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
                Ok(Some((index, whole.then_some(block))))
            };
            let Some((index, whole_block)) = session
                .read_and_consume(&key, request, estimate, Consumer::Any, decode)
                .await?
            else {
                drop(guard); // Never hold a pending load across a consumer callback.
                return session
                    .decode
                    .run(move || selection.consume_decoded_chunk(None))
                    .await;
            };
            (&*loaded.insert(index), whole_block)
        };
        let inner = match planned {
            Some(inner) => inner,
            None => split(),
        };
        let encoded_size = self.reader.codec.encoded_representation(&self.shape)?;
        let mut present = Vec::new();
        let mut missing = Vec::new();
        for (coord, unit) in inner {
            let Some(bounds) = index.subchunk_range(&coord, encoded_size)? else {
                missing.push(unit);
                continue;
            };
            if self.raw && whole_block.is_none() && (local || unit.slices_only()) {
                for (window, dest) in unit.raw_reads(self.row_merging(session))? {
                    if window.end > bounds.end - bounds.start {
                        return Err("raw window outside inner chunk".into());
                    }
                    present.push((bounds.start + window.start..bounds.start + window.end, dest));
                }
            } else {
                present.push((bounds, RawRead::Gather(unit)));
            }
        }
        if let (Some(guard), Some(index)) = (guard, loaded) {
            let _ = guard.insert(Arc::new(index));
        }
        if !missing.is_empty() {
            session
                .decode
                .run(move || {
                    missing
                        .into_iter()
                        .try_for_each(|u| u.consume_decoded_chunk(None))
                })
                .await?;
        }
        if let Some(block) = whole_block {
            return session
                .decode
                .run(move || self.decode_subchunks(&block, 0, present))
                .await;
        }
        self.read_coalesced_ranges(session, key, present, None)
            .await
    }
}

impl<'s, 'env> ReadSession<'s, 'env> {
    pub(super) async fn read_slice_runs(
        self,
        key: StoreKey,
        size: Option<u64>,
        chunk_slices: Vec<(Range<u64>, Destination<'env>)>,
    ) -> Result<()> {
        let (store, read) = self.read_into_storage().ok_or("missing direct reader")?;
        // Wide slices go straight into the result. No encoded buffer or per-row plan.
        let bytes = chunk_slices.iter().map(|(_, d)| d.selected_bytes()).sum();
        let permit = self.budget.reserve_bytes(bytes).await;
        read.run(move || {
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
                .try_for_each(|(window, d)| d.read_runs_into(file.as_ref(), window.start))
        })
        .await
    }

    pub(super) fn read_into_storage(self) -> Option<(&'env FilesystemReader, Workers<'s, 'env>)> {
        let ReadSource::Sync(_, read, Some(reader)) = self.source else {
            return None;
        };
        Some((reader, read))
    }
}

impl Read<RawRead<'_>> {
    fn is_direct(&self) -> bool {
        let copied = |part| matches!(part, &RawRead::Copy(..));
        self.parts.iter().all(|(_, part)| copied(part))
            && self.parts.windows(2).all(|p| p[0].0.end <= p[1].0.start)
    }

    fn read_into_output(&mut self, file: &FilesystemReadHandle) -> Result<()> {
        let mut buffers = Vec::with_capacity(self.parts.len());
        let mut gaps = Vec::with_capacity(self.parts.len());
        let mut end = self.range.start;
        for (range, part) in &mut self.parts {
            let len = usize::try_from(range.end - range.start).map_err(|_| "range too large")?;
            buffers.push(part.target(len).ok_or("invalid direct target")?);
            gaps.push(usize::try_from(range.start - end).map_err(|_| "gap too large")?);
            end = range.end;
        }
        // Only gaps already approved by the coalescer occur here.
        file.read_exact_vectored_at(self.range.start, &mut buffers, &gaps)?;
        Ok(())
    }
}

pub(super) struct Group {
    pub(super) reader: ChunkReader,
    pub(super) shape: ChunkShape,
    pub(super) compute: ComputeResources,
    /// Inner chunks are stored as they are decoded.
    raw: bool,
    /// Decoding an inner chunk never uses more than one thread.
    sequential: bool,
    /// The decoded size of an inner chunk.
    pub(super) chunk_len: usize,
}
impl Group {
    pub(super) fn new(
        reader: ChunkReader,
        shape: ChunkShape,
        compute: ComputeResources,
        raw: bool,
    ) -> Result<Self> {
        let chunk_len = super::chunk_byte_len(&shape, reader.element_size()?)?;
        let sequential = raw || reader.codec.recommended_concurrency(&shape)?.max() <= 1;
        Ok(Self {
            reader,
            shape,
            compute,
            raw,
            sequential,
            chunk_len,
        })
    }

    // A raw chunk takes no decoding. Several chunks are decoded in parallel.
    pub(super) fn consumer(&self, chunks: usize) -> Consumer {
        if self.raw {
            Consumer::Reader
        } else if self.sequential && chunks == 1 {
            Consumer::Any
        } else {
            Consumer::Decoder
        }
    }

    /// When to merge the rows of an integer vector. Native async stores keep
    /// a single request for each inner chunk.
    pub(super) fn row_merging(&self, session: ReadSession<'_, '_>) -> Option<(u64, u64)> {
        let (gap, limit) = session.coalescing;
        matches!(session.source, ReadSource::Sync(..)).then(|| (self.raw_gap(gap), limit))
    }

    fn raw_gap(&self, gap: u64) -> u64 {
        gap.min(self.reader.partial_raw_gap.unwrap_or(u64::MAX))
    }

    // The gap limit applies to a slice before widening a raw read.
    pub(super) fn reads_slice_runs(
        &self,
        session: ReadSession<'_, '_>,
        dest: &Destination<'_>,
    ) -> bool {
        self.raw
            && session.source.supports_get_partial()
            && (session.read_into_storage().is_some()
                || matches!(session.source, ReadSource::Async(..)))
            && dest.should_split_slice_at_gaps(self.raw_gap(session.coalescing.0))
    }

    pub(super) async fn read_coalesced_ranges<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        mut present: Vec<(Range<u64>, RawRead<'env>)>,
        raw_object_size: Option<u64>,
    ) -> Result<()> {
        let raw = self.raw;
        let (gap, limit) = session.coalescing;
        // Leave ordinary ranges together for cross-chunk coalescing.
        let direct = session.read_into_storage().is_some();
        let splits = present.extract_if(.., |(_, part)| {
            matches!(part, RawRead::Gather(dest) if self.reads_slice_runs(session, dest))
        });
        let mut wide: Vec<_> = splits
            .map(|(window, part)| Ok((window, part.destination()?)))
            .collect::<Result<_>>()?;
        if direct && !wide.is_empty() {
            session
                .read_slice_runs(key.clone(), raw_object_size, std::mem::take(&mut wide))
                .await?;
        }
        // A shard may already be complete after wide reads and missing fills.
        if present.is_empty() && wide.is_empty() {
            return Ok(());
        }
        let partial = raw.then_some((self.chunk_len as u64, self.raw_gap(gap)));
        let mut reads = coalesce_byte_ranges(present, gap, limit, partial);
        // A direct read needs no per-range handoff to a decoder. When the
        // request fits the budget, dispatch the independent reads together.
        // Only reads that repeat some rows need a buffer.
        if raw
            && let Some((store, read)) = session.read_into_storage()
            && total_bytes(&reads).is_some_and(|n| n <= session.driver.ahead)
            && let mut direct = reads
                .extract_if(.., |read| read.is_direct())
                .collect::<Vec<_>>()
            && !direct.is_empty()
            && let Some(bytes) = total_bytes(&direct)
        {
            let sole = session.sole && reads.is_empty() && direct.len() == 1;
            let reads_per_group = direct.len().div_ceil(session.driver.readers).max(1);
            let permit = session.budget.reserve_bytes(bytes).await;
            let session = ReadSession { sole, ..session };
            let key = key.clone();
            session
                .run_on_reader(read, move || {
                    let _permit = permit;
                    // All ranges in this group use one key and one positioned-read handle.
                    let Some(file) = store.open_read(&key)? else {
                        if raw_object_size.is_none() {
                            return Err("shard vanished during read".into());
                        }
                        // Keep the fill work on the same bounded readers as present ranges.
                        return direct
                            .into_par_iter()
                            .with_min_len(reads_per_group)
                            .flat_map_iter(|read| read.parts)
                            .try_for_each(|(range, part)| {
                                part.consume(range.end - range.start, None)
                            });
                    };
                    if raw_object_size.is_some_and(|size| size != file.size()) {
                        return Err("unexpected raw chunk size".into());
                    }
                    // Keep neighbouring file offsets together on each blocking reader.
                    direct.par_chunks_mut(reads_per_group).try_for_each(|work| {
                        work.iter_mut()
                            .try_for_each(|read| read.read_into_output(file.as_ref()))
                    })
                })
                .await?;
        }
        if reads.is_empty() && wide.is_empty() {
            return Ok(());
        }
        let session = ReadSession {
            sole: session.sole && matches!(&reads[..], [read] if read.parts.len() == 1),
            ..session
        };
        let reads = interleave_reads(reads, session.driver.readers);
        let split = wide.into_iter().flat_map(|(window, dest)| {
            dest.split_slice_windows(gap).map(move |part| {
                let (local, dest) = part?;
                let range = window.start + local.start..window.start + local.end;
                Ok(Read {
                    range: range.clone(),
                    parts: vec![(range, RawRead::Gather(dest))],
                })
            })
        });
        let group = Arc::new(self);
        stream::iter(reads.map(Ok).chain(split))
            .try_for_each_concurrent(session.max_in_flight(), |Read { range, parts }| {
                let request = if raw_object_size == Some(range.end) && range.start == 0 {
                    WHOLE
                } else {
                    ByteRange::new(range.clone())
                };
                let key = &key;
                let group = Arc::clone(&group);
                let (len, consumer) = (group.chunk_len, group.consumer(parts.len()));
                session.read_and_consume(key, request, len, consumer, move |block| {
                    let Some(block) = block else {
                        if raw_object_size.is_none() {
                            return Err("shard vanished during read".into());
                        }
                        return parts.into_iter().try_for_each(|(range, part)| {
                            part.consume(range.end - range.start, None)
                        });
                    };
                    if let Some(size) = raw_object_size
                        && block.size.is_some_and(|n| n != size)
                    {
                        return Err("unexpected raw chunk size".into());
                    }
                    group.decode_subchunks(&block, range.start, parts)
                })
            })
            .await
    }
    fn decode_subchunks(
        &self,
        block: &ReadBlock<'_>,
        start: u64,
        chunk_slices: Vec<(Range<u64>, RawRead<'_>)>,
    ) -> Result<()> {
        let resources = ComputeResources::new(
            (self.compute.compute_target() / chunk_slices.len().max(1)).max(1),
        );
        chunk_slices.into_par_iter().try_for_each(|(range, unit)| {
            // The index validated these ranges before grouping. Each read
            // covers its members and fetch verifies the exact returned length.
            let bounds = usize::try_from(range.start - start).map_err(|_| "invalid offset")?
                ..usize::try_from(range.end - start).map_err(|_| "invalid end")?;
            if self.raw {
                let bytes = block.bytes.get(bounds).ok_or("unexpected raw chunk size")?;
                return unit.consume(bytes.len() as u64, Some(bytes));
            }
            let bytes = block.bytes.slice(bounds);
            self.reader
                .decode_chunk(&self.shape, unit.destination()?, bytes, &resources)
        })
    }
}

// Visit the first read of each contiguous run, then the second, and so on.
// Keep coalescing in file order and leave each read's destinations intact.
fn interleave_reads<T>(reads: Vec<T>, workers: usize) -> impl Iterator<Item = T> {
    let n = reads.len();
    let run = n.div_ceil(workers);
    let mut slots: Vec<_> = reads.into_iter().map(Some).collect();
    let order = (0..run).flat_map(move |i| (i..n).step_by(run));
    order.filter_map(move |i| slots[i].take())
}

// Keep each consumer with its validated range. Neither store needs a
// separate table mapping groups back to the original request order.
struct Read<S> {
    range: Range<u64>,
    parts: Vec<(Range<u64>, S)>,
}
fn total_bytes<S>(reads: &[Read<S>]) -> Option<usize> {
    reads.iter().try_fold(0usize, |n, read| {
        n.checked_add(usize::try_from(read.range.end - read.range.start).ok()?)
    })
}

fn coalesce_byte_ranges<S>(
    mut parts: Vec<(Range<u64>, S)>,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
) -> Vec<Read<S>> {
    parts.sort_by_key(|(r, _)| r.start);
    let mut reads = Vec::<Read<S>>::new();
    // A contained window does not change the right boundary of a merged read.
    let mut tail_partial = false;
    for (range, part) in parts {
        let is_partial = partial.is_some_and(|(len, _)| range.end - range.start < len);
        let max_gap = match partial {
            Some((_, raw_gap)) if tail_partial || is_partial => raw_gap,
            _ => gap,
        };
        if let Some(last) = reads.last_mut()
            && range.start.saturating_sub(last.range.end) <= max_gap
            // Contained ranges add no bytes, even if the first read exceeds the cap.
            && (range.end <= last.range.end || range.end - last.range.start <= limit)
        {
            if range.end > last.range.end {
                last.range.end = range.end;
                tail_partial = is_partial;
            }
            last.parts.push((range, part));
        } else {
            tail_partial = is_partial;
            reads.push(Read {
                range: range.clone(),
                parts: vec![(range, part)],
            });
        }
    }
    reads
}

#[cfg(test)]
mod tests {
    use super::*;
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
            coalesce_byte_ranges(parts, gap, 24, raw_gap.map(|n| (8, gap.min(n)))).len()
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
