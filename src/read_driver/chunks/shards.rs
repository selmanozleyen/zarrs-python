//! Plan local shard payloads from the index, including on the first read.
//! Remote stores can serve a fully covered shard in a single request.
use super::super::{ReadBlock, ReadSource, run_on_worker};
use super::projections::RowWindow;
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
        let local = matches!(session.source, ReadSource::Sync(..));
        // A local cache miss should fetch only the index. On remote stores
        // avoid an extra round trip if the request needs the entire shard.
        let mut planned = None;
        let whole = if !session.source.supports_get_partial() {
            true
        } else if local || (raw && !selection.slices_only()) {
            false
        } else if let Some(whole) = selection.single_slice_covers_shard() {
            whole
        } else {
            let inner = split()?;
            if inner.is_empty() {
                return Ok(());
            }
            let whole = inner.len() as u64 == grid.grid_shape().iter().product::<u64>()
                && inner.values().all(Destination::needs_full_remote_chunk);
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
        let direct = raw && session.read_into_storage().is_some();
        let encoded_size = self.reader.codec.encoded_representation(&self.shape)?;
        let mut split_slices = Vec::new();
        let mut present = Vec::new();
        let mut missing = Vec::new();
        for (coord, unit) in inner {
            let Some(bounds) = index.subchunk_range(&coord, encoded_size)? else {
                missing.push(unit);
                continue;
            };
            if raw && whole_block.is_none() {
                if direct
                    && unit.should_split_slice_at_gaps(
                        self.reader.effective_raw_gap(session.coalescing.0),
                    )
                {
                    split_slices.push((bounds.start, unit));
                    continue;
                }
                for part in unit.raw_read_windows() {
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

impl Read<Destination<'_>> {
    fn read_into_output(&mut self, file: &FilesystemReadHandle) -> Result<()> {
        let mut views = Vec::with_capacity(self.parts.len());
        let mut gaps = Vec::with_capacity(self.parts.len());
        let mut end = self.range.start;
        for (range, dest) in &mut self.parts {
            let Some(zarrs::array::ArrayBytesTarget::Fixed(view)) = dest.decode_target()? else {
                return Err("invalid direct target".into());
            };
            if view.contiguous_bytes_len() as u64 != range.end - range.start {
                return Err("unexpected direct read length".into());
            }
            views.push(view);
            gaps.push(usize::try_from(range.start - end).map_err(|_| "gap too large")?);
            end = range.end;
        }
        let mut buffers = Vec::with_capacity(views.len());
        for view in &mut views {
            // SAFETY: views form a validated disjoint partition. A successful direct
            // read must fill every buffer.
            buffers.push(unsafe { view.as_mut_slice() }.ok_or("non-contiguous output")?);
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
}
impl Group {
    pub(super) async fn read_coalesced_ranges<'env>(
        self,
        session: ReadSession<'_, 'env>,
        key: StoreKey,
        mut present: Vec<(Range<u64>, Destination<'env>)>,
        raw_object_size: Option<u64>,
        raw: bool,
    ) -> Result<()> {
        // A shard may already be complete after wide reads and missing fills.
        if present.is_empty() {
            return Ok(());
        }
        let (gap, limit) = session.coalescing;
        let partial = if raw && let Some(max_gap) = self.reader.partial_raw_gap {
            let len = super::chunk_byte_len(&self.shape, self.reader.element_size()?)?;
            Some((len as u64, max_gap))
        } else {
            None
        };
        // The array gap applies to remote slices before widening a raw read.
        // Leave ordinary ranges together for cross-chunk coalescing.
        let mut wide = Vec::new();
        if raw && matches!(session.source, ReadSource::Async(..)) {
            wide.extend(present.extract_if(.., |(_, dest)| dest.should_split_slice_at_gaps(gap)));
        }
        let reads = plan_reads(present, raw, gap, limit, partial);
        // A direct read needs no per-range handoff to a decoder. When the
        // request fits the budget, dispatch the independent reads together.
        if raw
            && let Some((store, scope)) = session.read_into_storage()
            && let Some(bytes) = reads.iter().try_fold(0usize, |n, read| {
                n.checked_add(usize::try_from(read.range.end - read.range.start).ok()?)
            })
            && bytes <= session.driver.ahead
            && reads.iter().all(|read| {
                read.parts
                    .iter()
                    .all(|(_, d)| matches!(d, Mapping::Whole(dest) if dest.contiguous_slice()))
                    && read.parts.windows(2).all(|p| p[0].0.end <= p[1].0.start)
            })
        {
            let mut reads: Vec<_> = reads.into_iter().map(Read::resolve).collect();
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
        let reads = interleave_reads(reads, session.driver.readers).map(Read::resolve);
        let split = wide.into_iter().flat_map(|(window, dest)| {
            dest.split_slice_windows(gap).map(move |part| {
                let (local, dest) = part?;
                let range = window.start + local.start..window.start + local.end;
                Ok(Read {
                    range: range.clone(),
                    parts: vec![(range, dest)],
                })
            })
        });
        let group = Arc::new(self);
        stream::iter(reads.map(Ok).chain(split))
            .try_for_each_concurrent(session.max_in_flight(), |Read { range, parts }| {
                let request = ByteRange::new(range.clone());
                let key = &key;
                let group = Arc::clone(&group);
                session.read_and_consume(key, request, 0, raw, move |block| {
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
                    group.decode_subchunks(&block, range.start, parts, raw)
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
// Keep the full projection once. Only active reads need clipped array subsets.
enum Mapping<'env> {
    Whole(Destination<'env>),
    Rows(Arc<Destination<'env>>, RowWindow, Option<Vec<u64>>),
}

impl<'env> Read<Mapping<'env>> {
    fn resolve(self) -> Read<Destination<'env>> {
        Read {
            range: self.range,
            parts: self
                .parts
                .into_iter()
                .map(|(range, part)| {
                    let dest = match part {
                        Mapping::Whole(dest) => dest,
                        Mapping::Rows(source, window, scattered) => {
                            source.select_rows(window, scattered)
                        }
                    };
                    (range, dest)
                })
                .collect(),
        }
    }
}

// Slices and encoded chunks each supply one run. Only raw row vectors can
// supply multiple runs, which must compete in the same file order.
fn source_runs<'a>(
    present: &'a mut [(Range<u64>, Destination<'_>)],
    raw: bool,
    single: Option<(u64, u64)>,
) -> impl Iterator<Item = (Range<u64>, (usize, Option<RowWindow>))> + 'a {
    use itertools::{Either, Itertools};
    if !raw || present.iter().all(|(_, d)| d.slices_only()) {
        present.sort_by_key(|(r, _)| r.start);
        return Either::Left(
            present
                .iter()
                .enumerate()
                .map(|(i, (r, _))| (r.clone(), (i, None))),
        );
    }
    let streams = present.iter().enumerate().map(|(i, (range, d))| {
        d.raw_runs(range.end - range.start, single).map(move |w| {
            let bytes = range.start + w.bytes.start..range.start + w.bytes.end;
            let split = bytes != *range;
            (bytes, (i, split.then_some(w)))
        })
    });
    Either::Right(streams.kmerge_by(|a, b| (a.0.start, a.1.0) < (b.0.start, b.1.0)))
}

fn plan_reads(
    mut present: Vec<(Range<u64>, Destination<'_>)>,
    raw: bool,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
) -> Vec<Read<Mapping<'_>>> {
    enum Plan {
        Whole(usize),
        Rows(Vec<(usize, RowWindow)>),
    }
    let single =
        (present.len() == 1).then_some((partial.map_or(gap, |(_, raw)| raw.min(gap)), limit));
    let mut plans: Vec<_> = (0..present.len()).map(|_| Plan::Rows(Vec::new())).collect();
    let runs = source_runs(&mut present, raw, single);
    let mut reads = coalesce_ordered(runs, gap, limit, partial, |id, _, _, (i, window)| {
        let Some(w) = window else {
            plans[i] = Plan::Whole(id);
            return;
        };
        let Plan::Rows(windows) = &mut plans[i] else {
            unreachable!()
        };
        if let Some((last, prev)) = windows.last_mut()
            && *last == id
        {
            prev.bytes.end = w.bytes.end;
            if let (Some(a), Some(b)) = (&mut prev.positions, w.positions) {
                a.start = a.start.min(b.start);
                a.end = a.end.max(b.end);
            }
        } else {
            windows.push((id, w));
        }
    });
    for ((range, dest), plan) in present.into_iter().zip(plans) {
        match plan {
            Plan::Whole(id) => reads[id].parts.push((range, Mapping::Whole(dest))),
            Plan::Rows(plan) if plan.len() == 1 => {
                reads[plan[0].0].parts.push((range, Mapping::Whole(dest)));
            }
            Plan::Rows(plan) => {
                let mut groups = dest.group_positions(&plan).into_iter();
                let source = Arc::new(dest);
                for (id, w) in plan {
                    let bytes = range.start + w.bytes.start..range.start + w.bytes.end;
                    reads[id]
                        .parts
                        .push((bytes, Mapping::Rows(Arc::clone(&source), w, groups.next())));
                }
            }
        }
    }
    reads
}

#[cfg(test)]
fn coalesce_byte_ranges<S>(
    mut parts: Vec<(Range<u64>, S)>,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
) -> Vec<Read<S>> {
    parts.sort_by_key(|(r, _)| r.start);
    coalesce_ordered(parts, gap, limit, partial, |_, read, r, part| {
        read.parts.push((r, part));
    })
}

fn coalesce_ordered<S, T>(
    parts: impl IntoIterator<Item = (Range<u64>, S)>,
    gap: u64,
    limit: u64,
    partial: Option<(u64, u64)>,
    mut add: impl FnMut(usize, &mut Read<T>, Range<u64>, S),
) -> Vec<Read<T>> {
    let mut reads = Vec::<Read<T>>::new();
    // A contained window does not change the right boundary of a merged read.
    let mut tail_partial = false;
    for (range, part) in parts {
        let is_partial = partial.is_some_and(|(len, _)| range.end - range.start < len);
        let max_gap = match partial {
            Some((_, raw_gap)) if tail_partial || is_partial => gap.min(raw_gap),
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
        } else {
            tail_partial = is_partial;
            reads.push(Read {
                range: range.clone(),
                parts: Vec::new(),
            });
        }
        add(reads.len() - 1, reads.last_mut().unwrap(), range, part);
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
