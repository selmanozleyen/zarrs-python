//! Prove the output partition before any worker obtains a writable view.
//! The reader owns storage, byte ranges, scheduling and decoding.
use crate::{ChunkItem, CodecPipelineImpl, indexed::Projection};
use std::{collections::BTreeMap, mem::MaybeUninit, sync::OnceLock};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayIndices, ArraySubset, ChunkShape,
    CodecError,
    chunk_grid::RegularBoundedChunkGrid,
    codec::read_pipeline::{ChunkReader, ChunkSelection, ReadPipeline, ReadSource},
};
use zarrs::storage::{StoreKey, storage_adapter::async_to_sync::AsyncToSyncBlockOn};
pub(crate) type Result<T> = std::result::Result<T, CodecError>;
pub(crate) struct ReadConfig {
    pub read_workers: usize,
    pub decode_workers: usize,
    pub read_ahead: usize,
    pub keep: usize,
    pools: OnceLock<ReadPipeline>,
}

impl ReadConfig {
    pub fn new(
        readers: Option<usize>,
        decoders: Option<usize>,
        ahead: Option<usize>,
        keep: Option<usize>,
        threads: usize,
        chunk_maximum: usize,
    ) -> Self {
        let width = |v: Option<usize>, default| v.filter(|n| *n > 0).unwrap_or(default);
        Self {
            read_workers: width(readers, threads.min(chunk_maximum).max(1)),
            decode_workers: width(decoders, threads.max(1)),
            read_ahead: width(ahead, 256 << 20),
            keep: keep.unwrap_or(8 << 20),
            pools: OnceLock::new(),
        }
    }

    fn worker_pools(&self) -> Result<&ReadPipeline> {
        if self.pools.get().is_none() {
            let pools = ReadPipeline::new(self.read_workers, self.decode_workers, self.read_ahead)?;
            let _ = self.pools.set(pools);
        }
        Ok(self.pools.get().expect("pools initialised"))
    }
}

// Sweep the busiest axis of the output. This is the disjointness check from
// proto/sansio-pools, applied once to the original slices, before subdivision.
fn validate_output_partition(items: &[ChunkItem], output_shape: &[u64]) -> Result<()> {
    let count = |shape: &[u64]| shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d));
    let mut remaining = count(output_shape).ok_or("output size overflow")?;
    let mut regions = Vec::new();
    let mut scattered = BTreeMap::<(usize, ArraySubset), Vec<&[u64]>>::new();
    for item in items {
        let shape: &[u64] = bytemuck::must_cast_slice(&item.array_shape);
        let chunk: &[u64] = bytemuck::must_cast_slice(&item.shape);
        let index = item.indexed.as_ref().ok_or("expected an index vector")?;
        if shape != output_shape
            || !item.subset.inbounds_shape(shape)
            || !item.chunk_subset.inbounds_shape(chunk)
        {
            return Err("invalid slice projection".into());
        }
        if let Some(positions) = &index.positions {
            if item.subset.shape()[index.axis] != shape[index.axis] {
                return Err("scattered output must cover its axis".into());
            }
            scattered
                .entry((index.axis, item.subset.clone()))
                .or_default()
                .push(positions);
        } else {
            regions.push(&item.subset);
        }
    }
    // Check all scattered positions together. Verify the total first so the
    // bitmap is bounded by the supplied input, even for sparse projections.
    for ((axis, region), groups) in &scattered {
        let n = region.shape()[*axis];
        if groups.iter().map(|g| g.len() as u64).sum::<u64>() != n {
            return Err("incomplete scattered output".into());
        }
        let mut used = vec![0u64; usize::try_from(n.div_ceil(64)).map_err(|_| "axis too large")?];
        for &pos in groups.iter().flat_map(|g| g.iter()) {
            let w = &mut used[usize::try_from(pos / 64).expect("checked axis")];
            let bit = 1 << (pos % 64);
            if *w & bit != 0 {
                return Err("overlapping output positions".into());
            }
            *w |= bit;
        }
        regions.push(region);
    }
    for region in &regions {
        remaining = remaining
            .checked_sub(region.num_elements())
            .ok_or("output slices overlap")?;
    }
    if remaining != 0 {
        return Err("slice projections leave unwritten elements".into());
    }
    if regions.len() > 1 {
        let first = regions[0];
        let axis = (0..output_shape.len())
            .max_by_key(|&d| output_shape[d] / first.shape()[d].max(1))
            .ok_or("overlapping scalar outputs")?;
        regions.sort_unstable_by_key(|b| b.start()[axis]);
        let mut open: Vec<&ArraySubset> = Vec::new();
        for b in regions {
            open.retain(|a| a.start()[axis] + a.shape()[axis] > b.start()[axis]);
            if open.iter().any(|a| {
                (0..output_shape.len()).all(|d| {
                    a.start()[d] < b.start()[d] + b.shape()[d]
                        && b.start()[d] < a.start()[d] + a.shape()[d]
                })
            }) {
                return Err("overlapping output slices".into());
            }
            open.push(b);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct Output<'a> {
    pub data: UnsafeCellSlice<'a, MaybeUninit<u8>>,
    pub shape: &'a [u64],
    pub size: usize,
    pub pipeline: &'a CodecPipelineImpl,
}
struct Destination<'a> {
    out: Output<'a>,
    parts: Vec<Projection>,
}
impl Output<'_> {
    pub fn read_indexed_chunks(
        self,
        mut items: Vec<ChunkItem>,
        coalescing: Option<(u64, u64)>,
    ) -> Result<()> {
        validate_output_partition(&items, self.shape)?;
        let pipe = self.pipeline;
        let config = &pipe.read_config;
        let pool = config.worker_pools()?;
        let mut reader =
            ChunkReader::new(pipe.codec_chain.clone(), pipe.codec_options, config.keep);
        if let Some((gap, limit)) = coalescing {
            reader = reader.with_coalescing(gap, limit);
        }
        items.sort_by(|a, b| a.key.cmp(&b.key));
        let mut requests = Vec::<(StoreKey, ChunkShape, Destination<'_>)>::new();
        for item in items {
            let index = item.indexed.ok_or("expected an index vector")?;
            if item.subset.num_elements() == 0 || index.indices.is_empty() {
                continue;
            }
            let inner =
                ArraySubset::new_with_shape(bytemuck::must_cast_slice::<_, u64>(&item.shape));
            let part = Projection::new(index, inner, item.chunk_subset, item.subset);
            if let Some((key, shape, dest)) = requests.last_mut()
                && *key == item.key
            {
                if *shape != item.shape {
                    return Err("inconsistent chunk shape".into());
                }
                dest.parts.push(part);
            } else {
                requests.push((
                    item.key,
                    item.shape,
                    Destination {
                        out: self,
                        parts: vec![part],
                    },
                ));
            }
        }
        if let Some(store) = &pipe.async_store {
            pool.scope(ReadSource::Async(store), |s| {
                crate::runtime::tokio_block_on().block_on(reader.read_chunks(s, requests))
            })
        } else {
            pool.scope(ReadSource::Sync(&pipe.readable_store), |s| {
                futures::executor::block_on(reader.read_chunks(s, requests))
            })
        }
    }
}
impl ChunkSelection for Destination<'_> {
    fn split_by_subchunk(
        &self,
        grid: &RegularBoundedChunkGrid,
        inner: &ChunkShape,
    ) -> Result<Option<BTreeMap<ArrayIndices, Self>>> {
        let mut groups = BTreeMap::new();
        for part in &self.parts {
            part.split_by_subchunk(grid, inner[part.index.axis], |coord, part| {
                groups
                    .entry(coord)
                    .or_insert_with(|| Self {
                        out: self.out,
                        parts: Vec::new(),
                    })
                    .parts
                    .push(part);
            })?;
        }
        Ok(Some(groups))
    }
    fn decode_target(&mut self) -> Result<Option<ArrayBytesTarget<'_>>> {
        let [part] = self.parts.as_slice() else {
            return Ok(None);
        };
        let Some(subset) = part.whole_chunk_destination() else {
            return Ok(None);
        };
        // SAFETY: validate_output_partition proves disjointness and coverage before submission.
        // Splitting by inner chunk preserves that partition, and scope drains writers.
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(self.out.data, self.out.size, self.out.shape, subset)
        }?;
        Ok(Some(ArrayBytesTarget::Fixed(view)))
    }
    fn raw_read_window(&mut self) -> Option<ArraySubset> {
        let [part] = self.parts.as_mut_slice() else {
            return None;
        };
        let window = part.raw_read_window();
        part.inner = window.clone();
        Some(window)
    }
    fn consume_decoded_chunk(self, decoded: Option<&[u8]>) -> Result<()> {
        self.parts
            .iter()
            .try_for_each(|part| part.gather_into_output(decoded, self.out))
    }
}
