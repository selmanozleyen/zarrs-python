//! Keep all partial reads of one innermost chunk on the same worker.

use std::collections::HashMap;

use pyo3::{PyResult, exceptions::PyValueError};
use zarrs::{
    array::{
        ChunkGridTraits, ChunkShape, CodecChain, chunk_grid::RegularChunkGrid,
        codec::ShardingCodecConfigurationV1,
    },
    metadata::v3::MetadataV3,
};

use crate::{
    ChunkItem,
    utils::{PyErrExt, is_whole_chunk},
};

/// Follow nested, aligned shard grids in array coordinates. An intervening
/// array transform needs a coordinate mapping, so leave that chain to zarrs.
pub(crate) fn innermost_shape(codecs: &[MetadataV3]) -> Option<ChunkShape> {
    let (first, rest) = codecs.split_first()?;
    if first.name() != "sharding_indexed" || !rest.is_empty() {
        return None;
    }
    let shard = first
        .to_configuration::<ShardingCodecConfigurationV1>()
        .ok()?;
    if shard.codecs.iter().any(|c| c.name() == "sharding_indexed") {
        let inner = innermost_shape(&shard.codecs)?;
        return aligned(&shard.chunk_shape, &inner).then_some(inner);
    }
    // Match the sharding decoder's reuse condition. Independent raw ranges
    // have no shared decode to wait for and can run in parallel.
    let inner = CodecChain::from_metadata(&shard.codecs).ok()?;
    inner
        .bytes_to_bytes_codecs()
        .iter()
        .any(|codec| !codec.partial_decoder_capability().partial_decode)
        .then_some(shard.chunk_shape)
}

fn aligned(outer: &ChunkShape, inner: &ChunkShape) -> bool {
    outer.len() == inner.len() && outer.iter().zip(inner).all(|(a, b)| a.get() % b.get() == 0)
}

pub(crate) fn read_grid(
    items: &[ChunkItem],
    shape: Option<&ChunkShape>,
) -> Option<RegularChunkGrid> {
    let shape = shape?;
    let outer = &items.first()?.shape;
    if !aligned(outer, shape)
        || items.iter().any(|item| {
            is_whole_chunk(item)
                || &item.shape != outer
                || item.chunk_subset.shape() != item.subset.shape()
        })
    {
        return None;
    }
    RegularChunkGrid::new(bytemuck::must_cast_slice(outer).to_vec(), shape.clone()).ok()
}

pub(crate) fn group_by_chunk(
    grid: &RegularChunkGrid,
    items: Vec<ChunkItem>,
) -> PyResult<Vec<Vec<ChunkItem>>> {
    let mut groups = HashMap::new();
    let mut jobs: Vec<Vec<ChunkItem>> = Vec::new();
    for item in items {
        let chunks = grid
            .chunks_in_array_subset(&item.chunk_subset)
            .map_py_err::<PyValueError>()?
            .ok_or_else(|| PyValueError::new_err("invalid shard selection"))?;
        let mut push = |index, piece: ChunkItem| {
            let job = *groups.entry((piece.key.clone(), index)).or_insert_with(|| {
                jobs.push(Vec::new());
                jobs.len() - 1
            });
            jobs[job].push(piece);
        };
        if chunks.num_elements() == 1 {
            push(chunks.start().to_vec(), item);
            continue;
        }
        for index in chunks.indices() {
            let bounds = grid
                .subset(&index)
                .map_py_err::<PyValueError>()?
                .ok_or_else(|| PyValueError::new_err("invalid inner chunk"))?;
            let source = item
                .chunk_subset
                .overlap(&bounds)
                .map_py_err::<PyValueError>()?;
            // Translate the intersection by the same amount on both sides.
            // Disjoint source pieces therefore partition the original destination.
            let output = source
                .relative_to(item.chunk_subset.start())
                .and_then(|part| part.offset(item.subset.start()))
                .map_py_err::<PyValueError>()?;
            push(
                index.to_vec(),
                ChunkItem {
                    chunk_subset: source,
                    subset: output,
                    ..item.clone()
                },
            );
        }
    }
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use zarrs::{array::ArraySubset, storage::StoreKey};

    #[test]
    fn split_and_regroup_in_two_dimensions() {
        let shape = vec![NonZeroU64::new(4).unwrap(); 2];
        let item = |key: &str, start| ChunkItem {
            key: StoreKey::new(key.to_owned()).unwrap(),
            shape: shape.clone(),
            array_shape: vec![NonZeroU64::new(8).unwrap(); 2],
            num_elements: 16,
            chunk_subset: ArraySubset::new_with_ranges(&[1..3, 1..4]),
            subset: ArraySubset::new_with_ranges(&[start..start + 2, 2..5]),
        };
        let items = vec![item("a", 4), item("b", 2), item("a", 0)];
        let inner = vec![NonZeroU64::new(2).unwrap(); 2];
        let grid = read_grid(&items, Some(&inner)).unwrap();
        let jobs = group_by_chunk(&grid, items).unwrap();
        assert_eq!(jobs.len(), 8);
        let mut written = std::collections::HashSet::new();
        for job in &jobs {
            let first = &job[0];
            assert_eq!(
                job.len(),
                if first.key == StoreKey::new("a".to_owned()).unwrap() {
                    2
                } else {
                    1
                }
            );
            for piece in job {
                assert_eq!(piece.key, first.key);
                assert_eq!(piece.chunk_subset, first.chunk_subset);
                assert_eq!(piece.subset.shape(), piece.chunk_subset.shape());
                for (src, dst) in piece
                    .chunk_subset
                    .indices()
                    .into_iter()
                    .zip(piece.subset.indices())
                {
                    assert_eq!(src[0], dst[0] % 2 + 1);
                    assert_eq!(src[1], dst[1] - 1);
                    assert!(written.insert(dst));
                }
            }
        }
        assert_eq!(written.len(), 18);
    }

    #[test]
    fn raw_ranges_remain_independent() {
        let codecs: Vec<MetadataV3> = serde_json::from_str(
            r#"[
            {"name":"sharding_indexed","configuration":{
                "chunk_shape":[4,2],"index_codecs":[],
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]
            }}
        ]"#,
        )
        .unwrap();
        assert!(innermost_shape(&codecs).is_none());
    }

    #[test]
    fn nested_shards_use_the_innermost_grid() {
        let codecs: Vec<MetadataV3> = serde_json::from_str(
            r#"[
            {"name":"sharding_indexed","configuration":{
                "chunk_shape":[16,8],"index_codecs":[],"codecs":[
                    {"name":"sharding_indexed","configuration":{
                        "chunk_shape":[4,2],"index_codecs":[],"codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}]
                    }}
                ]
            }}
        ]"#,
        )
        .unwrap();
        let inner = innermost_shape(&codecs).unwrap();
        assert_eq!(bytemuck::must_cast_slice::<_, u64>(&inner), &[4, 2]);
    }
}
