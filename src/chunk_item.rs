use std::num::NonZeroU64;

use pyo3::{
    Bound, PyErr, PyResult,
    exceptions::{PyIndexError, PyValueError},
    pyclass, pymethods,
    types::{PySlice, PySliceMethods as _},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use zarrs::{
    array::{ArraySubset, ChunkShape, codec::ShardingCodecConfigurationV1},
    metadata::v3::MetadataV3,
    storage::StoreKey,
};

use crate::utils::PyErrExt;

fn to_nonzero_u64_vec(v: Vec<u64>) -> PyResult<Vec<NonZeroU64>> {
    v.into_iter()
        .map(|dim| {
            NonZeroU64::new(dim).ok_or_else(|| {
                PyErr::new::<PyValueError, _>(
                    "subset dimensions must be greater than zero".to_string(),
                )
            })
        })
        .collect::<PyResult<Vec<NonZeroU64>>>()
}

#[derive(Clone)]
#[gen_stub_pyclass]
#[pyclass]
pub(crate) struct ChunkItem {
    pub key: StoreKey,
    pub chunk_subset: ArraySubset,
    pub subset: ArraySubset,
    pub shape: Vec<NonZeroU64>,
    pub num_elements: u64,
    pub array_shape: Vec<NonZeroU64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl ChunkItem {
    #[new]
    #[allow(clippy::needless_pass_by_value)]
    fn new(
        key: String,
        chunk_subset: Vec<Bound<'_, PySlice>>,
        chunk_shape: Vec<u64>,
        subset: Vec<Bound<'_, PySlice>>,
        shape: Vec<u64>,
    ) -> PyResult<Self> {
        let num_elements = chunk_shape.iter().product();
        let shape_nonzero_u64 = to_nonzero_u64_vec(shape)?;
        let chunk_shape_nonzero_u64 = to_nonzero_u64_vec(chunk_shape)?;
        let chunk_subset = selection_to_array_subset(&chunk_subset, &chunk_shape_nonzero_u64)?;
        let subset = selection_to_array_subset(&subset, &shape_nonzero_u64)?;
        // Check that subset and chunk_subset have the same number of elements.
        // This permits broadcasting of a constant input.
        if subset.num_elements() != chunk_subset.num_elements() && subset.num_elements() > 1 {
            return Err(PyErr::new::<PyIndexError, _>(format!(
                "the size of the chunk subset {chunk_subset} and input/output subset {subset} are incompatible",
            )));
        }

        Ok(Self {
            key: StoreKey::new(key).map_py_err::<PyValueError>()?,
            chunk_subset,
            subset,
            shape: chunk_shape_nonzero_u64,
            num_elements,
            array_shape: shape_nonzero_u64,
        })
    }
}

fn slice_to_range(slice: &Bound<'_, PySlice>, length: isize) -> PyResult<std::ops::Range<u64>> {
    let indices = slice.indices(length)?;
    if indices.start < 0 {
        Err(PyErr::new::<PyValueError, _>(
            "slice start must be greater than or equal to 0".to_string(),
        ))
    } else if indices.stop < 0 {
        Err(PyErr::new::<PyValueError, _>(
            "slice stop must be greater than or equal to 0".to_string(),
        ))
    } else if indices.step != 1 {
        Err(PyErr::new::<PyValueError, _>(
            "slice step must be equal to 1".to_string(),
        ))
    } else {
        Ok(u64::try_from(indices.start)?..u64::try_from(indices.stop)?)
    }
}

fn selection_to_array_subset(
    selection: &[Bound<'_, PySlice>],
    shape: &[NonZeroU64],
) -> PyResult<ArraySubset> {
    if selection.is_empty() {
        Ok(ArraySubset::new_with_shape(vec![1; shape.len()]))
    } else {
        let chunk_ranges = selection
            .iter()
            .zip(shape)
            .map(|(selection, &shape)| slice_to_range(selection, isize::try_from(shape.get())?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(ArraySubset::new_with_ranges(&chunk_ranges))
    }
}

/// Ordinary array reads usually have one projection per storage key.
/// Keep those on the original path without allocating a list of batches.
pub(crate) fn shared_decode_batches<'a>(
    items: &'a [ChunkItem],
    inner: &ChunkShape,
) -> Option<Vec<&'a [ChunkItem]>> {
    if !items.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return None;
    }
    Some(
        items
            .chunk_by(|a, b| can_share_decode(a, b, inner))
            .collect(),
    )
}

/// Concatenating the sources is valid when the two output views form
/// consecutive slabs of one rectangle, in the same order as the batch.
pub(crate) fn can_share_decode(a: &ChunkItem, b: &ChunkItem, inner: &ChunkShape) -> bool {
    let (left, right) = (&a.subset, &b.subset);
    !left.shape().is_empty()
        && a.key == b.key
        && a.shape == b.shape
        && a.array_shape == b.array_shape
        && left.start().get(1..) == right.start().get(1..)
        && left.shape().get(1..) == right.shape().get(1..)
        && left.start()[0].checked_add(left.shape()[0]) == right.start().first().copied()
        && left.shape() == a.chunk_subset.shape()
        && right.shape() == b.chunk_subset.shape()
        && left.shape().len() == a.array_shape.len()
        && !crate::utils::is_whole_chunk(a)
        && !crate::utils::is_whole_chunk(b)
        && a.shape.len() == inner.len()
        && a.chunk_subset.start().len() == inner.len()
        && b.chunk_subset.start().len() == inner.len()
        && inner.iter().enumerate().all(|(axis, size)| {
            let chunk = a.chunk_subset.start()[axis] / size.get();
            [&a.chunk_subset, &b.chunk_subset]
                .into_iter()
                .all(|subset| {
                    let start = subset.start()[axis];
                    let len = subset.shape()[axis];
                    len != 0
                        && start / size.get() == chunk
                        && len <= size.get() - start % size.get()
                })
        })
}

/// Batch only plain Zstd or gzip chunks. A checksum alone can still support
/// partial reads, and transforms may expand a list of rectangles into points.
pub(crate) fn compressed_inner_shape(codecs: &[MetadataV3]) -> Option<ChunkShape> {
    let [codec] = codecs else { return None };
    if codec.name() != "sharding_indexed" {
        return None;
    }
    let shard = codec
        .to_configuration::<ShardingCodecConfigurationV1>()
        .ok()?;
    let [bytes, compression] = shard.codecs.as_slice() else {
        return None;
    };
    (bytes.name() == "bytes" && matches!(compression.name(), "zstd" | "gzip"))
        .then_some(shard.chunk_shape)
}
