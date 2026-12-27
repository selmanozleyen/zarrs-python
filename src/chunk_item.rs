use numpy::{PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use std::{num::NonZeroU64, sync::Arc};

use pyo3::{
    Bound, PyErr, PyResult,
    exceptions::{PyIndexError, PyValueError},
    pyclass, pymethods,
    types::{PySlice, PySliceMethods as _},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use zarrs::{array::ArraySubset, storage::StoreKey};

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

#[derive(Debug)]
pub(crate) struct Indexed {
    pub axis: usize,
    pub indices: Arc<Vec<u64>>,
    pub bounds: std::ops::Range<u64>,
    pub positions: Option<Vec<u64>>,
}

#[derive(Clone)]
#[gen_stub_pyclass]
#[pyclass]
pub(crate) struct ChunkItem {
    pub indexed: Option<Arc<Indexed>>,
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
        let num_elements = chunk_shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .ok_or_else(|| PyIndexError::new_err("chunk size overflow"))?;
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
            indexed: None,
            key: StoreKey::new(key).map_py_err::<PyValueError>()?,
            chunk_subset,
            subset,
            shape: chunk_shape_nonzero_u64,
            num_elements,
            array_shape: shape_nonzero_u64,
        })
    }

    /// One integer-array axis. Source indices may repeat and the output
    /// locations are the original positions supplied by zarr-python.
    #[staticmethod]
    #[pyo3(signature = (key, chunk_subset, chunk_shape, subset, shape, axis, indices, positions=None))]
    #[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
    fn indexed(
        key: String,
        chunk_subset: Vec<Bound<'_, PySlice>>,
        chunk_shape: Vec<u64>,
        subset: Vec<Bound<'_, PySlice>>,
        shape: Vec<u64>,
        axis: usize,
        indices: PyReadonlyArray1<'_, i64>,
        positions: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let ndim = chunk_shape.len();
        if axis >= ndim || shape.len() != ndim || subset.len() != ndim || chunk_subset.len() != ndim
        {
            return Err(PyIndexError::new_err("incompatible indexed dimensions"));
        }
        let num_elements = chunk_shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .ok_or_else(|| PyIndexError::new_err("chunk size overflow"))?;
        let shape = to_nonzero_u64_vec(shape)?;
        let chunk_shape = to_nonzero_u64_vec(chunk_shape)?;
        let chunk_subset = selection_to_array_subset(&chunk_subset, &chunk_shape)?;
        let subset = selection_to_array_subset(&subset, &shape)?;
        if chunk_subset.dimensionality() != ndim
            || subset.dimensionality() != ndim
            || chunk_subset.shape()[axis] != chunk_shape[axis].get()
        {
            return Err(PyIndexError::new_err("indexed axis must span the chunk"));
        }
        for dim in 0..ndim {
            if dim != axis && chunk_subset.shape()[dim] != subset.shape()[dim] {
                return Err(PyIndexError::new_err("indexed selection and output differ"));
            }
        }
        // ndarray views need aligned elements and strides in whole elements.
        for vector in std::iter::once(&indices).chain(positions.as_ref()) {
            if !vector.data().is_aligned() || vector.strides()[0] % 8 != 0 {
                return Err(PyIndexError::new_err("unaligned index vector"));
            }
        }
        let checked = |v: PyReadonlyArray1<'_, i64>, limit: u64| -> PyResult<_> {
            let (mut first, mut last) = (limit, 0);
            let values = v
                .as_array()
                .iter()
                .map(|&i| {
                    // A negative index must also fail the upper-bound check.
                    let n = u64::try_from(i).unwrap_or(limit);
                    first = first.min(n);
                    last = last.max(n);
                    n
                })
                .collect::<Vec<_>>();
            if last >= limit {
                return Err(PyIndexError::new_err("index outside selection"));
            }
            Ok((values, first..last + 1))
        };
        let (mut indices, bounds) = checked(indices, chunk_shape[axis].get())?;
        // Python can supply the same output slice as explicit positions in
        // either direction. A complete match also proves bounds and uniqueness.
        let positions = positions.filter(|v| {
            let positions = v.as_array();
            let start = subset.start()[axis];
            let end = start + subset.shape()[axis];
            if end > i64::MAX as u64 || positions.len() as u64 != end - start {
                return true;
            }
            if positions.iter().map(|&i| i.cast_unsigned()).eq(start..end) {
                return false;
            }
            if positions
                .iter()
                .map(|&i| i.cast_unsigned())
                .eq((start..end).rev())
            {
                indices.reverse();
                return false;
            }
            true
        });
        let positions = positions
            .map(|v| checked(v, shape[axis].get()).map(|(p, _)| p))
            .transpose()?;
        // Position bounds are local. Uniqueness is a property of the entire
        // output partition, checked once by projection::validate_output_partition before any I/O.
        if positions
            .as_ref()
            .map_or(subset.shape()[axis], |v| v.len() as u64)
            != indices.len() as u64
        {
            return Err(PyIndexError::new_err("wrong number of output positions"));
        }
        Ok(Self {
            indexed: Some(Arc::new(Indexed {
                axis,
                indices: Arc::new(indices),
                bounds,
                positions,
            })),
            key: StoreKey::new(key).map_py_err::<PyValueError>()?,
            chunk_subset,
            subset,
            shape: chunk_shape,
            num_elements,
            array_shape: shape,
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
