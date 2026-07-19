use std::num::NonZeroU64;

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{
    Bound, PyErr, PyResult,
    exceptions::{PyIndexError, PyValueError},
    pyclass, pymethods,
    types::{PyAnyMethods, PySlice, PySliceMethods as _},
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

/// A per-`ChunkItem` selection into a chunk (input) or the output array.
///
/// `Subset` is a contiguous N-D box (the historical fast path, expressible as
/// python slices). `Coords` is a 1-D list of arbitrary (possibly repeated,
/// non-contiguous) indices -- i.e. numpy vectorized/coordinate indexing. It is
/// what makes `arr[integer_array]` (e.g. a scattered CSR row gather) serve
/// natively in Rust instead of falling back to python-zarr.
#[derive(Clone)]
pub(crate) enum Selection {
    Subset(ArraySubset),
    Coords(Vec<u64>),
}

impl Selection {
    pub(crate) fn num_elements(&self) -> u64 {
        match self {
            Selection::Subset(s) => s.num_elements(),
            Selection::Coords(c) => c.len() as u64,
        }
    }

    pub(crate) fn as_subset(&self) -> PyResult<&ArraySubset> {
        match self {
            Selection::Subset(s) => Ok(s),
            Selection::Coords(_) => Err(PyErr::new::<PyValueError, _>(
                "coordinate (vectorized) selections are not supported on this code path".to_string(),
            )),
        }
    }

    pub(crate) fn is_coords(&self) -> bool {
        matches!(self, Selection::Coords(_))
    }
}

#[derive(Clone)]
#[gen_stub_pyclass]
#[pyclass]
pub(crate) struct ChunkItem {
    pub key: StoreKey,
    pub chunk_subset: Selection,
    pub subset: Selection,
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
        chunk_subset: Vec<Bound<'_, pyo3::PyAny>>,
        chunk_shape: Vec<u64>,
        subset: Vec<Bound<'_, pyo3::PyAny>>,
        shape: Vec<u64>,
    ) -> PyResult<Self> {
        let num_elements = chunk_shape.iter().product();
        let shape_nonzero_u64 = to_nonzero_u64_vec(shape)?;
        let chunk_shape_nonzero_u64 = to_nonzero_u64_vec(chunk_shape)?;
        let chunk_subset = parse_selection(&chunk_subset, &chunk_shape_nonzero_u64)?;
        let subset = parse_selection(&subset, &shape_nonzero_u64)?;
        // Check that subset and chunk_subset have the same number of elements.
        // This permits broadcasting of a constant input.
        if subset.num_elements() != chunk_subset.num_elements() && subset.num_elements() > 1 {
            return Err(PyErr::new::<PyIndexError, _>(format!(
                "the size of the chunk subset ({}) and input/output subset ({}) are incompatible",
                chunk_subset.num_elements(),
                subset.num_elements(),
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

/// Parse a python selection (a list whose entries are each a `slice` or a 1-D
/// integer numpy array) into a [`Selection`].
///
/// - all-slices  -> `Subset` (the contiguous fast path)
/// - a single 1-D int64 array -> `Coords` (native vectorized indexing)
///
/// Anything else (e.g. mixed slices + arrays across >1 dim) is rejected so the
/// python wrapper falls back to zarr-python.
fn parse_selection(
    selection: &[Bound<'_, pyo3::PyAny>],
    shape: &[NonZeroU64],
) -> PyResult<Selection> {
    if selection.is_empty() {
        return Ok(Selection::Subset(ArraySubset::new_with_shape(vec![
            1;
            shape.len()
        ])));
    }

    // 1-D coordinate selection: exactly one entry and it is an integer array.
    if selection.len() == 1 {
        if let Ok(arr) = selection[0].downcast::<PyArray1<i64>>() {
            if !arr.is_c_contiguous() {
                return Err(PyErr::new::<PyValueError, _>(
                    "coordinate index array must be C-contiguous".to_string(),
                ));
            }
            let readonly = arr.readonly();
            let slice = readonly.as_slice()?;
            let coords: Vec<u64> = slice
                .iter()
                .map(|&v| u64::try_from(v))
                .collect::<Result<_, _>>()
                .map_py_err::<PyValueError>()?;
            return Ok(Selection::Coords(coords));
        }
    }

    // Otherwise every entry must be a slice.
    let mut chunk_ranges = Vec::with_capacity(selection.len());
    for (entry, &dim) in selection.iter().zip(shape) {
        let py_slice = entry.downcast::<PySlice>().map_err(|_| {
            PyErr::new::<PyValueError, _>(
                "unsupported selection entry: expected a slice or a single 1-D int array"
                    .to_string(),
            )
        })?;
        chunk_ranges.push(slice_to_range(py_slice, isize::try_from(dim.get())?)?);
    }
    Ok(Selection::Subset(ArraySubset::new_with_ranges(&chunk_ranges)))
}
