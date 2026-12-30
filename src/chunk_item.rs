use numpy::{PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use std::num::NonZeroU64;

use pyo3::{
    Bound, PyAny, PyErr, PyResult,
    exceptions::{PyIndexError, PyValueError},
    pyclass, pymethods,
    types::{PyAnyMethods, PySlice, PySliceMethods as _},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use zarrs::{array::ArraySubset, storage::StoreKey};

use crate::utils::PyErrExt;
use itertools::{Either, process_results};
use std::sync::Arc;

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

fn chunk_num_elements(shape: &[u64]) -> PyResult<u64> {
    shape
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .ok_or_else(|| PyIndexError::new_err("chunk size overflow"))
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
    pub key: StoreKey,
    pub shape: Vec<NonZeroU64>,
    pub source: ArraySubset,
    pub output: ArraySubset,
    pub indexed: Option<Arc<Indexed>>,
    pub num_elements: u64,
    pub array_shape: Vec<NonZeroU64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl ChunkItem {
    /// One selector per axis. A single integer vector may replace a slice
    /// on the source and, for scattered reads, the same axis of the output.
    #[new]
    #[allow(clippy::needless_pass_by_value)]
    fn new(
        key: String,
        #[gen_stub(override_type(type_repr="typing.Sequence[slice | numpy.typing.NDArray[numpy.int64]]", imports=("typing","numpy","numpy.typing")))]
        chunk_subset: Vec<Bound<'_, PyAny>>,
        chunk_shape: Vec<u64>,
        #[gen_stub(override_type(type_repr="typing.Sequence[slice | numpy.typing.NDArray[numpy.int64]]", imports=("typing","numpy","numpy.typing")))]
        subset: Vec<Bound<'_, PyAny>>,
        shape: Vec<u64>,
    ) -> PyResult<Self> {
        let num_elements = chunk_num_elements(&chunk_shape)?;
        let shape = to_nonzero_u64_vec(shape)?;
        let chunk_shape = to_nonzero_u64_vec(chunk_shape)?;
        let (chunk_subset, source) = parse_selection(&chunk_subset, &chunk_shape)?;
        if source.is_some() && subset.is_empty() {
            return Err(PyIndexError::new_err("missing indexed output dimensions"));
        }
        let (subset, destination) = parse_selection(&subset, &shape)?;
        let key = StoreKey::new(key).map_py_err::<PyValueError>()?;
        let indexed = if let Some((axis, indices)) = source {
            let positions = match destination {
                Some((out_axis, _)) if out_axis != axis => {
                    return Err(PyIndexError::new_err("mismatched integer axes"));
                }
                other => other.map(|(_, positions)| positions),
            };
            if shape.len() != chunk_shape.len() {
                return Err(PyIndexError::new_err("incompatible indexed dimensions"));
            }
            if chunk_subset
                .shape()
                .iter()
                .zip(subset.shape())
                .enumerate()
                .any(|(d, (a, b))| d != axis && a != b)
            {
                return Err(PyIndexError::new_err("indexed selection and output differ"));
            }
            Some(Arc::new(indexed_axis(
                axis,
                &indices,
                positions,
                chunk_shape[axis].get(),
                &subset,
            )?))
        } else {
            if destination.is_some() {
                return Err(PyIndexError::new_err("missing source integer axis"));
            }
            // Permit broadcasting a constant input on writes.
            if subset.num_elements() != chunk_subset.num_elements() && subset.num_elements() > 1 {
                return Err(PyIndexError::new_err(format!(
                    "the size of the chunk subset {chunk_subset} and input/output subset {subset} are incompatible",
                )));
            }
            None
        };
        Ok(Self {
            key,
            shape: chunk_shape,
            source: chunk_subset,
            output: subset,
            indexed,
            num_elements,
            array_shape: shape,
        })
    }
}

fn indexed_axis(
    axis: usize,
    indices: &PyReadonlyArray1<'_, i64>,
    positions: Option<PyReadonlyArray1<'_, i64>>,
    limit: u64,
    subset: &ArraySubset,
) -> PyResult<Indexed> {
    // ndarray views need aligned elements and strides in whole elements.
    for vector in std::iter::once(indices).chain(positions.as_ref()) {
        if !vector.data().is_aligned() || vector.strides()[0] % 8 != 0 {
            return Err(PyIndexError::new_err("unaligned index vector"));
        }
    }
    let mut reverse = false;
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
            reverse = true;
            return false;
        }
        true
    });
    let coordinate = |&i: &i64| u64::try_from(i).unwrap_or(u64::MAX);
    let positions = positions.map(|v| v.as_array().iter().map(coordinate).collect::<Vec<_>>());
    let view = indices.as_array();
    let values = view.iter().map(coordinate);
    let values = if reverse {
        Either::Left(values.rev())
    } else {
        Either::Right(values)
    };
    let (mut first, mut last) = (limit, 0);
    let indices = values
        .inspect(|&i| {
            first = first.min(i);
            last = last.max(i);
        })
        .collect::<Vec<_>>();
    let n = subset.shape()[axis];
    if last >= limit
        || positions
            .as_ref()
            .is_some_and(|v| v.iter().any(|&p| p >= n))
    {
        return Err(PyIndexError::new_err("index outside selection"));
    }
    if positions.as_ref().map_or(n, |v| v.len() as u64) != indices.len() as u64 {
        return Err(PyIndexError::new_err("wrong number of output positions"));
    }
    Ok(Indexed {
        axis,
        indices: Arc::new(indices),
        bounds: first..last + 1,
        positions,
    })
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

type VectorAxis<'py> = (usize, PyReadonlyArray1<'py, i64>);

fn parse_selection<'py>(
    selection: &[Bound<'py, PyAny>],
    shape: &[NonZeroU64],
) -> PyResult<(ArraySubset, Option<VectorAxis<'py>>)> {
    // A broadcast scalar has shape () even when zarr supplies output slices.
    if selection.is_empty()
        || (shape.is_empty()
            && selection
                .iter()
                .all(PyAnyMethods::is_instance_of::<PySlice>))
    {
        return Ok((ArraySubset::new_with_shape(vec![1; shape.len()]), None));
    }
    if selection.len() != shape.len() {
        return Err(PyIndexError::new_err("incompatible selection dimensions"));
    }
    let mut vector = None;
    let ranges = selection
        .iter()
        .zip(shape)
        .enumerate()
        .map(|(axis, (item, len))| {
            if let Ok(slice) = item.cast::<PySlice>() {
                return slice_to_range(slice, isize::try_from(len.get())?);
            }
            if vector.is_some() {
                return Err(PyIndexError::new_err("multiple integer axes"));
            }
            vector = Some((axis, item.extract()?));
            Ok(0..len.get())
        });
    let subset = process_results(ranges, |ranges| ArraySubset::from(ranges))?;
    Ok((subset, vector))
}
