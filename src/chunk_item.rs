use std::num::NonZeroU64;

use numpy::PyReadonlyArray1;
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
    /// Chunk-local rows (axis 0) of a sorted integer selection, strictly increasing and inside
    /// `chunk_subset`'s axis-0 range; `chunk_subset` is then their bounding box.
    pub rows: Option<Vec<u64>>,
}

impl ChunkItem {
    /// The selection as one chunk box per run of consecutive rows, in output order.
    pub fn row_runs(&self) -> Option<Vec<ArraySubset>> {
        let rows = self.rows.as_ref()?;
        let mut ranges: Vec<std::ops::Range<u64>> = self.chunk_subset.to_ranges();
        let mut runs = Vec::new();
        let mut start = 0;
        for i in 1..=rows.len() {
            if i == rows.len() || rows[i] != rows[i - 1] + 1 {
                ranges[0] = rows[start]..rows[i - 1] + 1;
                runs.push(ArraySubset::new_with_ranges(&ranges));
                start = i;
            }
        }
        Some(runs)
    }

    /// One item per run of consecutive rows, each an ordinary chunk box; others unchanged.
    pub fn into_runs(self) -> Vec<ChunkItem> {
        let Some(runs) = self.row_runs() else {
            return vec![self];
        };
        let mut out_ranges = self.subset.to_ranges();
        let mut out_start = out_ranges[0].start;
        runs.into_iter()
            .map(|run| {
                let n = run.shape()[0];
                out_ranges[0] = out_start..out_start + n;
                out_start += n;
                ChunkItem {
                    chunk_subset: run,
                    subset: ArraySubset::new_with_ranges(&out_ranges),
                    rows: None,
                    ..self.clone()
                }
            })
            .collect()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ChunkItem {
    #[new]
    #[pyo3(signature = (key, chunk_subset, chunk_shape, subset, shape, rows=None))]
    #[allow(clippy::needless_pass_by_value)]
    fn new(
        key: String,
        chunk_subset: Vec<Bound<'_, PySlice>>,
        chunk_shape: Vec<u64>,
        subset: Vec<Bound<'_, PySlice>>,
        shape: Vec<u64>,
        rows: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let num_elements = chunk_shape.iter().product();
        let shape_nonzero_u64 = to_nonzero_u64_vec(shape)?;
        let chunk_shape_nonzero_u64 = to_nonzero_u64_vec(chunk_shape)?;
        let chunk_subset = selection_to_array_subset(&chunk_subset, &chunk_shape_nonzero_u64)?;
        let subset = selection_to_array_subset(&subset, &shape_nonzero_u64)?;
        let rows = rows
            .map(|rows| -> PyResult<Vec<u64>> {
                let rows = rows.as_slice().map_py_err::<PyValueError>()?;
                let axis0 = chunk_subset.to_ranges()[0].clone();
                let ok = rows.windows(2).all(|w| w[0] < w[1])
                    && rows
                        .first()
                        .is_some_and(|&r| r >= 0 && r as u64 == axis0.start)
                    && rows.last().is_some_and(|&r| r as u64 + 1 == axis0.end);
                if !ok {
                    return Err(PyErr::new::<PyIndexError, _>(
                        "rows must be strictly increasing and span the chunk subset's axis 0",
                    ));
                }
                Ok(rows.iter().map(|&r| r as u64).collect())
            })
            .transpose()?;
        // Elements the chunk side selects: the rows' boxes, else the whole chunk subset.
        let selected = match &rows {
            Some(rows) => {
                let per_row = chunk_subset.shape()[1..].iter().product::<u64>();
                rows.len() as u64 * per_row
            }
            None => chunk_subset.num_elements(),
        };
        // Check that subset and chunk_subset have the same number of elements.
        // This permits broadcasting of a constant input.
        if subset.num_elements() != selected && subset.num_elements() > 1 {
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
            rows,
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
