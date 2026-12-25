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
    /// The runs the item reads, in order, each a box of the chunk and the box of the output it
    /// fills. Empty for an item that reads `chunk_subset` into `subset`.
    pub runs: Vec<(ArraySubset, ArraySubset)>,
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
            runs: Vec::new(),
        })
    }

    /// The items of a read of `indices` along `axis` of a chunk, cut into runs of consecutive
    /// indices, each a box of the chunk and the box of the output it fills.
    ///
    /// The runs are one item if they fill its output box in order, which they do when every axis
    /// before `axis` reads one element; otherwise each run is an item.
    ///
    /// `chunk_subset` and `subset` are the boxes of the chunk and of the output the read spans.
    /// Along `axis`, every index must lie in `chunk_subset` and `subset` must hold one element
    /// per index; the other axes are read whole, so they must have the same length in both.
    ///
    /// Each run fills the next positions of `subset` along `axis`, so the output boxes never
    /// overlap, which `retrieve_chunks_and_apply_index` relies on to write them in parallel.
    /// Indices in any order are cut correctly; a repeated index starts a new run.
    ///
    /// An index outside `chunk_subset` raises `IndexError`: a caller that falls back for such a
    /// selection checks the indices first.
    #[staticmethod]
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn runs(
        key: String,
        chunk_subset: Vec<Bound<'_, PySlice>>,
        chunk_shape: Vec<u64>,
        subset: Vec<Bound<'_, PySlice>>,
        shape: Vec<u64>,
        axis: usize,
        indices: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<Self>> {
        let key = StoreKey::new(key).map_py_err::<PyValueError>()?;
        let num_elements = chunk_shape.iter().product();
        let chunk_shape = to_nonzero_u64_vec(chunk_shape)?;
        let array_shape = to_nonzero_u64_vec(shape)?;
        let chunk_ranges = selection_to_array_subset(&chunk_subset, &chunk_shape)?.to_ranges();
        let out_ranges = selection_to_array_subset(&subset, &array_shape)?.to_ranges();
        let indices = indices.as_array();
        if axis >= chunk_ranges.len() || chunk_ranges.len() != out_ranges.len() {
            return Err(PyIndexError::new_err(format!(
                "axis {axis} is not an axis of both the chunk subset and the output subset"
            )));
        }
        for (dim, (chunk_range, out_range)) in chunk_ranges.iter().zip(&out_ranges).enumerate() {
            let expected = if dim == axis {
                indices.len() as u64
            } else {
                chunk_range.end - chunk_range.start
            };
            if out_range.end - out_range.start != expected {
                return Err(PyIndexError::new_err(format!(
                    "the output subset holds {} elements along axis {dim}, the read {expected}",
                    out_range.end - out_range.start
                )));
            }
        }

        let in_chunk = chunk_ranges[axis].clone();
        let mut runs = Vec::new();
        // The first index of the current run, and its position in `indices`.
        let mut run = None;
        for (position, &index) in indices.iter().enumerate() {
            let index = u64::try_from(index)
                .ok()
                .filter(|index| in_chunk.contains(index))
                .ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "index {index} is outside {in_chunk:?} along axis {axis}"
                    ))
                })?;
            let (lo, first) = *run.get_or_insert((index, position));
            let continues = indices
                .get(position + 1)
                .is_some_and(|&next| u64::try_from(next).ok() == index.checked_add(1));
            if continues {
                continue;
            }
            let len = (position + 1 - first) as u64;
            let mut chunk_box = chunk_ranges.clone();
            chunk_box[axis] = lo..lo + len;
            let mut out_box = out_ranges.clone();
            let out_lo = out_ranges[axis].start + first as u64;
            out_box[axis] = out_lo..out_lo + len;
            runs.push((
                ArraySubset::new_with_ranges(&chunk_box),
                ArraySubset::new_with_ranges(&out_box),
            ));
            run = None;
        }

        let item = |chunk_subset, subset, runs| Self {
            key: key.clone(),
            chunk_subset,
            subset,
            shape: chunk_shape.clone(),
            num_elements,
            array_shape: array_shape.clone(),
            runs,
        };
        let stacked = chunk_ranges[..axis]
            .iter()
            .all(|range| range.end - range.start == 1);
        if stacked && runs.len() > 1 {
            // The box of the chunk the runs span
            let mut span = chunk_ranges.clone();
            span[axis] = runs
                .iter()
                .map(|(chunk_box, _)| chunk_box.start()[axis])
                .min()
                .unwrap_or_default()
                ..runs
                    .iter()
                    .map(|(chunk_box, _)| chunk_box.end_exc()[axis])
                    .max()
                    .unwrap_or_default();
            Ok(vec![item(
                ArraySubset::new_with_ranges(&span),
                ArraySubset::new_with_ranges(&out_ranges),
                runs,
            )])
        } else {
            Ok(runs
                .into_iter()
                .map(|(chunk_box, out_box)| item(chunk_box, out_box, Vec::new()))
                .collect())
        }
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
