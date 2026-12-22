use std::num::NonZeroU64;

use itertools::{Itertools as _, izip};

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

/// One axis's runs of a shard: `(shard start, length, output start)`.
type Run = (u64, u64, u64);
type AxisRuns<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
);

/// One shard of a read: its boxes, each a box of the shard and the box of the output it lands in.
pub(crate) struct ReadItem {
    pub key: StoreKey,
    pub shard_shape: Vec<NonZeroU64>,
    pub boxes: Vec<(ArraySubset, ArraySubset)>,
}

/// A batch of read items, built and held in Rust.
#[gen_stub_pyclass]
#[pyclass]
pub(crate) struct ChunkItems {
    /// The shape of the output every item writes into.
    output_shape: Option<Vec<u64>>,
    items: Vec<ReadItem>,
}

#[gen_stub_pymethods]
#[pymethods]
impl ChunkItems {
    #[new]
    pub(crate) fn new() -> Self {
        Self {
            output_shape: None,
            items: Vec::new(),
        }
    }

    /// The number of read items pushed so far.
    fn __len__(&self) -> usize {
        self.items.len()
    }

    /// Push one shard's orthogonal selection: per axis, runs `lo[r]..lo[r] + len[r]` of the
    /// shard, each written from output offset `out[r]` on. The runs need not be sorted or
    /// adjacent, so an index array in any order is a run per index (or per consecutive group).
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn push_box(
        &mut self,
        key: &str,
        shard_shape: Vec<u64>,
        out_shape: Vec<u64>,
        runs: Vec<AxisRuns<'_>>,
    ) -> PyResult<()> {
        let rank = shard_shape.len();
        if rank == 0 || [out_shape.len(), runs.len()] != [rank; 2] {
            return Err(PyErr::new::<PyValueError, _>(
                "one output extent and run triple per axis",
            ));
        }
        if self.output_shape.get_or_insert_with(|| out_shape.clone()) != &out_shape {
            return Err(PyErr::new::<PyValueError, _>(
                "every item of a read writes into one output shape",
            ));
        }
        let mut axes: Vec<Vec<Run>> = Vec::with_capacity(rank);
        for (k, (&shard, &out_extent, (lo, len, out))) in
            izip!(&shard_shape, &out_shape, runs).enumerate()
        {
            let (los, lens, outs) = (lo.as_array(), len.as_array(), out.as_array());
            if los.len() != lens.len() || los.len() != outs.len() {
                return Err(PyErr::new::<PyValueError, _>(
                    "one length and output per run",
                ));
            }
            let runs = izip!(los.iter(), lens.iter(), outs.iter())
                .map(|(&l, &n, &o)| Ok((non_negative(l)?, non_negative(n)?, non_negative(o)?)));
            let runs = join_runs(k, runs, shard, out_extent)?;
            if runs.is_empty() {
                return Ok(());
            }
            axes.push(runs);
        }
        // Every box of the shard: the product of each axis's runs.
        let boxes = axes
            .iter()
            .map(|runs| runs.iter())
            .multi_cartesian_product()
            .map(|runs| {
                let (start, shape, out): (Vec<u64>, Vec<u64>, Vec<u64>) =
                    runs.into_iter().copied().multiunzip();
                (
                    ArraySubset::new_with_start_shape(start, shape.clone())
                        .expect("one start and one extent per axis"),
                    ArraySubset::new_with_start_shape(out, shape)
                        .expect("one start and one extent per axis"),
                )
            })
            .collect();
        self.items.push(ReadItem {
            key: StoreKey::new(key.to_string()).map_py_err::<PyValueError>()?,
            shard_shape: to_nonzero_u64_vec(shard_shape)?,
            boxes,
        });
        Ok(())
    }
}

fn non_negative(v: i64) -> PyResult<u64> {
    u64::try_from(v).map_err(|_| PyErr::new::<PyValueError, _>(format!("negative run field {v}")))
}

/// One axis's runs `(lo, len, out)`, checked against the shard and the output, sorted, and
/// joined where one continues another in both: zarrs splits a run at inner chunks itself.
fn join_runs(
    axis: usize,
    runs: impl Iterator<Item = PyResult<Run>>,
    shard: u64,
    out_extent: u64,
) -> PyResult<Vec<Run>> {
    let mut joined: Vec<Run> = Vec::new();
    for run in runs {
        let (lo, len, out) = run?;
        if lo.checked_add(len).is_none_or(|end| end > shard) {
            return Err(PyErr::new::<PyIndexError, _>(format!(
                "a run on axis {axis} is past the shard"
            )));
        }
        if out.checked_add(len).is_none_or(|end| end > out_extent) {
            return Err(PyErr::new::<PyIndexError, _>(format!(
                "a run on axis {axis} is past the output extent {out_extent}"
            )));
        }
        if len > 0 {
            joined.push((lo, len, out));
        }
    }
    joined.sort_unstable();
    joined.dedup_by(|&mut (lo, len, out), (prev_lo, prev_len, prev_out)| {
        let continues = *prev_lo + *prev_len == lo && *prev_out + *prev_len == out;
        if continues {
            *prev_len += len;
        }
        continues
    });
    Ok(joined)
}

impl ChunkItems {
    pub(crate) fn as_slice(&self) -> &[ReadItem] {
        &self.items
    }

    /// The shape of the output, `None` before the first item.
    pub(crate) fn output_shape(&self) -> Option<&[u64]> {
        self.output_shape.as_deref()
    }
}
