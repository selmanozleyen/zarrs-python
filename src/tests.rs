use pyo3::ffi::c_str;

use numpy::{PyArrayDescrMethods as _, PyUntypedArray, PyUntypedArrayMethods as _};
use pyo3::prelude::*;

use crate::CodecPipelineImpl;

#[test]
fn test_nparray_to_unsafe_cell_slice_empty() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let arr: Bound<'_, PyUntypedArray> = PyModule::from_code(
            py,
            c_str!(
                "def empty_array():
                import numpy as np
                return np.empty(0, dtype=np.uint8)"
            ),
            c_str!(""),
            c_str!(""),
        )?
        .getattr("empty_array")?
        .call0()?
        .extract()?;

        let element_size = arr.dtype().itemsize();
        let slice = CodecPipelineImpl::nparray_to_unsafe_cell_slice(&arr, element_size)?;
        assert!(slice.is_empty());
        Ok(())
    })
}

/// Each item's boxes as (shard box start, shard box shape, output box start).
#[allow(clippy::type_complexity)]
fn boxes_of(
    handle: &crate::chunk_item::ChunkItems,
) -> Vec<(String, Vec<(Vec<u64>, Vec<u64>, Vec<u64>)>)> {
    handle
        .as_slice()
        .iter()
        .map(|i| {
            let boxes = i
                .boxes
                .iter()
                .map(|(c, o)| (c.start().to_vec(), c.shape().to_vec(), o.start().to_vec()))
                .collect();
            (i.key.as_str().to_string(), boxes)
        })
        .collect()
}

/// A shard's selection is one item: the product of each axis's runs, as boxes of the shard.
#[test]
fn test_push_box_is_the_product_of_the_axes_runs() -> PyResult<()> {
    use numpy::{PyArray1, PyArrayMethods as _};

    Python::initialize();
    Python::attach(|py| {
        let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
        let mut handle = crate::chunk_item::ChunkItems::new();
        // A shard of 8 x 6: rows 6 and 1..3 (out of order), every column, out to a 3 x 6 output.
        handle.push_box(
            "c/0/0",
            vec![8, 6],
            vec![3, 6],
            vec![
                (a(&[6, 1]), a(&[1, 2]), a(&[2, 0])),
                (a(&[0]), a(&[6]), a(&[0])),
            ],
        )?;
        assert_eq!(
            boxes_of(&handle),
            vec![(
                "c/0/0".into(),
                vec![
                    (vec![1, 0], vec![2, 6], vec![0, 0]),
                    (vec![6, 0], vec![1, 6], vec![2, 0])
                ]
            )]
        );
        Ok(())
    })
}

/// Runs that continue each other in both the shard and the output are one run.
#[test]
fn test_push_box_joins_runs_that_continue_each_other() -> PyResult<()> {
    use numpy::{PyArray1, PyArrayMethods as _};

    Python::initialize();
    Python::attach(|py| {
        let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
        let mut handle = crate::chunk_item::ChunkItems::new();
        // Rows 4, 2, 3 to output rows 2, 0, 1: one run 2..5. Columns 0 and 2: two runs.
        handle.push_box(
            "c/0/1",
            vec![8, 8],
            vec![3, 2],
            vec![
                (a(&[4, 2, 3]), a(&[1, 1, 1]), a(&[2, 0, 1])),
                (a(&[0, 2]), a(&[1, 1]), a(&[0, 1])),
            ],
        )?;
        assert_eq!(
            boxes_of(&handle),
            vec![(
                "c/0/1".into(),
                vec![
                    (vec![2, 0], vec![3, 1], vec![0, 0]),
                    (vec![2, 2], vec![3, 1], vec![0, 1])
                ]
            )]
        );
        Ok(())
    })
}
