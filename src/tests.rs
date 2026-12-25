use std::ops::Range;

use pyo3::ffi::c_str;

use numpy::{PyArray1, PyArrayMethods as _, PyUntypedArray};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PySlice;

use crate::CodecPipelineImpl;
use crate::chunk_item::ChunkItem;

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

        let slice = CodecPipelineImpl::nparray_to_unsafe_cell_slice(&arr)?;
        assert!(slice.is_empty());
        Ok(())
    })
}

/// Each item's box of the chunk and box of the output.
type Boxes = Vec<(Vec<Range<u64>>, Vec<Range<u64>>)>;

fn runs_boxes(items: &[ChunkItem]) -> Boxes {
    items
        .iter()
        .map(|item| (item.chunk_subset.to_ranges(), item.subset.to_ranges()))
        .collect()
}

/// The runs of an item that reads several.
fn item_runs(item: &ChunkItem) -> Boxes {
    item.runs
        .iter()
        .map(|(chunk_box, out_box)| (chunk_box.to_ranges(), out_box.to_ranges()))
        .collect()
}

#[test]
fn test_chunk_item_runs_cuts_runs_and_keeps_repeats_apart() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        // Rows 1, 2, 3, 3, 5 and columns 1..3 of an 8x4 chunk, into rows 10..15 of a 20x2 output:
        // runs along the first axis, one item that spans them.
        let items = ChunkItem::runs(
            "c/0/0".to_string(),
            vec![PySlice::new(py, 1, 6, 1), PySlice::new(py, 1, 3, 1)],
            vec![8, 4],
            vec![PySlice::new(py, 10, 15, 1), PySlice::new(py, 0, 2, 1)],
            vec![20, 2],
            0,
            PyArray1::from_vec(py, vec![1_i64, 2, 3, 3, 5]).readonly(),
        )?;
        assert_eq!(
            runs_boxes(&items),
            vec![(vec![1..6, 1..3], vec![10..15, 0..2])]
        );
        assert_eq!(
            item_runs(&items[0]),
            vec![
                (vec![1..4, 1..3], vec![10..13, 0..2]),
                (vec![3..4, 1..3], vec![13..14, 0..2]),
                (vec![5..6, 1..3], vec![14..15, 0..2]),
            ]
        );

        // Along the last axis of one row the runs still fill the output in order: one item.
        let items = ChunkItem::runs(
            "c/0/0".to_string(),
            vec![PySlice::new(py, 4, 5, 1), PySlice::new(py, 0, 3, 1)],
            vec![8, 4],
            vec![PySlice::new(py, 0, 1, 1), PySlice::new(py, 3, 5, 1)],
            vec![2, 5],
            1,
            PyArray1::from_vec(py, vec![0_i64, 2]).readonly(),
        )?;
        assert_eq!(
            runs_boxes(&items),
            vec![(vec![4..5, 0..3], vec![0..1, 3..5])]
        );
        assert_eq!(
            item_runs(&items[0]),
            vec![
                (vec![4..5, 0..1], vec![0..1, 3..4]),
                (vec![4..5, 2..3], vec![0..1, 4..5]),
            ]
        );

        // Along the last axis of rows 4..6 they do not: one item per run.
        let items = ChunkItem::runs(
            "c/0/0".to_string(),
            vec![PySlice::new(py, 4, 6, 1), PySlice::new(py, 0, 3, 1)],
            vec![8, 4],
            vec![PySlice::new(py, 0, 2, 1), PySlice::new(py, 3, 5, 1)],
            vec![2, 5],
            1,
            PyArray1::from_vec(py, vec![0_i64, 2]).readonly(),
        )?;
        assert_eq!(
            runs_boxes(&items),
            vec![
                (vec![4..6, 0..1], vec![0..2, 3..4]),
                (vec![4..6, 2..3], vec![0..2, 4..5]),
            ]
        );
        Ok(())
    })
}

#[test]
fn test_chunk_item_runs_refuses_what_it_cannot_cut() {
    Python::initialize();
    Python::attach(|py| {
        let runs = |chunk: (isize, isize), out: (isize, isize), indices: Vec<i64>| {
            ChunkItem::runs(
                "c/0/0".to_string(),
                vec![
                    PySlice::new(py, chunk.0, chunk.1, 1),
                    PySlice::new(py, 0, 4, 1),
                ],
                vec![8, 4],
                vec![PySlice::new(py, out.0, out.1, 1), PySlice::new(py, 0, 4, 1)],
                vec![20, 4],
                0,
                PyArray1::from_vec(py, indices).readonly(),
            )
        };
        let is_index_error = |result: PyResult<Vec<ChunkItem>>| {
            result.is_err_and(|err| err.is_instance_of::<PyIndexError>(py))
        };
        assert!(
            is_index_error(runs((1, 4), (0, 3), vec![1, 2, 4])),
            "outside the span"
        );
        assert!(
            is_index_error(runs((0, 8), (0, 3), vec![-1, 2, 3])),
            "negative"
        );
        assert!(
            is_index_error(runs((1, 4), (0, 2), vec![1, 2, 3])),
            "output too short"
        );
        assert!(runs((1, 4), (0, 3), vec![1, 2, 3]).is_ok());
    });
}
