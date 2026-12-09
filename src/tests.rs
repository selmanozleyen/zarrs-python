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

/// The raw path copies stored bytes verbatim, so it needs them in this machine's order.
#[test]
fn test_raw_is_refused_for_a_foreign_byte_order() {
    let meta = |inner: &str| {
        format!(
            r#"{{"codecs":[{{"name":"sharding_indexed","configuration":{{"codecs":[{inner}]}}}}]}}"#
        )
    };
    let bytes_with = |endian: &str| {
        meta(&format!(
            r#"{{"name":"bytes","configuration":{{"endian":"{endian}"}}}}"#
        ))
    };

    assert_eq!(
        crate::inner_chunk_is_raw(&bytes_with("little")),
        cfg!(target_endian = "little")
    );
    assert_eq!(
        crate::inner_chunk_is_raw(&bytes_with("big")),
        cfg!(target_endian = "big")
    );
    // No `endian` means little.
    assert_eq!(
        crate::inner_chunk_is_raw(&meta(r#"{"name":"bytes"}"#)),
        cfg!(target_endian = "little")
    );
    assert!(!crate::inner_chunk_is_raw(&meta(
        r#"{"name":"bytes"},{"name":"crc32c"}"#
    )));
    assert!(!crate::inner_chunk_is_raw(&meta(r#"{"configuration":{}}"#)));
}

/// Each item's boxes as (chunk box start, chunk box shape, output box start).
#[allow(clippy::type_complexity)]
fn boxes_of(handle: &crate::chunk_item::ChunkItems) -> Vec<(String, Vec<(Vec<u64>, Vec<u64>, Vec<u64>)>)> {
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

/// A box on two axes: one item per inner chunk it meets, its box in the chunk and in the output.
#[test]
fn test_push_box_splits_every_axis_at_inner_chunks() -> PyResult<()> {
    use numpy::{PyArray1, PyArrayMethods as _};

    Python::initialize();
    Python::attach(|py| {
        let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
        let mut handle = crate::chunk_item::ChunkItems::new();
        // A shard of 8 x 8 in inner chunks of 4 x 4: rows 2..6 cross a seam, columns 1..3 do
        // not; the output is 4 x 2.
        handle.push_box(
            "c/0/1",
            vec![8, 8],
            vec![4, 4],
            vec![4, 2],
            vec![a(&[2]), a(&[1])],
            vec![a(&[4]), a(&[2])],
            vec![a(&[0]), a(&[0])],
        )?;
        assert_eq!(
            boxes_of(&handle),
            vec![
                ("c/0/1".into(), vec![(vec![2, 1], vec![2, 2], vec![0, 0])]),
                ("c/0/1".into(), vec![(vec![0, 1], vec![2, 2], vec![2, 0])]),
            ]
        );
        Ok(())
    })
}

/// A full-width box: one box per inner chunk, whose rows zarrs reads as one run.
#[test]
fn test_push_box_folds_whole_trailing_axes_into_the_run() -> PyResult<()> {
    use numpy::{PyArray1, PyArrayMethods as _};

    Python::initialize();
    Python::attach(|py| {
        let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
        let mut handle = crate::chunk_item::ChunkItems::new();
        // A shard of 8 x 6 in inner chunks of 4 x 6: rows 1..3 and row 6, every column, out
        // to a 3 x 6 output.
        handle.push_box(
            "c/0/0",
            vec![8, 6],
            vec![4, 6],
            vec![3, 6],
            vec![a(&[1, 6]), a(&[0])],
            vec![a(&[2, 1]), a(&[6])],
            vec![a(&[0, 2]), a(&[0])],
        )?;
        assert_eq!(
            boxes_of(&handle),
            vec![
                ("c/0/0".into(), vec![(vec![1, 0], vec![2, 6], vec![0, 0])]),
                ("c/0/0".into(), vec![(vec![2, 0], vec![1, 6], vec![2, 0])]),
            ]
        );
        // zarrs folds the whole trailing axis: two full rows are one run of 12.
        let (chunk_box, _) = &handle.as_slice()[0].boxes[0];
        let runs = zarrs::array::chunk_grid::api::iterators::ContiguousLinearisedIndices::new(
            chunk_box,
            &[4, 6],
        )
        .expect("in the chunk");
        assert_eq!(runs.iter().collect::<Vec<_>>(), vec![(6, 12)]);
        Ok(())
    })
}

/// Runs over two shards in one call: each piece lands in its shard's key, at its place in
/// the output, the shards' boxes built the way `push_box` builds one.
#[test]
fn test_push_runs_splits_runs_per_shard_in_one_call() -> PyResult<()> {
    use numpy::{PyArray1, PyArrayMethods as _};

    Python::initialize();
    Python::attach(|py| {
        let a = |v: &[i64]| PyArray1::from_slice(py, v).readonly();
        let mut handle = crate::chunk_item::ChunkItems::new();
        // Shards of 8 x 8 in inner chunks of 4 x 4. Rows 6..10 cross the shard seam at 8;
        // columns 9..11 are in shard 1. Output is 4 x 2.
        handle.push_runs(
            vec!["c/0/1".to_string(), "c/1/1".to_string()],
            vec![a(&[0, 1]), a(&[1])],
            vec![a(&[6]), a(&[9])],
            vec![a(&[4]), a(&[2])],
            vec![8, 8],
            vec![4, 4],
        )?;
        assert_eq!(
            boxes_of(&handle),
            vec![
                // Shard 0, inner chunk rows 4..8: rows 6, 7 at columns 1..3 -> output rows 0, 1.
                ("c/0/1".into(), vec![(vec![2, 1], vec![2, 2], vec![0, 0])]),
                // Shard 1, inner chunk rows 0..4: rows 0, 1 -> output rows 2, 3.
                ("c/1/1".into(), vec![(vec![0, 1], vec![2, 2], vec![2, 0])]),
            ]
        );
        Ok(())
    })
}

/// An unsharded `bytes`-only array is raw too; a compressed one is not.
#[test]
fn test_unsharded_bytes_is_raw() {
    let meta = |codecs: &str| format!(r#"{{"codecs":[{codecs}]}}"#);
    assert_eq!(
        crate::inner_chunk_is_raw(&meta(r#"{"name":"bytes"}"#)),
        cfg!(target_endian = "little")
    );
    assert!(!crate::inner_chunk_is_raw(&meta(
        r#"{"name":"bytes"},{"name":"zstd"}"#
    )));
}

/// Few runs, or long ones, are read as byte ranges; many short ones read the whole chunk.
#[test]
fn test_read_runs_raw() {
    // 4 runs of 128 KiB (u16, 65536 elements): long runs.
    assert!(crate::read_decode::read_runs_raw(4, 4 * 65536, 2));
    // 4 runs of 1 KiB: short runs, past RAW_MAX_READS.
    assert!(!crate::read_decode::read_runs_raw(4, 4 * 512, 2));
    // 2 short runs: within RAW_MAX_READS.
    assert!(crate::read_decode::read_runs_raw(2, 2 * 512, 2));
}
