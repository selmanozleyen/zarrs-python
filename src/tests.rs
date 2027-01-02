use pyo3::ffi::c_str;

use numpy::PyUntypedArray;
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

        let slice = CodecPipelineImpl::nparray_to_unsafe_cell_slice(&arr)?;
        assert!(slice.is_empty());
        Ok(())
    })
}

#[test]
fn shared_decodes_require_one_inner_chunk_and_adjacent_output() {
    use crate::chunk_item::{
        ChunkItem, can_share_decode, compressed_inner_shape, shared_decode_batches,
    };
    use std::num::NonZeroU64;
    use zarrs::array::ArraySubset;

    let shape_for = |name| {
        let metadata = serde_json::from_value(serde_json::json!({
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [8, 8],
                "codecs": [{"name": "bytes"}, {"name": name}],
                "index_codecs": [{"name": "bytes"}],
                "index_location": "end"
            }
        }))
        .unwrap();
        compressed_inner_shape(&[metadata])
    };
    let inner = shape_for("zstd").unwrap();
    assert_eq!(shape_for("gzip").as_ref(), Some(&inner));
    assert!(shape_for("crc32c").is_none());
    let item = |row, slot| ChunkItem {
        key: zarrs::storage::StoreKey::new("c/0/0").unwrap(),
        chunk_subset: ArraySubset::new_with_ranges(&[row..row + 2, 1..5]),
        subset: ArraySubset::new_with_ranges(&[slot..slot + 2, 1..5]),
        shape: vec![NonZeroU64::new(16).unwrap(); 2],
        array_shape: vec![NonZeroU64::new(10).unwrap(); 2],
        num_elements: 256,
    };
    let items = [item(3, 0), item(0, 2), item(7, 4), item(8, 6), item(10, 8)];
    let sizes = shared_decode_batches(&items, &inner)
        .unwrap()
        .into_iter()
        .map(<[_]>::len)
        .collect::<Vec<_>>();
    assert_eq!(sizes, [2, 1, 2]);
    let mut other = item(0, 2);
    other.key = zarrs::storage::StoreKey::new("c/1/0").unwrap();
    assert!(shared_decode_batches(&[item(3, 0), other], &inner).is_none());
    let a = item(3, 0);
    assert!(can_share_decode(&a, &item(3, 2), &inner));
    assert!(!can_share_decode(&a, &item(7, 2), &inner));
    assert!(!can_share_decode(&a, &item(8, 2), &inner));
    assert!(!can_share_decode(&a, &item(0, 3), &inner));
    assert!(!can_share_decode(&a, &item(0, 1), &inner));
    let mut reshaped = item(0, 2);
    reshaped.chunk_subset = ArraySubset::new_with_ranges(&[0..4, 1..3]);
    assert!(!can_share_decode(&a, &reshaped, &inner));
}

#[test]
fn one_decoder_can_overlap_the_next_fetch() -> PyResult<()> {
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    let readers = crate::concurrency::reader_pool(1).unwrap();
    let (send, recv) = mpsc::channel();
    let recv = Mutex::new(recv);
    crate::concurrency::read_ahead(
        &readers,
        &[0, 1],
        1,
        |&i| {
            assert!(readers.current_thread_index().is_some());
            if i == 1 {
                send.send(()).unwrap();
            }
            Ok(i)
        },
        |&i, bytes| {
            assert_eq!(i, bytes);
            if i == 0 {
                assert!(readers.current_thread_index().is_none());
                recv.lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
            Ok(())
        },
    )
}
