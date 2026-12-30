use pyo3::ffi::c_str;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;

#[test]
fn test_empty_output_view() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let arr: Bound<'_, PyArray1<u8>> = PyModule::from_code(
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

        let mut view = arr.try_readwrite().unwrap();
        let slice = view.as_slice_mut().unwrap();
        assert!(slice.is_empty());
        Ok(())
    })
}
