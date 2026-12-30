use pyo3::ffi::c_str;

use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use crate::CodecPipelineImpl;

#[test]
fn test_output_bytes_empty() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let arr: Bound<'_, PyArrayDyn<u8>> = PyModule::from_code(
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

        let mut borrow = arr.try_readwrite().unwrap();
        let slice = CodecPipelineImpl::output_bytes(&mut borrow)?;
        assert!(slice.is_empty());
        Ok(())
    })
}
