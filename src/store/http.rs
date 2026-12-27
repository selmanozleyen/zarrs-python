use std::collections::HashMap;

use pyo3::{Bound, PyAny, PyResult, exceptions::PyValueError};
use std::sync::Arc;
use zarrs::storage::AsyncReadableWritableListableStorage;

#[derive(Debug, Clone)]
pub struct HttpStoreConfig {
    pub endpoint: String,
}

impl HttpStoreConfig {
    pub fn new(path: &str, storage_options: &HashMap<String, Bound<'_, PyAny>>) -> PyResult<Self> {
        if !storage_options.is_empty() {
            for storage_option in storage_options.keys() {
                match storage_option.as_str() {
                    // TODO: Add support for other storage options
                    "asynchronous" => {}
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "Unsupported storage option for HTTPFileSystem: {storage_option}"
                        )));
                    }
                }
            }
        }

        Ok(Self {
            endpoint: path.to_string(),
        })
    }
}

impl HttpStoreConfig {
    pub fn open(&self) -> PyResult<AsyncReadableWritableListableStorage> {
        let builder = opendal::services::Http::default().endpoint(&self.endpoint);
        let operator = opendal::Operator::new(builder)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .finish();
        Ok(Arc::new(zarrs_opendal::AsyncOpendalStore::new(operator)))
    }
}
