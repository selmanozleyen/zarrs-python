//! fsspec's `ReferenceFileSystem` (kerchunk references) with in-memory references to local files.
//!
//! Each reference is decoded by fsspec itself (`ReferenceFileSystem._cat_common`, which handles
//! inline, base64 and `[url]` / `[url, offset, length]` values). The bytes are then
//! read by zarrs' `ReferenceStorageAdapter` over a `FilesystemStore` rooted at `/`, so `direct_io`
//! and the read pool apply as they do for `LocalStore`.

use std::{collections::HashMap, sync::Arc};

use pyo3::{
    Bound, PyAny, PyErr, PyResult,
    exceptions::PyTypeError,
    types::{PyAnyMethods, PyBytes, PyBytesMethods, PyDict, PyDictMethods},
};
use zarrs::storage::{
    StoreKey,
    storage_adapter::reference::{Reference, ReferenceStorageAdapter},
};

use super::{FilesystemStoreConfig, ReadableWritableStorage};
use crate::utils::PyErrExt;

#[derive(Debug, Clone)]
pub struct ReferenceStoreConfig {
    pub filesystem: FilesystemStoreConfig,
    references: HashMap<StoreKey, Reference>,
}

fn unsupported(what: &str) -> PyErr {
    PyErr::new::<PyTypeError, _>(format!(
        "zarrs-python does not support ReferenceFileSystem (FsspecStore) stores with {what}"
    ))
}

impl ReferenceStoreConfig {
    /// Read the references of `fs` under `path`, the `FsspecStore`'s root in it.
    ///
    /// Any reference this cannot resolve is a `TypeError`, so zarrs-python falls back to
    /// zarr-python, which reads (or rejects) it as fsspec does.
    pub fn new(fs: &Bound<'_, PyAny>, path: &str) -> PyResult<Self> {
        Self::read(fs, path).map_err(|err| {
            if err.is_instance_of::<PyTypeError>(fs.py()) {
                err
            } else {
                unsupported(&format!("references it cannot resolve ({err})"))
            }
        })
    }

    fn read(fs: &Bound<'_, PyAny>, path: &str) -> PyResult<Self> {
        let py = fs.py();
        let refs = fs.getattr("references")?;
        let refs = refs
            .cast::<PyDict>()
            .map_err(|_| unsupported("lazy (parquet) references"))?;
        let split_protocol = py.import("fsspec.core")?.getattr("split_protocol")?;
        let strip_local = py
            .import("fsspec.implementations.local")?
            .getattr("LocalFileSystem")?
            .getattr("_strip_protocol")?;
        let fss = fs.getattr("fss")?;
        // As zarr's `_dereference_path`: only a trailing `/` is dropped from the root
        let prefix = path.trim_end_matches('/');

        let mut references = HashMap::with_capacity(refs.len());
        for name in refs.keys() {
            let name: String = name.extract()?;
            let key = if prefix.is_empty() {
                name.as_str()
            } else if let Some(key) = name
                .strip_prefix(prefix)
                .and_then(|key| key.strip_prefix('/'))
            {
                key
            } else {
                continue;
            };
            let key = StoreKey::new(key).map_py_err::<PyTypeError>()?;

            let (part, start, end): (Bound<'_, PyAny>, Option<u64>, Option<u64>) =
                fs.call_method1("_cat_common", (&name,))?.extract()?;
            if let Ok(bytes) = part.cast::<PyBytes>() {
                references.insert(key, Reference::Inline(bytes.as_bytes().to_vec().into()));
                continue;
            }
            let url: String = part.extract()?;
            let (protocol, _): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                split_protocol.call1((&url,))?.extract()?;
            let target_fs = fss.call_method1("get", (&protocol,))?;
            if target_fs.is_none() {
                return Err(unsupported(&format!("references to {protocol} files")));
            }
            let target_protocol = target_fs.getattr("protocol")?;
            let protocols: Vec<String> = match target_protocol.extract::<String>() {
                Ok(protocol) => vec![protocol],
                Err(_) => target_protocol.extract()?,
            };
            if !protocols.iter().any(|p| p == "file" || p == "local") {
                return Err(unsupported(&format!(
                    "references to {target_protocol} files"
                )));
            }
            let target: String = strip_local.call1((&url,))?.extract()?;
            let target =
                StoreKey::new(target.trim_start_matches('/')).map_py_err::<PyTypeError>()?;
            let reference = match (start, end) {
                (Some(offset), Some(end)) => Reference::Range {
                    target,
                    offset,
                    length: end
                        .checked_sub(offset)
                        .ok_or_else(|| unsupported("a reference of negative size"))?,
                },
                _ => Reference::Whole(target),
            };
            references.insert(key, reference);
        }
        Ok(Self {
            filesystem: FilesystemStoreConfig::new("/".to_string()),
            references,
        })
    }
}

impl TryInto<ReadableWritableStorage> for &ReferenceStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<ReadableWritableStorage, Self::Error> {
        let inner: ReadableWritableStorage = (&self.filesystem).try_into()?;
        Ok(Arc::new(ReferenceStorageAdapter::new(
            inner,
            self.references.clone(),
        )))
    }
}
