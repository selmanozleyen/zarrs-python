//! fsspec's `ReferenceFileSystem` with in-memory references to local files, decoded by fsspec's
//! `_cat_common` and read by zarrs over a `FilesystemStore` rooted at `/`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use pyo3::{
    Bound, Py, PyAny, PyErr, PyResult, Python,
    exceptions::{PyException, PyTypeError},
    pyclass,
    sync::PyOnceLock,
    types::{PyAnyMethods, PyBytes, PyBytesMethods, PyDict, PyDictMethods},
};
use zarrs::storage::{
    StoreKey,
    storage_adapter::reference::{Reference, ReferenceStorageAdapter},
};

use super::{FilesystemStoreConfig, ReadableWritableStorage};
use crate::utils::PyErrExt;

type References = Arc<HashMap<StoreKey, Reference>>;

#[derive(Debug, Clone)]
pub struct ReferenceStoreConfig {
    pub filesystem: FilesystemStoreConfig,
    references: References,
}

/// The references read from one `ReferenceFileSystem`, per store root, for every array opened on
/// it: reading them is one Python call per reference, ~4 us each.
#[pyclass(frozen)]
struct SharedReferences {
    /// `fs.references` when these were read. They are reused for this dict, or for an equal one:
    /// an unpickled filesystem has a copy, and is equal to the original (fsspec compares tokens).
    /// A token is not enough: a path `fo` keeps its token when the file is rewritten. A value
    /// changed in place in the same dict is not seen: like every open, this is a snapshot.
    refs: Py<PyDict>,
    len: usize,
    /// A declined root keeps its `TypeError` message, so it is not read again either.
    by_root: Mutex<HashMap<String, Result<References, String>>>,
}

/// `weakref.WeakKeyDictionary`: `ReferenceFileSystem` -> `SharedReferences`, so an entry lives as
/// long as its filesystem does.
static SHARED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// The shared references of `fs`, fresh for `refs`. `None` if `fs` cannot key a
/// `WeakKeyDictionary`; then nothing is shared.
fn shared<'py>(
    fs: &Bound<'py, PyAny>,
    refs: &Bound<'py, PyDict>,
) -> Option<Bound<'py, SharedReferences>> {
    let py = fs.py();
    let cache = SHARED
        .get_or_try_init(py, || {
            PyResult::Ok(
                py.import("weakref")?
                    .getattr("WeakKeyDictionary")?
                    .call0()?
                    .unbind(),
            )
        })
        .ok()?
        .bind(py);
    if let Ok(entry) = cache
        .call_method1("get", (fs,))
        .ok()?
        .cast_into::<SharedReferences>()
    {
        let shared = entry.get();
        let known = shared.refs.bind(py);
        if shared.len == refs.len() && (known.is(refs) || known.eq(refs).unwrap_or(false)) {
            return Some(entry);
        }
    }
    let entry = Bound::new(
        py,
        SharedReferences {
            refs: refs.clone().unbind(),
            len: refs.len(),
            by_root: Mutex::default(),
        },
    )
    .ok()?;
    cache.set_item(fs, &entry).ok()?;
    Some(entry)
}

fn unsupported(what: &str) -> PyErr {
    PyErr::new::<PyTypeError, _>(format!(
        "zarrs-python does not support ReferenceFileSystem (FsspecStore) stores with {what}"
    ))
}

impl ReferenceStoreConfig {
    /// The references of `fs` under `path`, the `FsspecStore`'s root in it, read once per
    /// filesystem and root and shared by every array opened there.
    ///
    /// Any reference this cannot resolve is a `TypeError`, so zarrs-python falls back to
    /// zarr-python, which reads (or rejects) it as fsspec does.
    pub fn new(fs: &Bound<'_, PyAny>, path: &str) -> PyResult<Self> {
        let py = fs.py();
        let refs = fs.getattr("references")?;
        let refs = refs
            .cast::<PyDict>()
            .map_err(|_| unsupported("lazy (parquet) references"))?;
        // fsspec looks a key up as `_strip_protocol(root + "/" + key)`
        let root: String = fs.call_method1("_strip_protocol", (path,))?.extract()?;
        let shared = shared(fs, refs);
        let known = shared
            .as_ref()
            .and_then(|shared| shared.get().by_root.lock().unwrap().get(&root).cloned());
        let references = if let Some(known) = known {
            known
        } else {
            let read = match read(fs, refs, &root) {
                Ok(references) => Ok(Arc::new(references)),
                Err(err) if err.is_instance_of::<PyTypeError>(py) => Err(message(py, &err)),
                Err(err) if err.is_instance_of::<PyException>(py) => Err(format!(
                    "zarrs-python does not support ReferenceFileSystem (FsspecStore) stores \
                     with references it cannot resolve ({err})"
                )),
                Err(err) => return Err(err), // KeyboardInterrupt and the like
            };
            if let Some(shared) = &shared {
                let mut by_root = shared.get().by_root.lock().unwrap();
                by_root.insert(root, read.clone());
            }
            read
        };
        Ok(Self {
            filesystem: FilesystemStoreConfig::new("/".to_string()),
            references: references.map_err(PyTypeError::new_err)?,
        })
    }
}

fn message(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map_or_else(|_| err.to_string(), |s| s.to_string())
}

/// Read the references of `refs` under `prefix`.
fn read(
    fs: &Bound<'_, PyAny>,
    refs: &Bound<'_, PyDict>,
    prefix: &str,
) -> PyResult<HashMap<StoreKey, Reference>> {
    let py = fs.py();
    let split_protocol = py.import("fsspec.core")?.getattr("split_protocol")?;
    let strip_local = py
        .import("fsspec.implementations.local")?
        .getattr("LocalFileSystem")?
        .getattr("_strip_protocol")?;
    let fss = fs.getattr("fss")?;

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
        let target = StoreKey::new(target.trim_start_matches('/')).map_py_err::<PyTypeError>()?;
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
    Ok(references)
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
