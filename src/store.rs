use std::{collections::HashMap, sync::Arc};

use pyo3::{
    Borrowed, Bound, FromPyObject, PyAny, PyErr, PyResult,
    exceptions::PyTypeError,
    types::{PyAnyMethods, PyStringMethods, PyTypeMethods},
};
use pyo3_object_store::PyExternalObjectStore;
use zarrs::storage::{
    AsyncReadableStorageTraits, SyncReadableWritableStorage as ReadableWritableStorage,
};

mod filesystem;
mod http;
mod obstore;
mod reference;

pub use self::filesystem::FilesystemStoreConfig;
pub use self::http::HttpStoreConfig;
pub use self::obstore::ObStoreConfig;
pub use self::reference::ReferenceStoreConfig;

#[derive(Debug, Clone)]
pub struct StoreConfig {
    pub kind: StoreKind,
    /// Whether zarr-python opened the store read-only, i.e. `mode="r"`.
    ///
    /// zarr-python resolves the mode into the store itself (`Store.read_only`), so it comes
    /// off the same object every other field here does.
    pub read_only: bool,
}

#[derive(Debug, Clone)]
pub enum StoreKind {
    Filesystem(FilesystemStoreConfig),
    Http(HttpStoreConfig),
    ObStore(ObStoreConfig),
    Reference(ReferenceStoreConfig),
    // TODO: Add support for more stores
}

impl<'py> FromPyObject<'_, 'py> for StoreConfig {
    type Error = PyErr;

    fn extract(store: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let name = store.get_type().name()?;
        let name = name.to_str()?;
        let kind = match name {
            "LocalStore" => {
                let root: String = store.getattr("root")?.call_method0("__str__")?.extract()?;
                StoreKind::Filesystem(FilesystemStoreConfig::new(root))
            }
            "FsspecStore" => {
                let fs = store.getattr("fs")?;
                let fs_name = fs.get_type().name()?;
                let fs_name = fs_name.to_str()?;
                let path: String = store.getattr("path")?.extract()?;
                let storage_options: HashMap<String, Bound<'py, PyAny>> =
                    fs.getattr("storage_options")?.extract()?;
                match fs_name {
                    "HTTPFileSystem" => {
                        StoreKind::Http(HttpStoreConfig::new(&path, &storage_options)?)
                    }
                    // A writable store's writes land in fsspec's references, which zarrs does
                    // not see. Other allowed_exceptions change which reads are fill values.
                    "ReferenceFileSystem"
                        if store.getattr("read_only")?.extract()?
                            && default_allowed_exceptions(&store) =>
                    {
                        StoreKind::Reference(ReferenceStoreConfig::new(&fs, &path)?)
                    }
                    _ => {
                        return Err(PyErr::new::<PyTypeError, _>(format!(
                            "zarrs-python does not support {fs_name} (FsspecStore) stores"
                        )));
                    }
                }
            }
            "ObjectStore" => {
                let underlying_store = store.getattr("store")?;
                let external_object_store: PyExternalObjectStore = underlying_store.extract()?;
                let object_store: Arc<dyn object_store::ObjectStore> =
                    external_object_store.into_dyn();
                StoreKind::ObStore(ObStoreConfig::new(object_store))
            }
            _ => {
                return Err(PyErr::new::<PyTypeError, _>(format!(
                    "zarrs-python does not support {name} stores"
                )));
            }
        };
        Ok(StoreConfig {
            kind,
            read_only: store.getattr("read_only")?.extract()?,
        })
    }
}

fn default_allowed_exceptions(store: &Borrowed<'_, '_, PyAny>) -> bool {
    let default = store
        .py()
        .import("zarr.storage._fsspec")
        .and_then(|m| m.getattr("ALLOWED_EXCEPTIONS"));
    match (store.getattr("allowed_exceptions"), default) {
        (Ok(allowed), Ok(default)) => allowed.eq(default).unwrap_or(false),
        _ => false,
    }
}

impl StoreConfig {
    pub fn direct_io(&mut self, flag: bool) {
        match &mut self.kind {
            StoreKind::Filesystem(config) => config.direct_io(flag),
            StoreKind::Reference(config) => config.filesystem.direct_io(flag),
            StoreKind::Http(_config) => (),
            StoreKind::ObStore(_config) => (),
        }
    }

    pub fn file_handle_cache_size(&mut self, size: usize) {
        match &mut self.kind {
            StoreKind::Filesystem(config) => config.file_handle_cache_size(size),
            StoreKind::Reference(config) => config.filesystem.file_handle_cache_size(size),
            StoreKind::Http(_config) => (),
            StoreKind::ObStore(_config) => (),
        }
    }
}

/// Every range as `start..end`, if there is at least one and each is bounded and non-empty;
/// `None` otherwise, so the caller resolves them against the value's size (a HEAD). Empty
/// ranges take that path because object stores refuse a zero-length range request.
pub(crate) fn bounded_ranges(
    ranges: &[zarrs::storage::byte_range::ByteRange],
) -> Option<Vec<std::ops::Range<u64>>> {
    use zarrs::storage::byte_range::ByteRange;
    if ranges.is_empty() {
        return None;
    }
    ranges
        .iter()
        .map(|range| match *range {
            ByteRange::FromStart(start, Some(len)) if len > 0 => {
                start.checked_add(len).map(|end| start..end)
            }
            _ => None,
        })
        .collect()
}

/// A store whose reads are futures: the read stage keeps many in flight on a few threads.
pub type AsyncReadableStorage = Arc<dyn AsyncReadableStorageTraits>;

impl StoreConfig {
    /// The store's async reads, for stores that are async underneath (HTTP and obstore).
    // A store kind added later keeps thread reads until it says otherwise, so no exhaustive match.
    #[allow(clippy::match_wildcard_for_single_variants)]
    pub fn async_readable(&self) -> PyResult<Option<AsyncReadableStorage>> {
        Ok(match &self.kind {
            StoreKind::Http(config) => Some(config.async_store()?),
            StoreKind::ObStore(config) => Some(config.async_store()),
            _ => None,
        })
    }
}

impl pyo3_stub_gen::PyStubType for StoreConfig {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        pyo3_stub_gen::TypeInfo::with_module("zarr.abc.store.Store", "zarr.abc.store".into())
    }
}

impl TryFrom<&StoreConfig> for ReadableWritableStorage {
    type Error = PyErr;

    fn try_from(value: &StoreConfig) -> Result<Self, Self::Error> {
        match &value.kind {
            StoreKind::Filesystem(config) => config.try_into(),
            StoreKind::Http(config) => config.try_into(),
            StoreKind::ObStore(config) => config.try_into(),
            StoreKind::Reference(config) => config.try_into(),
        }
    }
}
