use std::sync::Arc;

use pyo3::{PyErr, exceptions::PyRuntimeError};
use zarrs::{
    filesystem::{FilesystemStore, FilesystemStoreOptions},
    storage::{
        SyncReadableWritableListableStorage, storage_adapter::coalescing::CoalescingStorageAdapter,
    },
};

use crate::utils::PyErrExt;

/// The largest read that nearby byte ranges are merged into, zarr-python's default for the
/// reads of a shard.
const MAX_COALESCED_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct FilesystemStoreConfig {
    pub root: String,
    opts: FilesystemStoreOptions,
}

impl FilesystemStoreConfig {
    pub fn new(root: String) -> Self {
        Self {
            root,
            opts: FilesystemStoreOptions::default(),
        }
    }

    pub fn direct_io(&mut self, flag: bool) {
        self.opts.direct_io(flag);
    }

    pub fn file_handle_cache_size(&mut self, size: usize) {
        self.opts.file_handle_cache_size(size);
    }
}

impl TryInto<SyncReadableWritableListableStorage> for &FilesystemStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<SyncReadableWritableListableStorage, Self::Error> {
        let store = Arc::new(
            FilesystemStore::new_with_options(self.root.clone(), self.opts.clone())
                .map_py_err::<PyRuntimeError>()?,
        );
        // Byte ranges of a value less than a page apart are read as one: the kernel reads whole
        // pages, so a read that spans the gap costs about as much as the reads it replaces.
        Ok(Arc::new(CoalescingStorageAdapter::new(
            store,
            page_size::get() as u64,
            MAX_COALESCED_BYTES,
        )))
    }
}
