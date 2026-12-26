use std::sync::Arc;

use pyo3::{PyErr, exceptions::PyRuntimeError};
use zarrs::{
    filesystem::{FilesystemStore, FilesystemStoreOptions},
    storage::{
        SyncReadableWritableListableStorage, storage_adapter::coalescing::CoalescingStorageAdapter,
    },
};

use crate::utils::PyErrExt;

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
        // pages, so a read that spans the gap costs about as much as the reads it replaces. A gap
        // no longer than the range after it keeps a read at most twice the bytes asked for.
        Ok(Arc::new(
            CoalescingStorageAdapter::new(store)
                .with_max_gap_bytes(page_size::get() as u64)
                .with_gaps_at_most_range_lengths(true),
        ))
    }
}
