use pyo3::{PyErr, exceptions::PyRuntimeError};
use zarrs::filesystem::{FilesystemStore, FilesystemStoreOptions};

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

    pub(super) fn open(&self) -> Result<FilesystemStore, PyErr> {
        FilesystemStore::new_with_options(self.root.clone(), self.opts.clone())
            .map_py_err::<PyRuntimeError>()
    }
}
