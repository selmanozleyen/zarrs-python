use std::sync::Arc;

use zarrs::storage::AsyncReadableWritableListableStorage;
use zarrs_object_store::{AsyncObjectStore, object_store::ObjectStore};

#[derive(Debug, Clone)]
pub struct ObStoreConfig {
    store: Arc<dyn ObjectStore>,
}

impl ObStoreConfig {
    pub fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self { store }
    }
}

impl ObStoreConfig {
    pub fn open(&self) -> AsyncReadableWritableListableStorage {
        Arc::new(AsyncObjectStore::new(self.store.clone()))
    }
}
