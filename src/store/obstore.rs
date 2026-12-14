//! obstore stores, through `object_store` 0.12.
//!
//! The adapter is `zarrs_object_store` 0.5.0 (MIT OR Apache-2.0) ported to `zarrs_storage` 0.5.
//! No published `zarrs_object_store` supports `zarrs_storage` 0.5 yet; drop this for it once one
//! does and its `object_store` matches `pyo3-object_store`'s.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use object_store::{ObjectStore, path::Path};
use pyo3::PyErr;
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits, CowBytes,
    MaybeBytes, OffsetBytesIterator, StorageError, StoreKey, StorePrefix,
    async_store_set_partial_many,
    byte_range::{ByteRangeIterator, InvalidByteRangeError},
    storage_adapter::async_to_sync::AsyncToSyncStorageAdapter,
};

use super::ReadableWritableStorage;
use crate::runtime::tokio_block_on;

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
    pub fn async_store(&self) -> super::AsyncReadableStorage {
        Arc::new(AsyncObjectStore(self.store.clone()))
    }
}

impl TryInto<ReadableWritableStorage> for &ObStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<ReadableWritableStorage, Self::Error> {
        let store = Arc::new(AsyncObjectStore(self.store.clone()));
        Ok(Arc::new(AsyncToSyncStorageAdapter::new(
            store,
            tokio_block_on(),
        )))
    }
}

struct AsyncObjectStore(Arc<dyn ObjectStore>);

#[allow(clippy::needless_pass_by_value)] // used as `map_err(other)`
fn other(err: object_store::Error) -> StorageError {
    StorageError::Other(err.to_string())
}

fn not_found_is_none<T>(result: Result<T, object_store::Error>) -> Result<Option<T>, StorageError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(object_store::Error::NotFound { .. }) => Ok(None),
        Err(err) => Err(other(err)),
    }
}

#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for AsyncObjectStore {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match not_found_is_none(self.0.get(&Path::from(key.as_str())).await)? {
            Some(get) => Ok(Some(get.bytes().await.map_err(other)?)),
            None => Ok(None),
        }
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let Some(size) = self.size_key(key).await? else {
            return Ok(None);
        };
        let ranges = byte_ranges
            .map(|range| {
                range
                    .checked_range(size)
                    .ok_or_else(|| InvalidByteRangeError::new(range, size).into())
            })
            .collect::<Result<Vec<_>, StorageError>>()?;
        let Some(parts) =
            not_found_is_none(self.0.get_ranges(&Path::from(key.as_str()), &ranges).await)?
        else {
            return Ok(None);
        };
        let parts = std::iter::zip(ranges, parts).map(|(range, bytes)| {
            let expected = range.end.saturating_sub(range.start);
            if expected == bytes.len() as u64 {
                Ok(bytes)
            } else {
                Err(StorageError::Other(format!(
                    "expected {expected} bytes, got {}",
                    bytes.len()
                )))
            }
        });
        Ok(Some(stream::iter(parts).boxed()))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(not_found_is_none(self.0.head(&Path::from(key.as_str())).await)?.map(|meta| meta.size))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for AsyncObjectStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let value: zarrs::storage::Bytes = value.into();
        self.0
            .put(&Path::from(key.as_str()), value.into())
            .await
            .map_err(other)?;
        Ok(())
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        async_store_set_partial_many(self, key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        not_found_is_none(self.0.delete(&Path::from(key.as_str())).await)?;
        Ok(())
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        let locations = self
            .0
            .list(Some(&Path::from(prefix.as_str())))
            .map_ok(|meta| meta.location)
            .boxed();
        self.0
            .delete_stream(locations)
            .try_collect::<Vec<Path>>()
            .await
            .map_err(other)?;
        Ok(())
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    async fn flush(&self) -> Result<(), StorageError> {
        // A write is done once its call returns: nothing is staged, here or in the HTTP store.
        Ok(())
    }
}
