//! obstore stores, through `object_store` 0.12.
//!
//! The adapter is `zarrs_object_store` 0.5.0 (MIT OR Apache-2.0) ported to `zarrs_storage` 0.5.
//! No published `zarrs_object_store` supports `zarrs_storage` 0.5 yet; drop this for it once one
//! does and its `object_store` matches `pyo3-object_store`'s.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use object_store::{GetOptions, GetRange, ObjectStore, path::Path};
use pyo3::PyErr;
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits, CowBytes,
    MaybeBytes, OffsetBytesIterator, StorageError, StoreKey, StorePrefix,
    async_store_set_partial_many,
    byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError},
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

impl AsyncObjectStore {
    /// One open or suffix range in a single GET: a whole value from 0, the rest from an
    /// offset, or the last `n` bytes, as a shard index at the end is read.
    async fn get_one_unbounded<'a>(
        &self,
        path: &Path,
        range: ByteRange,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let (get_range, want) = match range {
            // A whole value: no Range header, so an empty value reads as empty, not as a 416.
            ByteRange::FromStart(0, None) => (None, None),
            ByteRange::FromStart(start, None) => (Some(GetRange::Offset(start)), None),
            ByteRange::Suffix(len) if len > 0 => (Some(GetRange::Suffix(len)), Some(len)),
            // Bounded, or an empty suffix, which a store refuses: resolve against the size.
            _ => {
                let Some(size) = self.size_key_path(path).await? else {
                    return Ok(None);
                };
                let range = range
                    .checked_range(size)
                    .ok_or_else(|| StorageError::from(InvalidByteRangeError::new(range, size)))?;
                let Some(bytes) = not_found_is_none(self.0.get_range(path, range).await)? else {
                    return Ok(None);
                };
                return Ok(Some(stream::iter([Ok(bytes)]).boxed()));
            }
        };
        let options = GetOptions {
            range: get_range,
            ..GetOptions::default()
        };
        let Some(got) = not_found_is_none(self.0.get_opts(path, options).await)? else {
            return Ok(None);
        };
        let size = got.meta.size;
        let bytes = got.bytes().await.map_err(other)?;
        // A suffix longer than the value comes back as the whole value: refuse it, as the
        // size check did.
        if want.is_some_and(|want| want != bytes.len() as u64) {
            return Err(InvalidByteRangeError::new(range, size).into());
        }
        Ok(Some(stream::iter([Ok(bytes)]).boxed()))
    }

    async fn size_key_path(&self, path: &Path) -> Result<Option<u64>, StorageError> {
        Ok(not_found_is_none(self.0.head(path).await)?.map(|meta| meta.size))
    }
}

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
        let path = Path::from(key.as_str());
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        // The value's size is asked for (a HEAD) only when a range needs it: a bounded range
        // says where it is, and a lone open or suffix range is the GET's own to resolve.
        let ranges = match &byte_ranges[..] {
            [] => None,
            [range] if !range.is_bounded() => {
                return self.get_one_unbounded(&path, *range).await;
            }
            ranges => super::bounded_ranges(ranges),
        };
        let ranges = if let Some(ranges) = ranges {
            ranges
        } else {
            let Some(size) = self.size_key(key).await? else {
                return Ok(None);
            };
            byte_ranges
                .into_iter()
                .map(|range| {
                    range
                        .checked_range(size)
                        .ok_or_else(|| InvalidByteRangeError::new(range, size).into())
                })
                .collect::<Result<Vec<_>, StorageError>>()?
        };
        // A missing value is a 404 on the GET itself; a range past its end is an error from
        // the store, or bytes short of the range, which the check below refuses.
        let Some(parts) = not_found_is_none(self.0.get_ranges(&path, &ranges).await)? else {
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
        self.size_key_path(&Path::from(key.as_str())).await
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
