//! HTTP stores (fsspec's `HTTPFileSystem`), through opendal 0.55.
//!
//! The adapter is `zarrs_opendal` 0.10.0 (MIT OR Apache-2.0) ported to `zarrs_storage` 0.5.
//! No published `zarrs_opendal` supports `zarrs_storage` 0.5 yet; drop this for it once one does.

use std::{collections::HashMap, sync::Arc};

use futures::{StreamExt, TryStreamExt, future, stream};
use opendal::{EntryMode, ErrorKind, Operator};
use pyo3::{Bound, PyAny, PyErr, PyResult, exceptions::PyValueError};
use zarrs::storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits, CowBytes, MaybeBytes, OffsetBytesIterator, StorageError, StoreKey,
    StoreKeys, StoreKeysPrefixes, StorePrefix, async_store_set_partial_many,
    byte_range::{ByteRangeIterator, InvalidByteRangeError},
    storage_adapter::async_to_sync::AsyncToSyncStorageAdapter,
};

use super::ReadableWritableListableStorage;
use crate::{runtime::tokio_block_on, utils::PyErrExt};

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

impl TryInto<ReadableWritableListableStorage> for &HttpStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<ReadableWritableListableStorage, Self::Error> {
        let builder = opendal::services::Http::default().endpoint(&self.endpoint);
        let operator = Operator::new(builder)
            .map_py_err::<PyValueError>()?
            .finish();
        let store = Arc::new(AsyncOpendalStore(operator));
        Ok(Arc::new(AsyncToSyncStorageAdapter::new(
            store,
            tokio_block_on(),
        )))
    }
}

/// Concurrent `stat` calls in `size_prefix`, as in `zarrs_opendal`.
const CONCURRENT_STAT_REQUESTS: usize = 32;

struct AsyncOpendalStore(Operator);

#[allow(clippy::needless_pass_by_value)] // used as `map_err(other)`
fn other(err: opendal::Error) -> StorageError {
    StorageError::Other(err.to_string())
}

fn not_found_is_none<T>(result: Result<T, opendal::Error>) -> Result<Option<T>, StorageError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(other(err)),
    }
}

#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for AsyncOpendalStore {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        not_found_is_none(self.0.read(key.as_str()).await.map(|buf| buf.to_bytes()))
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let (size, reader) = futures::join!(self.size_key(key), self.0.reader(key.as_str()));
        let (Some(size), Some(reader)) = (size?, not_found_is_none(reader)?) else {
            return Ok(None);
        };
        let ranges = byte_ranges
            .map(|range| {
                let fetch = range.to_range(size);
                if fetch.end > size {
                    Err(InvalidByteRangeError::new(range, size).into())
                } else {
                    Ok(fetch)
                }
            })
            .collect::<Result<Vec<_>, StorageError>>()?;
        let parts = reader.fetch(ranges).await.map_err(other)?;
        Ok(Some(
            stream::iter(parts.into_iter().map(|buf| Ok(buf.to_bytes()))).boxed(),
        ))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        Ok(not_found_is_none(self.0.stat(key.as_str()).await)?.map(|meta| meta.content_length()))
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[maybe_send_sync::async_trait]
impl AsyncWritableStorageTraits for AsyncOpendalStore {
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        let value: zarrs::storage::Bytes = value.into();
        self.0.write(key.as_str(), value).await.map_err(other)?;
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
        self.0.delete(key.as_str()).await.map_err(other)
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.0.remove_all(prefix.as_str()).await.map_err(other)
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    async fn flush(&self) -> Result<(), StorageError> {
        // A write has completed once opendal returns; there is nothing staged to flush.
        Ok(())
    }
}

#[maybe_send_sync::async_trait]
impl AsyncListableStorageTraits for AsyncOpendalStore {
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        self.list_prefix(&StorePrefix::root()).await
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let Some(entries) =
            not_found_is_none(self.0.list_with(prefix.as_str()).recursive(true).await)?
        else {
            return Ok(vec![]);
        };
        let mut keys = entries
            .iter()
            .filter(|entry| entry.metadata().mode() == EntryMode::FILE)
            .map(|entry| StoreKey::try_from(entry.path()))
            .collect::<Result<Vec<_>, _>>()?;
        keys.sort();
        Ok(keys)
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let Some(entries) =
            not_found_is_none(self.0.list_with(prefix.as_str()).recursive(false).await)?
        else {
            return Ok(StoreKeysPrefixes::new(vec![], vec![]));
        };
        let (mut keys, mut prefixes) = (vec![], vec![]);
        for entry in entries {
            match entry.metadata().mode() {
                EntryMode::FILE => keys.push(StoreKey::try_from(entry.path())?),
                EntryMode::DIR => {
                    let dir = StorePrefix::try_from(entry.path())?;
                    if &dir != prefix {
                        prefixes.push(dir);
                    }
                }
                EntryMode::Unknown => {}
            }
        }
        keys.sort();
        prefixes.sort();
        Ok(StoreKeysPrefixes::new(keys, prefixes))
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let lister = self
            .0
            .lister_with(prefix.as_str())
            .recursive(true)
            .await
            .map_err(other)?;
        lister
            .try_filter(|entry| future::ready(entry.metadata().mode().is_file()))
            .map(|entry| async move {
                let meta = self
                    .0
                    .stat(entry.map_err(other)?.path())
                    .await
                    .map_err(other)?;
                Ok::<_, StorageError>(meta.content_length())
            })
            .buffer_unordered(CONCURRENT_STAT_REQUESTS)
            .try_fold(0, |size, len| future::ready(Ok(size + len)))
            .await
    }
}
