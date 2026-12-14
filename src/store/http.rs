//! HTTP stores (fsspec's `HTTPFileSystem`), through opendal 0.55.
//!
//! The adapter is `zarrs_opendal` 0.10.0 (MIT OR Apache-2.0) ported to `zarrs_storage` 0.5.
//! No published `zarrs_opendal` supports `zarrs_storage` 0.5 yet; drop this for it once one does.

use std::{collections::HashMap, sync::Arc};

use futures::{StreamExt, stream};
use opendal::{ErrorKind, Operator};
use pyo3::{Bound, PyAny, PyErr, PyResult, exceptions::PyValueError};
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits, CowBytes,
    MaybeBytes, OffsetBytesIterator, StorageError, StoreKey, StorePrefix,
    async_store_set_partial_many,
    byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError},
    storage_adapter::async_to_sync::AsyncToSyncStorageAdapter,
};

use super::ReadableWritableStorage;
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

impl HttpStoreConfig {
    fn operator(&self) -> PyResult<Operator> {
        let builder = opendal::services::Http::default().endpoint(&self.endpoint);
        Ok(Operator::new(builder)
            .map_py_err::<PyValueError>()?
            .finish())
    }

    pub fn async_store(&self) -> PyResult<super::AsyncReadableStorage> {
        Ok(Arc::new(AsyncOpendalStore(self.operator()?)))
    }
}

impl TryInto<ReadableWritableStorage> for &HttpStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<ReadableWritableStorage, Self::Error> {
        let store = Arc::new(AsyncOpendalStore(self.operator()?));
        Ok(Arc::new(AsyncToSyncStorageAdapter::new(
            store,
            tokio_block_on(),
        )))
    }
}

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
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        // Bounded ranges need no size, so no HEAD: a missing value is a 404 on the GET. opendal
        // has no suffix range, so a suffix or open range still asks for the size first.
        let (ranges, reader) = if let Some(ranges) = super::bounded_ranges(&byte_ranges) {
            let Some(reader) = not_found_is_none(self.0.reader(key.as_str()).await)? else {
                return Ok(None);
            };
            (ranges, reader)
        } else {
            let (size, reader) = futures::join!(self.size_key(key), self.0.reader(key.as_str()));
            let (Some(size), Some(reader)) = (size?, not_found_is_none(reader)?) else {
                return Ok(None);
            };
            let ranges = byte_ranges
                .into_iter()
                .map(|range| {
                    range
                        .checked_range(size)
                        .ok_or_else(|| InvalidByteRangeError::new(range, size).into())
                })
                .collect::<Result<Vec<_>, StorageError>>()?;
            (ranges, reader)
        };
        let Some(parts) = not_found_is_none(reader.fetch(ranges.clone()).await)? else {
            return Ok(None);
        };
        // A range past the end of the value comes back short or as an error: refuse short.
        let parts = std::iter::zip(ranges, parts).map(|(range, buf)| {
            let expected = range.end - range.start;
            if expected == buf.len() as u64 {
                Ok(buf.to_bytes())
            } else {
                Err(StorageError::Other(format!(
                    "expected {expected} bytes, got {}",
                    buf.len()
                )))
            }
        });
        Ok(Some(stream::iter(parts).boxed()))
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
        Ok(())
    }
}
