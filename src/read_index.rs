//! Shard indexes read as futures: the sharding decoder reads its index through a byte source,
//! so the index is read ahead under the request permits and handed to it in memory.

use std::sync::{Arc, Mutex};

use zarrs::array::{CodecError, CodecOptions, CowBytes, Resources, SyncBytesPartialDecoderTraits};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{Bytes, StorageError};

/// Notes the one range a sharding decoder asks for its index and answers "no shard", so the
/// range is known without a read. It depends only on the shard shape and the index codecs.
#[derive(Default)]
pub(crate) struct IndexRange(Mutex<Option<ByteRange>>);

impl IndexRange {
    pub(crate) fn take(&self) -> Option<ByteRange> {
        self.0.lock().expect("index range poisoned").take()
    }
}

impl SyncBytesPartialDecoderTraits for IndexRange {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        mut decoded_regions: ByteRangeIterator,
        _options: &CodecOptions,
        _resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        let mut seen = self.0.lock().expect("index range poisoned");
        if seen.is_none() {
            *seen = decoded_regions.next();
        }
        Ok(None)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// A shard's index bytes, already read, served once for the index's range; any other range
/// goes to `rest`, the store. Taken on use, so a remembered decoder does not keep them.
pub(crate) struct ReadIndex {
    range: ByteRange,
    bytes: Mutex<Held>,
    rest: Arc<dyn SyncBytesPartialDecoderTraits>,
}

/// What a `ReadIndex` still has to serve.
enum Held {
    Index(Bytes),
    /// The read found no shard.
    Absent,
    /// Given to the decoder already.
    Served,
}

impl ReadIndex {
    pub(crate) fn new(
        range: ByteRange,
        bytes: Option<Bytes>,
        rest: Arc<dyn SyncBytesPartialDecoderTraits>,
    ) -> Self {
        Self {
            range,
            bytes: Mutex::new(bytes.map_or(Held::Absent, Held::Index)),
            rest,
        }
    }
}

impl SyncBytesPartialDecoderTraits for ReadIndex {
    fn exists(&self) -> Result<bool, StorageError> {
        self.rest.exists()
    }

    fn size_held(&self) -> usize {
        0
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        let regions: Vec<ByteRange> = decoded_regions.collect();
        if regions == [self.range] {
            match std::mem::replace(
                &mut *self.bytes.lock().expect("read index poisoned"),
                Held::Served,
            ) {
                Held::Index(bytes) => return Ok(Some(vec![CowBytes::Shared(bytes)])),
                Held::Absent => return Ok(None),
                Held::Served => {}
            }
        }
        self.rest
            .partial_decode_many(Box::new(regions.into_iter()), options, resources)
    }

    fn supports_partial_decode(&self) -> bool {
        true
    }
}
