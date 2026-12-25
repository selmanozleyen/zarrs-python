//! Reading nearby byte ranges of a value as one range, as zarr-python's `Store.get_ranges` does.

use std::sync::Arc;

use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{
    MaybeBytes, MaybeBytesIterator, ReadableStorage, ReadableStorageTraits, StorageError, StoreKey,
};

/// One read of a [`CoalescingStore`], and the requested ranges it serves.
#[derive(Debug, PartialEq)]
struct Read {
    byte_range: ByteRange,
    /// `(index of the requested range, its offset in this read, its length)`, or the whole read
    /// for a range that is not merged (`None`).
    parts: Vec<(usize, Option<(u64, u64)>)>,
}

/// Plan the reads of `byte_ranges`, as zarr-python's `coalesce_ranges` does.
///
/// Ranges with a start and a length are sorted by start, and one joins the read before it if the
/// gap between them is at most `max_gap_bytes` and the joined read is at most `max_coalesced_bytes`.
/// A range to the end of the value, or a suffix, is read on its own.
fn plan_reads(
    byte_ranges: &[ByteRange],
    max_gap_bytes: u64,
    max_coalesced_bytes: u64,
) -> Vec<Read> {
    /// Ranges being joined into one read, each `(index, start, end)`.
    struct Group {
        start: u64,
        end: u64,
        members: Vec<(usize, u64, u64)>,
    }
    impl Group {
        fn read(self) -> Read {
            Read {
                byte_range: ByteRange::FromStart(self.start, Some(self.end - self.start)),
                parts: self
                    .members
                    .into_iter()
                    .map(|(index, start, end)| (index, Some((start - self.start, end - start))))
                    .collect(),
            }
        }
    }

    let mut bounded: Vec<(usize, u64, u64)> = Vec::new();
    let mut reads = Vec::new();
    for (index, byte_range) in byte_ranges.iter().enumerate() {
        match *byte_range {
            ByteRange::FromStart(offset, Some(length)) => {
                bounded.push((index, offset, offset.saturating_add(length)));
            }
            _ => reads.push(Read {
                byte_range: *byte_range,
                parts: vec![(index, None)],
            }),
        }
    }
    bounded.sort_by_key(|&(_, start, _)| start);
    let mut group: Option<Group> = None;
    for (index, start, end) in bounded {
        if let Some(current) = &mut group {
            let joined_end = end.max(current.end);
            if start.saturating_sub(current.end) <= max_gap_bytes
                && joined_end - current.start <= max_coalesced_bytes
            {
                current.end = joined_end;
                current.members.push((index, start, end));
                continue;
            }
        }
        reads.extend(group.take().map(Group::read));
        group = Some(Group {
            start,
            end,
            members: vec![(index, start, end)],
        });
    }
    reads.extend(group.map(Group::read));
    reads
}

/// A store whose partial reads of a value read nearby byte ranges as one range.
///
/// `max_gap_bytes` and `max_coalesced_bytes` mean what they mean for zarr-python's
/// `Store.get_ranges`, whose coalescing this follows.
pub(crate) struct CoalescingStore {
    store: ReadableStorage,
    max_gap_bytes: u64,
    max_coalesced_bytes: u64,
}

impl CoalescingStore {
    pub(crate) fn new(
        store: ReadableStorage,
        max_gap_bytes: u64,
        max_coalesced_bytes: u64,
    ) -> Self {
        Self {
            store,
            max_gap_bytes,
            max_coalesced_bytes,
        }
    }
}

impl ReadableStorageTraits for CoalescingStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.store.get(key)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        let reads = plan_reads(&byte_ranges, self.max_gap_bytes, self.max_coalesced_bytes);
        let Some(read_bytes) = self.store.get_partial_many(
            key,
            Box::new(
                reads
                    .iter()
                    .map(|read| read.byte_range)
                    .collect::<Vec<_>>()
                    .into_iter(),
            ),
        )?
        else {
            return Ok(None);
        };
        let mut parts = vec![None; byte_ranges.len()];
        for (read, bytes) in reads.iter().zip(read_bytes) {
            let bytes = bytes?;
            for &(index, part) in &read.parts {
                parts[index] = Some(match part {
                    None => bytes.clone(),
                    Some((offset, length)) => {
                        let end = offset + length;
                        if end > bytes.len() as u64 {
                            return Err(StorageError::Other(format!(
                                "a read of {key} returned {} bytes, fewer than the {end} requested",
                                bytes.len()
                            )));
                        }
                        // Within the read's length, so these fit in usize
                        #[allow(clippy::cast_possible_truncation)]
                        bytes.slice(offset as usize..end as usize)
                    }
                });
            }
        }
        Ok(Some(Box::new(parts.into_iter().map(|part| {
            part.ok_or_else(|| StorageError::Other("a byte range was not read".to_string()))
        }))))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.store.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

/// `store`, reading nearby byte ranges of a value as one range if `coalesce` is
/// `Some((max_gap_bytes, max_coalesced_bytes))`.
pub(crate) fn coalescing(store: &ReadableStorage, coalesce: Option<(u64, u64)>) -> ReadableStorage {
    match coalesce {
        Some((max_gap_bytes, max_coalesced_bytes)) => Arc::new(CoalescingStore::new(
            store.clone(),
            max_gap_bytes,
            max_coalesced_bytes,
        )),
        None => store.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(offset: u64, length: u64) -> ByteRange {
        ByteRange::FromStart(offset, Some(length))
    }

    #[test]
    fn plan_reads_joins_ranges_within_the_gap_and_the_size() {
        // Unsorted, a gap of 2 then 10, with an overlap and a suffix.
        let ranges = [
            range(20, 4),
            range(0, 4),
            range(6, 4),
            range(8, 4),
            ByteRange::Suffix(3),
        ];
        let reads = plan_reads(&ranges, 2, 100);
        assert_eq!(
            reads,
            vec![
                Read {
                    byte_range: ByteRange::Suffix(3),
                    parts: vec![(4, None)]
                },
                Read {
                    byte_range: range(0, 12),
                    parts: vec![(1, Some((0, 4))), (2, Some((6, 4))), (3, Some((8, 4)))],
                },
                Read {
                    byte_range: range(20, 4),
                    parts: vec![(0, Some((0, 4)))]
                },
            ]
        );
        // A size limit of 8 keeps the overlapping pair apart from the first range.
        let reads = plan_reads(&ranges[1..4], 2, 8);
        assert_eq!(
            reads.iter().map(|read| read.byte_range).collect::<Vec<_>>(),
            vec![range(0, 4), range(6, 6)]
        );
    }

    #[test]
    fn coalescing_store_returns_each_requested_range() {
        let inner: ReadableStorage = Arc::new(zarrs::storage::store::MemoryStore::new());
        let store = zarrs::storage::store::MemoryStore::new();
        let key = StoreKey::new("c/0").unwrap();
        zarrs::storage::WritableStorageTraits::set(
            &store,
            &key,
            (0..100u8).collect::<Vec<_>>().into(),
        )
        .unwrap();
        let store: ReadableStorage = Arc::new(store);
        let ranges = vec![
            range(50, 5),
            range(0, 3),
            range(4, 3),
            ByteRange::Suffix(2),
            range(52, 10),
        ];
        let expected: Vec<_> = ranges
            .iter()
            .map(|byte_range| store.get_partial(&key, *byte_range).unwrap().unwrap())
            .collect();
        let coalescing = CoalescingStore::new(store, 1, 1 << 20);
        let got: Vec<_> = coalescing
            .get_partial_many(&key, Box::new(ranges.into_iter()))
            .unwrap()
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(got, expected);
        let missing = StoreKey::new("c/1").unwrap();
        assert!(
            CoalescingStore::new(inner, 1, 1 << 20)
                .get_partial_many(&missing, Box::new([range(0, 1)].into_iter()))
                .unwrap()
                .is_none()
        );
    }
}
