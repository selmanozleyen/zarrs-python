//! Idle decode buffers shared across worker counts and live arrays with the same limit.
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

pub(super) struct DecodeScratch {
    limit: usize,
    idle: Mutex<Vec<Vec<u8>>>,
}

impl DecodeScratch {
    pub(super) fn shared(limit: usize) -> Arc<Self> {
        static CACHES: LazyLock<Mutex<HashMap<usize, Weak<DecodeScratch>>>> =
            LazyLock::new(Mutex::default);
        let mut caches = CACHES.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(cache) = caches.get(&limit).and_then(Weak::upgrade) {
            return cache;
        }
        caches.retain(|_, cache| cache.strong_count() > 0);
        let cache = Arc::new(Self {
            limit,
            idle: Mutex::default(),
        });
        caches.insert(limit, Arc::downgrade(&cache));
        cache
    }

    pub(super) fn take(&self, len: usize) -> Vec<u8> {
        if len > self.limit {
            return Vec::with_capacity(len);
        }
        // Allocation, decoding and nested codec calls happen outside the lock.
        let mut buffer = {
            let mut idle = self.idle.lock().unwrap_or_else(|err| err.into_inner());
            // Prefer the smallest fit so an inner chunk leaves larger buffers available.
            let fit = (0..idle.len())
                .filter(|&i| idle[i].capacity() >= len)
                .min_by_key(|&i| idle[i].capacity());
            match fit {
                Some(i) => idle.swap_remove(i),
                None => idle.pop().unwrap_or_default(),
            }
        };
        buffer.reserve_exact(len);
        buffer
    }

    pub(super) fn recycle(&self, mut buffer: Vec<u8>) {
        if buffer.capacity() > self.limit {
            return;
        }
        buffer.clear();
        let mut idle = self.idle.lock().unwrap_or_else(|err| err.into_inner());
        let retained = idle.iter().map(Vec::capacity).sum::<usize>();
        if buffer.capacity() <= self.limit - retained {
            idle.push(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_returns_share_one_limit() {
        let cache = DecodeScratch::shared(300);
        let other = DecodeScratch::shared(300);
        assert!(Arc::ptr_eq(&cache, &other));
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let mut buf = other.take(100);
                    buf.resize(100, 1);
                    barrier.wait();
                    cache.recycle(buf);
                });
            }
        });
        assert_eq!(other.idle.lock().unwrap().len(), 3);
        let buf = cache.take(80);
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 100);
        other.recycle(buf);
        let weak = Arc::downgrade(&cache);
        drop((cache, other));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn mixed_sizes_reuse_fitting_buffers_in_either_order() {
        let cache = DecodeScratch::shared(72);
        let large = cache.take(64);
        let small = cache.take(8);
        let pointer = large.as_ptr();
        cache.recycle(large);
        cache.recycle(small);
        let large = cache.take(64);
        assert_eq!(large.as_ptr(), pointer);
        cache.recycle(large);
        assert_eq!(cache.take(8).capacity(), 8);
        let reused = cache.take(64);
        assert_eq!(reused.as_ptr(), pointer);
    }

    #[test]
    fn growth_is_charged_at_return() {
        let cache = DecodeScratch::shared(150);
        let first = cache.take(80);
        let second = cache.take(60);
        cache.recycle(first);
        let grown = cache.take(100);
        cache.recycle(second);
        cache.recycle(grown);
        let idle = cache.idle.lock().unwrap();
        assert_eq!(idle.len(), 1);
        assert_eq!(idle[0].capacity(), 60);
    }

    #[test]
    fn different_limits_and_oversized_decodes() {
        let cache = DecodeScratch::shared(64);
        let off = DecodeScratch::shared(0);
        cache.recycle(cache.take(64));
        cache.recycle(cache.take(128));
        off.recycle(off.take(64));
        assert!(off.idle.lock().unwrap().is_empty());
        assert_eq!(cache.idle.lock().unwrap().len(), 1);
        assert_eq!(cache.take(8).capacity(), 64);
    }
}
