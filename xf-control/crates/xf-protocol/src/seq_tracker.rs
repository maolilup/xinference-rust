use std::sync::atomic::{AtomicU64, Ordering};

/// Strictly monotonic per-generation `request_seq` allocator (`1, 2, 3, ...`).
#[derive(Debug)]
pub struct RequestSeqGenerator {
    next: AtomicU64,
}

impl Default for RequestSeqGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl RequestSeqGenerator {
    pub fn new() -> Self {
        Self {
            next: AtomicU64::new(1),
        }
    }

    pub fn allocate(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    pub fn current(&self) -> u64 {
        self.next.load(Ordering::Relaxed)
    }
}
