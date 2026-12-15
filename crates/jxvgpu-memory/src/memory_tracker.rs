use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::memory_policy::{MemoryPolicy, MemoryPressure};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemorySnapshot {
    pub device_id: String,
    pub memory_backing: String,
    pub is_physical_vram: bool,
    pub budget_bytes: u64,
    pub active_requested_bytes: u64,
    pub active_capacity_bytes: u64,
    pub pool_cached_bytes: u64,
    pub total_resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub available_budget_bytes: u64,
    pub active_buffer_count: usize,
    pub total_allocations: u64,
    pub total_frees: u64,
    pub pool_hits: u64,
    pub pool_misses: u64,
    /// Internal fragmentation ratio across active buffers: `(capacity - requested) / capacity`.
    pub fragmentation_ratio: f64,
    pub pressure: MemoryPressure,
}

#[derive(Debug)]
pub struct MemoryTracker {
    device_id: String,
    active_requested_bytes: AtomicU64,
    active_capacity_bytes: AtomicU64,
    pool_cached_bytes: AtomicU64,
    peak_resident_bytes: AtomicU64,
    active_buffer_count: AtomicUsize,
    total_allocations: AtomicU64,
    total_frees: AtomicU64,
    pool_hits: AtomicU64,
    pool_misses: AtomicU64,
}

impl MemoryTracker {
    pub fn new(device_id: impl Into<String>) -> Self {
        Self {
            device_id: device_id.into(),
            active_requested_bytes: AtomicU64::new(0),
            active_capacity_bytes: AtomicU64::new(0),
            pool_cached_bytes: AtomicU64::new(0),
            peak_resident_bytes: AtomicU64::new(0),
            active_buffer_count: AtomicUsize::new(0),
            total_allocations: AtomicU64::new(0),
            total_frees: AtomicU64::new(0),
            pool_hits: AtomicU64::new(0),
            pool_misses: AtomicU64::new(0),
        }
    }

    pub fn record_alloc(&self, requested: u64, capacity: u64, pool_hit: bool) {
        self.active_requested_bytes
            .fetch_add(requested, Ordering::Relaxed);
        let prev_cap = self
            .active_capacity_bytes
            .fetch_add(capacity, Ordering::Relaxed);
        self.active_buffer_count.fetch_add(1, Ordering::Relaxed);
        self.total_allocations.fetch_add(1, Ordering::Relaxed);
        if pool_hit {
            self.pool_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.pool_misses.fetch_add(1, Ordering::Relaxed);
        }

        let resident = prev_cap + capacity + self.pool_cached_bytes.load(Ordering::Relaxed);
        self.peak_resident_bytes
            .fetch_max(resident, Ordering::Relaxed);
    }

    pub fn record_free(&self, requested: u64, capacity: u64) {
        self.active_requested_bytes
            .fetch_sub(requested, Ordering::Relaxed);
        self.active_capacity_bytes
            .fetch_sub(capacity, Ordering::Relaxed);
        self.active_buffer_count.fetch_sub(1, Ordering::Relaxed);
        self.total_frees.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_pool_cached_bytes(&self, bytes: u64) {
        self.pool_cached_bytes.store(bytes, Ordering::Relaxed);
        let resident = self.active_capacity_bytes.load(Ordering::Relaxed) + bytes;
        self.peak_resident_bytes
            .fetch_max(resident, Ordering::Relaxed);
    }

    pub fn active_capacity_bytes(&self) -> u64 {
        self.active_capacity_bytes.load(Ordering::Relaxed)
    }

    pub fn active_buffer_count(&self) -> usize {
        self.active_buffer_count.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self, policy: &MemoryPolicy) -> MemorySnapshot {
        let req = self.active_requested_bytes.load(Ordering::Relaxed);
        let cap = self.active_capacity_bytes.load(Ordering::Relaxed);
        let cached = self.pool_cached_bytes.load(Ordering::Relaxed);
        let resident = cap + cached;
        let peak = self
            .peak_resident_bytes
            .load(Ordering::Relaxed)
            .max(resident);
        let avail = policy.budget_bytes.saturating_sub(cap);
        let frag = if cap > 0 && cap >= req {
            ((cap - req) as f64) / (cap as f64)
        } else {
            0.0
        };

        MemorySnapshot {
            device_id: self.device_id.clone(),
            memory_backing: "System RAM (Host)".to_string(),
            is_physical_vram: false,
            budget_bytes: policy.budget_bytes,
            active_requested_bytes: req,
            active_capacity_bytes: cap,
            pool_cached_bytes: cached,
            total_resident_bytes: resident,
            peak_resident_bytes: peak,
            available_budget_bytes: avail,
            active_buffer_count: self.active_buffer_count.load(Ordering::Relaxed),
            total_allocations: self.total_allocations.load(Ordering::Relaxed),
            total_frees: self.total_frees.load(Ordering::Relaxed),
            pool_hits: self.pool_hits.load(Ordering::Relaxed),
            pool_misses: self.pool_misses.load(Ordering::Relaxed),
            fragmentation_ratio: frag,
            pressure: policy.classify_pressure(cap),
        }
    }
}
