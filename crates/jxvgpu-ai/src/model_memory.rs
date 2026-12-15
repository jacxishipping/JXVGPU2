use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_memory::{DeviceBuffer, VirtualMemoryEngine};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelMemoryBreakdown {
    pub weight_bytes: u64,
    pub unquantized_equivalent_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_bytes: u64,
    pub total_model_bytes: u64,
    pub budget_bytes: u64,
    pub compression_ratio: f64,
}

#[derive(Debug)]
struct ModelMemoryInner {
    memory: VirtualMemoryEngine,
    weight_bytes: AtomicU64,
    unquantized_equivalent_bytes: AtomicU64,
    kv_cache_bytes: AtomicU64,
    activation_bytes: AtomicU64,
}

/// Manages virtual device memory budgets across model weights, KV caches, and activation buffers
/// using RAII guards so dropped models and KV caches accurately decrement counters (JXV-C06).
#[derive(Debug, Clone)]
pub struct ModelMemoryManager {
    inner: Arc<ModelMemoryInner>,
}

/// RAII weight memory tracking guard. Decrements `ModelMemoryManager` weight counters on drop,
/// and optionally holds an aligned `DeviceBuffer` if weights live in heap/device RAM rather than mmap.
#[derive(Debug)]
pub struct WeightMemoryGuard {
    inner: Arc<ModelMemoryInner>,
    actual_bytes: u64,
    fp32_equivalent_bytes: u64,
    _buffer: Option<DeviceBuffer>,
}

impl Drop for WeightMemoryGuard {
    fn drop(&mut self) {
        self.inner
            .weight_bytes
            .fetch_sub(self.actual_bytes, Ordering::AcqRel);
        self.inner
            .unquantized_equivalent_bytes
            .fetch_sub(self.fp32_equivalent_bytes, Ordering::AcqRel);
    }
}

/// RAII KV cache buffer backed directly by a single aligned `DeviceBuffer` (zero double-allocation).
/// Decrements `kv_cache_bytes` automatically when dropped.
#[derive(Debug)]
pub struct TrackedKvBuffer {
    inner: Arc<ModelMemoryInner>,
    bytes: u64,
    buffer: DeviceBuffer,
}

impl TrackedKvBuffer {
    pub fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }

    pub fn bytes(&self) -> usize {
        self.bytes as usize
    }
}

impl Drop for TrackedKvBuffer {
    fn drop(&mut self) {
        self.inner
            .kv_cache_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// RAII activation buffer backed by a `DeviceBuffer` that decrements `activation_bytes` on drop.
#[derive(Debug)]
pub struct TrackedActivationBuffer {
    inner: Arc<ModelMemoryInner>,
    bytes: u64,
    buffer: DeviceBuffer,
}

impl TrackedActivationBuffer {
    pub fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }
}

impl Drop for TrackedActivationBuffer {
    fn drop(&mut self) {
        self.inner
            .activation_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl ModelMemoryManager {
    pub fn new(memory: VirtualMemoryEngine) -> Self {
        Self {
            inner: Arc::new(ModelMemoryInner {
                memory,
                weight_bytes: AtomicU64::new(0),
                unquantized_equivalent_bytes: AtomicU64::new(0),
                kv_cache_bytes: AtomicU64::new(0),
                activation_bytes: AtomicU64::new(0),
            }),
        }
    }

    pub fn memory_engine(&self) -> &VirtualMemoryEngine {
        &self.inner.memory
    }

    /// Registers weight bytes backed by demand-paged OS `mmap` (or owned weight storage)
    /// without double-allocating an unused `DeviceBuffer`, while enforcing the configured budget.
    pub fn track_weight_region(
        &self,
        actual_bytes: usize,
        fp32_equivalent_bytes: usize,
    ) -> JxResult<WeightMemoryGuard> {
        let actual = actual_bytes as u64;
        let fp32 = fp32_equivalent_bytes as u64;
        let budget = self.inner.memory.policy().budget_bytes;
        let current = self.inner.weight_bytes.load(Ordering::Acquire)
            + self.inner.kv_cache_bytes.load(Ordering::Acquire)
            + self.inner.activation_bytes.load(Ordering::Acquire);
        if current.saturating_add(actual) > budget {
            return Err(JxError::OutOfMemory {
                requested_bytes: actual,
                available_bytes: budget.saturating_sub(current),
            });
        }
        self.inner.weight_bytes.fetch_add(actual, Ordering::AcqRel);
        self.inner
            .unquantized_equivalent_bytes
            .fetch_add(fp32, Ordering::AcqRel);
        Ok(WeightMemoryGuard {
            inner: Arc::clone(&self.inner),
            actual_bytes: actual,
            fp32_equivalent_bytes: fp32,
            _buffer: None,
        })
    }

    /// Allocates an aligned `DeviceBuffer` for weights and tracks it with an RAII drop guard.
    pub fn allocate_weight_buffer(
        &self,
        actual_bytes: usize,
        fp32_equivalent_bytes: usize,
    ) -> JxResult<WeightMemoryGuard> {
        let buf = self.inner.memory.allocate(actual_bytes.max(64))?;
        let actual = actual_bytes as u64;
        let fp32 = fp32_equivalent_bytes as u64;
        self.inner.weight_bytes.fetch_add(actual, Ordering::AcqRel);
        self.inner
            .unquantized_equivalent_bytes
            .fetch_add(fp32, Ordering::AcqRel);
        Ok(WeightMemoryGuard {
            inner: Arc::clone(&self.inner),
            actual_bytes: actual,
            fp32_equivalent_bytes: fp32,
            _buffer: Some(buf),
        })
    }

    /// Allocates a single-copy `DeviceBuffer` for a KV cache and tracks it with an RAII drop guard.
    pub fn allocate_kv_cache_buffer(&self, bytes: usize) -> JxResult<TrackedKvBuffer> {
        if bytes == 0 {
            return Err(JxError::InvalidArgument(
                "KV cache allocation bytes must be > 0".into(),
            ));
        }
        let buf = self.inner.memory.allocate(bytes)?;
        let b_u64 = bytes as u64;
        self.inner.kv_cache_bytes.fetch_add(b_u64, Ordering::AcqRel);
        Ok(TrackedKvBuffer {
            inner: Arc::clone(&self.inner),
            bytes: b_u64,
            buffer: buf,
        })
    }

    /// Allocates a tracked activation `DeviceBuffer` with an RAII drop guard.
    pub fn allocate_activation_buffer(&self, bytes: usize) -> JxResult<TrackedActivationBuffer> {
        let buf = self.inner.memory.allocate(bytes.max(64))?;
        let b_u64 = bytes as u64;
        self.inner
            .activation_bytes
            .fetch_add(b_u64, Ordering::AcqRel);
        Ok(TrackedActivationBuffer {
            inner: Arc::clone(&self.inner),
            bytes: b_u64,
            buffer: buf,
        })
    }

    pub fn breakdown(&self) -> ModelMemoryBreakdown {
        let w = self.inner.weight_bytes.load(Ordering::Acquire);
        let u = self
            .inner
            .unquantized_equivalent_bytes
            .load(Ordering::Acquire);
        let kv = self.inner.kv_cache_bytes.load(Ordering::Acquire);
        let act = self.inner.activation_bytes.load(Ordering::Acquire);
        let total = w + kv + act;
        let ratio = if w > 0 && u >= w {
            (u as f64) / (w as f64)
        } else {
            1.0
        };

        ModelMemoryBreakdown {
            weight_bytes: w,
            unquantized_equivalent_bytes: u,
            kv_cache_bytes: kv,
            activation_bytes: act,
            total_model_bytes: total,
            budget_bytes: self.inner.memory.policy().budget_bytes,
            compression_ratio: ratio,
        }
    }
}
