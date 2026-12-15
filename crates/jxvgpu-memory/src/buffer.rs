use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use jxvgpu_core::{JxError, JxResult};

use crate::allocator::AlignedBlock;
use crate::memory_policy::{MemoryPolicy, MemoryPressure};
use crate::memory_pool::{MemoryPool, PoolStats};
use crate::memory_tracker::{MemorySnapshot, MemoryTracker};

pub type BufferId = u64;

/// Virtual GPU Memory Engine managing aligned host System RAM buffers, slab pools, and quotas for a virtual device.
#[derive(Debug, Clone)]
pub struct VirtualMemoryEngine {
    inner: Arc<EngineInner>,
}

#[derive(Debug)]
struct EngineInner {
    device_id: String,
    policy: MemoryPolicy,
    pool: Mutex<MemoryPool>,
    tracker: MemoryTracker,
    next_buffer_id: AtomicU64,
}

impl VirtualMemoryEngine {
    pub fn new(device_id: impl Into<String>, policy: MemoryPolicy) -> Self {
        let id = device_id.into();
        Self {
            inner: Arc::new(EngineInner {
                device_id: id.clone(),
                policy,
                pool: Mutex::new(MemoryPool::new()),
                tracker: MemoryTracker::new(id),
                next_buffer_id: AtomicU64::new(1),
            }),
        }
    }

    pub fn device_id(&self) -> &str {
        &self.inner.device_id
    }

    pub fn policy(&self) -> &MemoryPolicy {
        &self.inner.policy
    }

    /// Logical operation: `allocate(size_bytes)`.
    pub fn allocate(&self, size_bytes: usize) -> JxResult<DeviceBuffer> {
        self.allocate_aligned(size_bytes, None)
    }

    /// Allocates an aligned virtual device buffer backed by host System RAM.
    pub fn allocate_aligned(
        &self,
        size_bytes: usize,
        alignment: Option<usize>,
    ) -> JxResult<DeviceBuffer> {
        if size_bytes == 0 {
            return Err(JxError::InvalidArgument(
                "buffer allocation size_bytes must be > 0".to_string(),
            ));
        }

        let align = self.inner.policy.select_alignment(size_bytes, alignment);
        let planned_capacity = MemoryPool::bucket_size_for(size_bytes, &self.inner.policy)
            .unwrap_or_else(|| (size_bytes + align - 1) & !(align - 1))
            as u64;

        let mut pool = self
            .inner
            .pool
            .lock()
            .map_err(|_| JxError::Device("memory pool lock poisoned".into()))?;

        // Check if active capacity + new allocation fits within device budget.
        let current_active = self.inner.tracker.active_capacity_bytes();
        if current_active.saturating_add(planned_capacity) > self.inner.policy.budget_bytes {
            // Trim idle cached blocks under memory pressure before failing.
            pool.trim_all();
            self.inner.tracker.set_pool_cached_bytes(0);
            let available = self
                .inner
                .policy
                .budget_bytes
                .saturating_sub(current_active);
            return Err(JxError::OutOfMemory {
                requested_bytes: planned_capacity,
                available_bytes: available,
            });
        }

        // If approaching elevated pressure OR resident memory (active + cached + new) would
        // exceed budget_bytes, trim idle pool blocks before allocating from the OS (JXV-H02).
        if self
            .inner
            .policy
            .classify_pressure(current_active + planned_capacity)
            >= MemoryPressure::Elevated
            || current_active
                .saturating_add(pool.cached_bytes())
                .saturating_add(planned_capacity)
                > self.inner.policy.budget_bytes
        {
            // Only trim if this request won't immediately hit a cached block of matching size.
            let has_exact_hit = MemoryPool::bucket_size_for(size_bytes, &self.inner.policy)
                .is_some_and(|_| pool.cached_bytes() >= planned_capacity);
            if !has_exact_hit
                || current_active.saturating_add(pool.cached_bytes())
                    > self.inner.policy.budget_bytes
            {
                pool.trim_all();
                self.inner.tracker.set_pool_cached_bytes(0);
            }
        }

        let (block, hit) = pool.acquire(size_bytes, align, &self.inner.policy)?;
        let actual_cap = block.capacity_bytes() as u64;
        // Post-check invariant: if active + pool_cached still exceeds budget (e.g. direct alloc), trim pool.
        if current_active
            .saturating_add(actual_cap)
            .saturating_add(pool.cached_bytes())
            > self.inner.policy.budget_bytes
        {
            pool.trim_all();
        }
        self.inner
            .tracker
            .set_pool_cached_bytes(pool.cached_bytes());
        self.inner
            .tracker
            .record_alloc(size_bytes as u64, actual_cap, hit);
        drop(pool);

        let id = self.inner.next_buffer_id.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer {
            inner: Arc::new(BufferInner {
                id,
                engine: Arc::clone(&self.inner),
                requested_bytes: size_bytes,
                capacity_bytes: actual_cap as usize,
                alignment: align,
                active_maps: AtomicUsize::new(0),
                freed_flag: AtomicBool::new(false),
                block: RwLock::new(Some(block)),
            }),
        })
    }

    /// Logical operation: explicitly frees the underlying memory of `buffer` immediately.
    /// Subsequent operations on `buffer` return an error instead of causing UB.
    pub fn free(&self, buffer: &DeviceBuffer) -> JxResult<()> {
        buffer.free()
    }

    /// Logical operation: `copy(src, dst)` between two virtual device buffers.
    pub fn copy(&self, src: &DeviceBuffer, dst: &DeviceBuffer) -> JxResult<()> {
        src.copy_to(dst)
    }

    /// Logical operation: `fill(buffer, byte_value)`.
    pub fn fill(&self, buffer: &DeviceBuffer, value: u8) -> JxResult<()> {
        buffer.fill(value)
    }

    /// Logical operation: `synchronize()` — issues a full sequentially consistent memory fence
    /// ensuring all prior host/worker writes to virtual device buffers are globally visible.
    pub fn synchronize(&self) -> JxResult<()> {
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(())
    }

    /// Trims all idle cached blocks in the slab pool.
    pub fn trim_pool(&self) -> JxResult<u64> {
        let mut pool = self
            .inner
            .pool
            .lock()
            .map_err(|_| JxError::Device("memory pool lock poisoned".into()))?;
        let freed = pool.trim_all();
        self.inner.tracker.set_pool_cached_bytes(0);
        Ok(freed)
    }

    pub fn snapshot(&self) -> MemorySnapshot {
        self.inner.tracker.snapshot(&self.inner.policy)
    }

    pub fn pool_stats(&self) -> JxResult<PoolStats> {
        let pool = self
            .inner
            .pool
            .lock()
            .map_err(|_| JxError::Device("memory pool lock poisoned".into()))?;
        Ok(pool.stats())
    }
}

#[derive(Debug)]
struct BufferInner {
    id: BufferId,
    engine: Arc<EngineInner>,
    requested_bytes: usize,
    capacity_bytes: usize,
    alignment: usize,
    active_maps: AtomicUsize,
    freed_flag: AtomicBool,
    block: RwLock<Option<AlignedBlock>>,
}

impl BufferInner {
    fn return_block_to_engine(&self, block: AlignedBlock) {
        self.engine
            .tracker
            .record_free(self.requested_bytes as u64, self.capacity_bytes as u64);
        let active_after = self.engine.tracker.active_capacity_bytes();
        if let Ok(mut pool) = self.engine.pool.lock() {
            pool.release(block, &self.engine.policy, active_after);
            self.engine
                .tracker
                .set_pool_cached_bytes(pool.cached_bytes());
        }
    }

    /// Atomically frees the backing block if and only if no `map()` / `map_mut()` guard is active.
    /// Uses `try_write()` so concurrent mappers cannot race with `free()` (JXV-H02).
    fn try_free_if_unmapped(&self) -> JxResult<()> {
        if self.freed_flag.load(Ordering::Acquire) {
            return Err(JxError::Device(format!(
                "buffer {} has already been freed",
                self.id
            )));
        }

        let mut guard = match self.block.try_write() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => {
                if self.freed_flag.load(Ordering::Acquire) {
                    return Err(JxError::Device(format!(
                        "buffer {} has already been freed",
                        self.id
                    )));
                }
                return Err(JxError::Device(format!(
                    "cannot free buffer {} while it is mapped",
                    self.id
                )));
            }
            Err(TryLockError::Poisoned(_)) => {
                return Err(JxError::Device("buffer lock poisoned".into()));
            }
        };

        let Some(block) = guard.take() else {
            return Err(JxError::Device(format!(
                "buffer {} has already been freed",
                self.id
            )));
        };
        self.freed_flag.store(true, Ordering::Release);
        drop(guard);
        self.return_block_to_engine(block);
        Ok(())
    }

    fn release_block_on_drop(&self) {
        if let Ok(mut guard) = self.block.write() {
            if let Some(block) = guard.take() {
                self.freed_flag.store(true, Ordering::Release);
                drop(guard);
                self.return_block_to_engine(block);
            }
        }
    }
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        self.release_block_on_drop();
    }
}

/// Reference-counted handle to a virtual device buffer backed by aligned host System RAM.
#[derive(Debug, Clone)]
pub struct DeviceBuffer {
    inner: Arc<BufferInner>,
}

impl DeviceBuffer {
    pub fn id(&self) -> BufferId {
        self.inner.id
    }

    pub fn device_id(&self) -> &str {
        &self.inner.engine.device_id
    }

    pub fn size_bytes(&self) -> usize {
        self.inner.requested_bytes
    }

    pub fn capacity_bytes(&self) -> usize {
        self.inner.capacity_bytes
    }

    pub fn alignment(&self) -> usize {
        self.inner.alignment
    }

    pub fn is_freed(&self) -> bool {
        self.inner.freed_flag.load(Ordering::Acquire)
    }

    pub fn is_mapped(&self) -> bool {
        self.inner.active_maps.load(Ordering::Acquire) > 0
    }

    pub fn active_map_count(&self) -> usize {
        self.inner.active_maps.load(Ordering::Acquire)
    }

    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Explicitly releases the backing memory block before the handle is dropped.
    /// Atomically fails if the buffer is currently mapped or already freed.
    pub fn free(&self) -> JxResult<()> {
        self.inner.try_free_if_unmapped()
    }

    /// Logical operation: `fill(value)` — fills all requested bytes of the buffer with `value`.
    pub fn fill(&self, value: u8) -> JxResult<()> {
        let mut guard = self.map_mut()?;
        guard.fill(value);
        Ok(())
    }

    /// Logical operation: `copy_to(dst)` — copies `self.size_bytes()` into `dst`.
    pub fn copy_to(&self, dst: &DeviceBuffer) -> JxResult<()> {
        if self.inner.id == dst.inner.id {
            return Ok(());
        }
        if self.size_bytes() > dst.size_bytes() {
            return Err(JxError::InvalidArgument(format!(
                "source buffer ({} B) exceeds destination buffer ({} B)",
                self.size_bytes(),
                dst.size_bytes()
            )));
        }
        let src_guard = self.map()?;
        let mut dst_guard = dst.map_mut()?;
        dst_guard[..self.size_bytes()].copy_from_slice(&src_guard[..self.size_bytes()]);
        Ok(())
    }

    /// Logical operation: `map()` — acquires read-only mapped access to host memory.
    pub fn map(&self) -> JxResult<BufferMapGuard<'_>> {
        if self.is_freed() {
            return Err(JxError::Device(format!(
                "cannot map freed buffer {}",
                self.inner.id
            )));
        }
        let guard = self
            .inner
            .block
            .read()
            .map_err(|_| JxError::Device("buffer lock poisoned".into()))?;
        if guard.is_none() {
            return Err(JxError::Device(format!(
                "cannot map freed buffer {}",
                self.inner.id
            )));
        }
        self.inner.active_maps.fetch_add(1, Ordering::AcqRel);
        Ok(BufferMapGuard {
            buffer: self,
            guard,
        })
    }

    /// Logical operation: `map_mut()` — acquires exclusive read/write mapped access to host memory.
    pub fn map_mut(&self) -> JxResult<BufferMapMutGuard<'_>> {
        if self.is_freed() {
            return Err(JxError::Device(format!(
                "cannot map_mut freed buffer {}",
                self.inner.id
            )));
        }
        let guard = self
            .inner
            .block
            .write()
            .map_err(|_| JxError::Device("buffer lock poisoned".into()))?;
        if guard.is_none() {
            return Err(JxError::Device(format!(
                "cannot map_mut freed buffer {}",
                self.inner.id
            )));
        }
        self.inner.active_maps.fetch_add(1, Ordering::AcqRel);
        Ok(BufferMapMutGuard {
            buffer: self,
            guard,
        })
    }

    /// Logical operation: `unmap(guard)` — explicitly drops a mapping guard.
    pub fn unmap_read(guard: BufferMapGuard<'_>) {
        drop(guard);
    }

    /// Logical operation: `unmap_mut(guard)` — explicitly drops a mutable mapping guard.
    pub fn unmap_mut(guard: BufferMapMutGuard<'_>) {
        drop(guard);
    }

    ///Logical operation: `synchronize()` — ensures memory visibility across worker threads.
    pub fn synchronize(&self) -> JxResult<()> {
        if self.is_freed() {
            return Err(JxError::Device(format!(
                "cannot synchronize freed buffer {}",
                self.inner.id
            )));
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(())
    }

    /// Writes a typed `f32` slice into the buffer with bounds checking.
    pub fn write_f32(&self, data: &[f32]) -> JxResult<()> {
        let byte_len = std::mem::size_of_val(data);
        let mut guard = self.map_mut()?;
        if byte_len > guard.len() {
            return Err(JxError::InvalidArgument(format!(
                "write_f32 length ({byte_len} B) exceeds buffer size ({} B)",
                guard.len()
            )));
        }
        // SAFETY: `data` is valid for `byte_len` bytes and `guard` is 64-byte aligned.
        let src_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        guard[..byte_len].copy_from_slice(src_bytes);
        Ok(())
    }

    /// Reads `count` `f32` elements from the buffer into a `Vec<f32>`.
    pub fn read_f32(&self, count: usize) -> JxResult<Vec<f32>> {
        let byte_len = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| JxError::InvalidArgument("read_f32 count overflow".into()))?;
        let guard = self.map()?;
        if byte_len > guard.len() {
            return Err(JxError::InvalidArgument(format!(
                "read_f32 length ({byte_len} B) exceeds buffer size ({} B)",
                guard.len()
            )));
        }
        let mut out = vec![0.0f32; count];
        // SAFETY: `out` has exact byte length `byte_len`.
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
        dst_bytes.copy_from_slice(&guard[..byte_len]);
        Ok(out)
    }
}

pub struct BufferMapGuard<'a> {
    buffer: &'a DeviceBuffer,
    guard: RwLockReadGuard<'a, Option<AlignedBlock>>,
}

impl Deref for BufferMapGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.guard
            .as_ref()
            .expect("mapped buffer guaranteed present")
            .as_slice()
    }
}

impl Drop for BufferMapGuard<'_> {
    fn drop(&mut self) {
        self.buffer.inner.active_maps.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct BufferMapMutGuard<'a> {
    buffer: &'a DeviceBuffer,
    guard: RwLockWriteGuard<'a, Option<AlignedBlock>>,
}

impl Deref for BufferMapMutGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.guard
            .as_ref()
            .expect("mapped buffer guaranteed present")
            .as_slice()
    }
}

impl DerefMut for BufferMapMutGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard
            .as_mut()
            .expect("mapped buffer guaranteed present")
            .as_mut_slice()
    }
}

impl Drop for BufferMapMutGuard<'_> {
    fn drop(&mut self) {
        self.buffer.inner.active_maps.fetch_sub(1, Ordering::AcqRel);
    }
}
