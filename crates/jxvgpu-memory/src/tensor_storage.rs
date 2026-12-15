use jxvgpu_core::{JxError, JxResult};

use crate::buffer::{DeviceBuffer, VirtualMemoryEngine};

/// Backing storage view for tensors over a reference-counted `DeviceBuffer`.
#[derive(Debug, Clone)]
pub struct TensorStorage {
    buffer: DeviceBuffer,
    byte_offset: usize,
    byte_len: usize,
}

impl TensorStorage {
    pub fn allocate(engine: &VirtualMemoryEngine, byte_len: usize) -> JxResult<Self> {
        let buffer = engine.allocate(byte_len)?;
        Ok(Self {
            buffer,
            byte_offset: 0,
            byte_len,
        })
    }

    pub fn from_buffer(buffer: DeviceBuffer) -> Self {
        let byte_len = buffer.size_bytes();
        Self {
            buffer,
            byte_offset: 0,
            byte_len,
        }
    }

    /// Creates a zero-copy sub-slice view into the same reference-counted `DeviceBuffer`.
    pub fn slice(&self, relative_offset: usize, byte_len: usize) -> JxResult<Self> {
        let end = relative_offset
            .checked_add(byte_len)
            .ok_or_else(|| JxError::InvalidArgument("tensor storage slice overflow".into()))?;
        if end > self.byte_len {
            return Err(JxError::InvalidArgument(format!(
                "tensor storage slice ({relative_offset}..{end}) exceeds storage length ({})",
                self.byte_len
            )));
        }
        Ok(Self {
            buffer: self.buffer.clone(),
            byte_offset: self.byte_offset + relative_offset,
            byte_len,
        })
    }

    pub fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }

    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::DEFAULT_ALIGNMENT_BYTES;
    use crate::memory_policy::{MemoryPolicy, MemoryPressure};

    #[test]
    fn buffer_lifecycle_alignment_pool_and_zero_leak() {
        let policy = MemoryPolicy::with_budget(32 * 1024 * 1024);
        let engine = VirtualMemoryEngine::new("JX-VGPU-CPU-0", policy);

        let b1 = engine.allocate(1024).expect("allocate b1");
        assert_eq!(b1.alignment(), DEFAULT_ALIGNMENT_BYTES);
        assert_eq!(b1.size_bytes(), 1024);

        // Verify pointer alignment is a multiple of 64 bytes.
        {
            let guard = b1.map().expect("map b1");
            assert_eq!((guard.as_ptr() as usize) % DEFAULT_ALIGNMENT_BYTES, 0);
        }

        // Fill, copy, and typed f32 roundtrip.
        let b2 = engine.allocate(1024).expect("allocate b2");
        engine.fill(&b1, 0xAB).expect("fill");
        engine.copy(&b1, &b2).expect("copy");
        {
            let g2 = b2.map().expect("map b2");
            assert!(g2.iter().all(|&b| b == 0xAB));
        }

        let floats = [1.25f32, -2.5, 3.75, 100.0];
        b1.write_f32(&floats).expect("write_f32");
        let read_back = b1.read_f32(4).expect("read_f32");
        assert_eq!(read_back, floats);

        engine.synchronize().expect("sync");

        // Explicit free returns block to slab pool and subsequent alloc hits pool with zeroed data!
        engine.free(&b1).expect("free b1");
        assert!(b1.is_freed());
        assert!(b1.map().is_err());

        let b3 = engine.allocate(1024).expect("allocate b3 (pool hit)");
        {
            let g3 = b3.map().expect("map b3");
            assert!(g3.iter().all(|&b| b == 0), "pooled reuse must zero-fill");
        }
        let snap = engine.snapshot();
        assert!(snap.pool_hits >= 1);
        assert!(!snap.is_physical_vram);
        assert_eq!(snap.memory_backing, "System RAM (Host)");

        drop(b2);
        drop(b3);
        let after_drop = engine.snapshot();
        assert_eq!(after_drop.active_buffer_count, 0);
        assert_eq!(after_drop.active_requested_bytes, 0);
        assert_eq!(after_drop.active_capacity_bytes, 0);

        engine.trim_pool().expect("trim pool");
        assert_eq!(engine.snapshot().pool_cached_bytes, 0);
    }

    #[test]
    fn enforces_quota_and_recovers_gracefully_from_oom() {
        let policy = MemoryPolicy::with_budget(64 * 1024); // 64 KiB budget
        let engine = VirtualMemoryEngine::new("JX-VGPU-CPU-0", policy);

        let b1 = engine.allocate(32 * 1024).expect("32 KiB fits");
        let b2 = engine
            .allocate(28 * 1024)
            .expect("28 KiB (rounds to 32 KiB bucket) fits");
        assert_eq!(engine.snapshot().pressure, MemoryPressure::Critical);

        // Exceeding quota fails cleanly without panicking.
        let oom = engine.allocate(4096);
        assert!(matches!(oom, Err(JxError::OutOfMemory { .. })));

        // Dropping b1 & b2 restores available budget and allows new allocation.
        drop(b1);
        drop(b2);
        let recovered = engine
            .allocate(32 * 1024)
            .expect("recovery allocation succeeds");
        assert_eq!(recovered.size_bytes(), 32 * 1024);

        // JXV-H02 invariant: active_capacity + pool_cached must never exceed budget_bytes.
        let snap = engine.snapshot();
        assert!(
            snap.active_capacity_bytes + snap.pool_cached_bytes <= snap.budget_bytes,
            "resident bytes ({} + {}) exceeded budget ({})",
            snap.active_capacity_bytes,
            snap.pool_cached_bytes,
            snap.budget_bytes
        );
    }

    #[test]
    fn concurrent_read_maps_track_refcount_and_block_free_atomically() {
        // JXV-H01 & JXV-H02 regression test
        let policy = MemoryPolicy::with_budget(16 * 1024 * 1024);
        let engine = VirtualMemoryEngine::new("JX-VGPU-CPU-0", policy);
        let buf = engine.allocate(4096).expect("alloc");

        let g1 = buf.map().expect("first read map");
        let g2 = buf.map().expect("second concurrent read map");
        assert!(buf.is_mapped());
        assert_eq!(buf.active_map_count(), 2);
        assert!(
            buf.free().is_err(),
            "cannot free while 2 readers are mapped"
        );

        drop(g1);
        assert!(
            buf.is_mapped(),
            "dropping one reader must NOT clear mapped state while second reader is active"
        );
        assert_eq!(buf.active_map_count(), 1);
        assert!(buf.free().is_err(), "cannot free while 1 reader is mapped");

        drop(g2);
        assert!(!buf.is_mapped());
        assert_eq!(buf.active_map_count(), 0);
        buf.free().expect("free succeeds once all maps dropped");
        assert!(buf.free().is_err(), "double-free must fail cleanly");
    }
}
