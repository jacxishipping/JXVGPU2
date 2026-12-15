use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use jxvgpu_core::JxResult;

use crate::allocator::AlignedBlock;
use crate::memory_policy::{AllocationStrategy, MemoryPolicy};

/// Minimum power-of-two bucket size in the slab pool (4 KiB).
const MIN_BUCKET_BYTES: usize = 4096;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PoolStats {
    pub cached_bytes: u64,
    pub cached_blocks: usize,
    pub bucket_count: usize,
}

/// Segregated size-class memory pool for aligned host RAM blocks.
#[derive(Debug, Default)]
pub struct MemoryPool {
    /// Keyed by `(bucket_capacity_bytes, alignment_bytes)`.
    buckets: BTreeMap<(usize, usize), Vec<AlignedBlock>>,
    cached_bytes: u64,
}

impl MemoryPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes the power-of-two bucket size for a pooled allocation, or `None` if too large.
    pub fn bucket_size_for(requested_bytes: usize, policy: &MemoryPolicy) -> Option<usize> {
        if policy.strategy == AllocationStrategy::DirectOnly
            || requested_bytes > policy.max_pooled_block_bytes
        {
            return None;
        }
        let size = requested_bytes
            .max(MIN_BUCKET_BYTES)
            .checked_next_power_of_two()?;
        if size <= policy.max_pooled_block_bytes {
            Some(size)
        } else {
            None
        }
    }

    /// Acquires an `AlignedBlock` from the pool on hit, or allocates a fresh one on miss.
    /// Returns `(block, was_pool_hit)`.
    pub fn acquire(
        &mut self,
        requested_bytes: usize,
        alignment: usize,
        policy: &MemoryPolicy,
    ) -> JxResult<(AlignedBlock, bool)> {
        if let Some(bucket_bytes) = Self::bucket_size_for(requested_bytes, policy) {
            if let Some(list) = self.buckets.get_mut(&(bucket_bytes, alignment)) {
                if let Some(mut block) = list.pop() {
                    self.cached_bytes = self
                        .cached_bytes
                        .saturating_sub(block.capacity_bytes() as u64);
                    if policy.zero_on_reuse {
                        block.zero_fill();
                    }
                    block.set_requested_bytes(requested_bytes);
                    return Ok((block, true));
                }
            }

            let mut block = AlignedBlock::allocate_with_numa(
                bucket_bytes,
                alignment,
                policy.preferred_numa_node,
            )?;
            block.set_requested_bytes(requested_bytes);
            Ok((block, false))
        } else {
            let block = AlignedBlock::allocate_with_numa(
                requested_bytes,
                alignment,
                policy.preferred_numa_node,
            )?;
            Ok((block, false))
        }
    }

    /// Returns a block to the pool if within `max_pool_cached_bytes` AND total device `budget_bytes`,
    /// otherwise drops it immediately.
    pub fn release(
        &mut self,
        block: AlignedBlock,
        policy: &MemoryPolicy,
        active_capacity_bytes: u64,
    ) {
        let cap = block.capacity_bytes();
        let align = block.alignment();
        let cap_u64 = cap as u64;
        if policy.strategy == AllocationStrategy::Pooled
            && cap <= policy.max_pooled_block_bytes
            && cap.is_power_of_two()
            && self.cached_bytes.saturating_add(cap_u64) <= policy.max_pool_cached_bytes
            && active_capacity_bytes
                .saturating_add(self.cached_bytes)
                .saturating_add(cap_u64)
                <= policy.budget_bytes
        {
            self.cached_bytes += cap_u64;
            self.buckets.entry((cap, align)).or_default().push(block);
        }
        // Otherwise `block` is dropped here, returning memory to OS/allocator.
    }

    /// Frees all cached idle blocks back to the host allocator.
    pub fn trim_all(&mut self) -> u64 {
        let freed = self.cached_bytes;
        self.buckets.clear();
        self.cached_bytes = 0;
        freed
    }

    pub fn cached_bytes(&self) -> u64 {
        self.cached_bytes
    }

    pub fn stats(&self) -> PoolStats {
        let cached_blocks = self.buckets.values().map(Vec::len).sum();
        PoolStats {
            cached_bytes: self.cached_bytes,
            cached_blocks,
            bucket_count: self.buckets.len(),
        }
    }
}
