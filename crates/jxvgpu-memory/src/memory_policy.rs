use serde::{Deserialize, Serialize};

use crate::allocator::{
    DEFAULT_ALIGNMENT_BYTES, LARGE_BUFFER_THRESHOLD_BYTES, PAGE_ALIGNMENT_BYTES,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPressure {
    /// Usage < elevated threshold (default 75% of device budget).
    Normal,
    /// Usage >= elevated threshold; memory pool caches are trimmed on new allocations.
    Elevated,
    /// Usage >= critical threshold (default 90% of device budget).
    Critical,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum AllocationStrategy {
    /// Use size-class slab pool for small/medium buffers and direct OS allocation for large ones.
    Pooled,
    /// Bypass pool and allocate directly from aligned host heap.
    DirectOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPolicy {
    /// Maximum virtual device memory budget in bytes (backed by host System RAM).
    pub budget_bytes: u64,
    /// Maximum bytes retained idle inside the reusable slab pool.
    pub max_pool_cached_bytes: u64,
    /// Largest single allocation eligible for pooling (default 16 MiB).
    pub max_pooled_block_bytes: usize,
    /// Fraction of budget at which pressure becomes `Elevated`.
    pub elevated_pressure_ratio: f64,
    /// Fraction of budget at which pressure becomes `Critical`.
    pub critical_pressure_ratio: f64,
    pub strategy: AllocationStrategy,
    /// Zero-clear pooled buffers before handing them out to prevent cross-buffer data leakage.
    pub zero_on_reuse: bool,
    /// Opt-in NUMA node for new allocations (`None` = OS default first-touch placement).
    pub preferred_numa_node: Option<usize>,
}

impl MemoryPolicy {
    pub fn with_budget(budget_bytes: u64) -> Self {
        let max_pool_cached_bytes = (budget_bytes / 4).clamp(4 * 1024 * 1024, 256 * 1024 * 1024);
        Self {
            budget_bytes,
            max_pool_cached_bytes,
            max_pooled_block_bytes: 16 * 1024 * 1024,
            elevated_pressure_ratio: 0.75,
            critical_pressure_ratio: 0.90,
            strategy: AllocationStrategy::Pooled,
            zero_on_reuse: true,
            preferred_numa_node: None,
        }
    }

    /// Opt-in: bind new allocations to `node` so first-touch faults are served from it.
    /// Implemented on Linux via `mbind(MPOL_BIND)` for page-aligned (large) buffers;
    /// other platforms fall back to a plain allocation.
    pub fn with_numa_node(mut self, node: usize) -> Self {
        self.preferred_numa_node = Some(node);
        self
    }

    pub fn classify_pressure(&self, used_bytes: u64) -> MemoryPressure {
        if self.budget_bytes == 0 {
            return MemoryPressure::Critical;
        }
        let ratio = (used_bytes as f64) / (self.budget_bytes as f64);
        if ratio >= self.critical_pressure_ratio {
            MemoryPressure::Critical
        } else if ratio >= self.elevated_pressure_ratio {
            MemoryPressure::Elevated
        } else {
            MemoryPressure::Normal
        }
    }

    pub fn select_alignment(
        &self,
        requested_bytes: usize,
        requested_align: Option<usize>,
    ) -> usize {
        let base = if requested_bytes >= LARGE_BUFFER_THRESHOLD_BYTES {
            PAGE_ALIGNMENT_BYTES
        } else {
            DEFAULT_ALIGNMENT_BYTES
        };
        requested_align.unwrap_or(base).max(DEFAULT_ALIGNMENT_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numa_node_is_opt_in() {
        let policy = MemoryPolicy::with_budget(16 * 1024 * 1024);
        assert_eq!(policy.preferred_numa_node, None);
        assert_eq!(policy.with_numa_node(1).preferred_numa_node, Some(1));
    }
}
