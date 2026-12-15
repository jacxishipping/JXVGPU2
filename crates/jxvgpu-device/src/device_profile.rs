use serde::{Deserialize, Serialize};

use jxvgpu_core::SimdTier;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SchedulingHint {
    Balanced,
    Throughput,
    Latency,
    EnergyConscious,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceConfig {
    /// Optional human-readable label for this virtual device.
    pub label: Option<String>,
    /// Requested CPU worker thread quota (None = use all remaining unallocated host budget).
    pub max_threads: Option<usize>,
    /// Requested host RAM memory budget in bytes (None = use remaining safe host budget).
    pub memory_budget_bytes: Option<u64>,
    /// Optional ISA ceiling (useful for forcing scalar fallback or reproducible tests).
    pub simd_ceiling: Option<SimdTier>,
    /// Preferred scheduling policy hint for Phase 2+ scheduler integration.
    pub scheduling_hint: SchedulingHint,
}

impl DeviceConfig {
    /// Creates a default native CPU virtual device configuration.
    pub fn cpu() -> Self {
        Self {
            label: None,
            max_threads: None,
            memory_budget_bytes: None,
            simd_ceiling: None,
            scheduling_hint: SchedulingHint::Balanced,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_max_threads(mut self, threads: usize) -> Self {
        self.max_threads = Some(threads);
        self
    }

    pub fn with_memory_budget_bytes(mut self, bytes: u64) -> Self {
        self.memory_budget_bytes = Some(bytes);
        self
    }

    pub fn with_simd_ceiling(mut self, tier: SimdTier) -> Self {
        self.simd_ceiling = Some(tier);
        self
    }

    pub fn with_scheduling_hint(mut self, hint: SchedulingHint) -> Self {
        self.scheduling_hint = hint;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceProfile {
    pub label: String,
    pub max_threads: usize,
    pub memory_budget_bytes: u64,
    pub simd_ceiling: Option<SimdTier>,
    pub scheduling_hint: SchedulingHint,
}
