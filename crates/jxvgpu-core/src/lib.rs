pub mod config;
pub mod cpu;
pub mod error;
pub mod ffi;
pub mod telemetry;

pub use config::{DeviceResourceLimits, RuntimeConfig};
pub use cpu::capabilities::{
    AffinityCapabilities, CacheHierarchy, CacheLevelInfo, CpuCapabilities, FrequencyInfo,
    MemoryCapabilities, NumaTopology, SimdCapabilities, SimdTier,
};
pub use cpu::detection::{detect_cpu_capabilities, detect_system_memory};
pub use error::{JxError, JxResult};
pub use ffi::{AbiInfo, CppKernelBridge};
pub use telemetry::{KernelMetricsSnapshot, KernelTelemetryCounters};
