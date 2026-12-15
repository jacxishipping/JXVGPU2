use serde::{Deserialize, Serialize};

use jxvgpu_core::{CpuCapabilities, SimdTier};

/// Explicit classification distinguishing software virtual compute devices from physical GPUs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DeviceKind {
    PhysicalGpu,
    VirtualCpuCompute,
    CpuExecutionWorker,
    DistributedRemoteWorker,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ExecutionBackend {
    NativeCpu,
}

impl std::fmt::Display for ExecutionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecutionBackend::NativeCpu => f.pad("Native CPU"),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MemoryBacking {
    HostSystemRam,
}

impl std::fmt::Display for MemoryBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryBacking::HostSystemRam => f.pad("System RAM (Host)"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub device_id: String,
    pub kind: DeviceKind,
    pub backend: ExecutionBackend,
    pub execution_mode: String,
    pub memory_backing: MemoryBacking,
    pub is_physical_gpu: bool,
    pub physical_gpu_required: bool,
    pub cuda_compatible: bool,
    pub opencl_compatible: bool,
    pub cpu_model: String,
    pub architecture: String,
    pub max_threads: usize,
    pub memory_budget_bytes: u64,
    pub active_simd_ceiling: SimdTier,
    pub detected_accelerators: Vec<String>,
    pub numa_nodes: usize,
}

impl DeviceCapabilities {
    pub fn for_virtual_cpu(
        device_id: String,
        host: &CpuCapabilities,
        max_threads: usize,
        memory_budget_bytes: u64,
        simd_ceiling: Option<SimdTier>,
    ) -> Self {
        let detected_best = host.simd.best_tier();
        let active_simd_ceiling = match simd_ceiling {
            Some(cap) if cap < detected_best => cap,
            _ => detected_best,
        };

        Self {
            device_id,
            kind: DeviceKind::VirtualCpuCompute,
            backend: ExecutionBackend::NativeCpu,
            execution_mode: "SIMD + Multithreading".to_string(),
            memory_backing: MemoryBacking::HostSystemRam,
            is_physical_gpu: false,
            physical_gpu_required: false,
            cuda_compatible: false,
            opencl_compatible: false,
            cpu_model: host.model_name.clone(),
            architecture: host.architecture.clone(),
            max_threads,
            memory_budget_bytes,
            active_simd_ceiling,
            detected_accelerators: host
                .simd
                .enabled_labels()
                .into_iter()
                .map(str::to_string)
                .collect(),
            numa_nodes: host.numa.node_count,
        }
    }
}
