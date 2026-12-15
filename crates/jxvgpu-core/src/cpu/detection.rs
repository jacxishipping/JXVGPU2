use crate::cpu::cache::detect_cache_hierarchy;
use crate::cpu::capabilities::{CpuCapabilities, MemoryCapabilities};
use crate::cpu::features::{detect_simd_capabilities, detect_vendor_and_model};
use crate::cpu::frequency::detect_frequency;
use crate::cpu::numa::detect_numa_topology;
use crate::cpu::topology::{detect_affinity_capabilities, detect_topology};
use crate::error::{JxError, JxResult};

/// Detects physical host system RAM (total and currently available).
/// Always explicitly identifies host RAM — never physical GPU VRAM.
pub fn detect_system_memory() -> JxResult<MemoryCapabilities> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;

        // SAFETY: `status` is zero-initialized with `dwLength` set to its exact struct size.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok == 0 {
            return Err(JxError::HardwareDetection(
                "Windows GlobalMemoryStatusEx failed".to_string(),
            ));
        }

        Ok(MemoryCapabilities {
            total_ram: status.ullTotalPhys,
            available_ram: status.ullAvailPhys,
            memory_kind: "System RAM (Host)".to_string(),
        })
    }

    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").map_err(|e| {
            JxError::HardwareDetection(format!("failed to read /proc/meminfo: {e}"))
        })?;
        let mut total_kib: Option<u64> = None;
        let mut avail_kib: Option<u64> = None;

        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            }
        }

        let total = total_kib.ok_or_else(|| {
            JxError::HardwareDetection("MemTotal missing in /proc/meminfo".into())
        })? * 1024;
        let avail = avail_kib.unwrap_or(0) * 1024;

        Ok(MemoryCapabilities {
            total_ram: total,
            available_ram: avail,
            memory_kind: "System RAM (Host)".to_string(),
        })
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Err(JxError::HardwareDetection(format!(
            "system memory detection not yet implemented for OS '{}'",
            std::env::consts::OS
        )))
    }
}

/// Runs full live hardware discovery for the host CPU and System RAM.
pub fn detect_cpu_capabilities() -> JxResult<CpuCapabilities> {
    let (vendor, model_name) = detect_vendor_and_model();
    let topology = detect_topology();
    let simd = detect_simd_capabilities();
    let cache = detect_cache_hierarchy();
    let frequency = detect_frequency();
    let numa = detect_numa_topology();
    let memory = detect_system_memory()?;
    let affinity = detect_affinity_capabilities();

    Ok(CpuCapabilities {
        architecture: std::env::consts::ARCH.to_string(),
        os: std::env::consts::OS.to_string(),
        vendor,
        model_name,
        physical_cores: topology.physical_cores,
        logical_cores: topology.logical_cores,
        smt_enabled: topology.smt_enabled,
        simd,
        cache,
        frequency,
        numa,
        memory,
        affinity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_real_host_cpu_and_memory() {
        let caps = detect_cpu_capabilities().expect("CPU capability detection failed");
        assert!(!caps.architecture.is_empty());
        assert!(!caps.model_name.is_empty());
        assert!(caps.physical_cores >= 1);
        assert!(caps.logical_cores >= caps.physical_cores);
        assert!(caps.memory.total_ram > 0);
        assert!(caps.memory.available_ram <= caps.memory.total_ram);
        assert_eq!(caps.memory.memory_kind, "System RAM (Host)");
        assert!(caps.numa.node_count >= 1);
    }

    #[test]
    fn serializes_capabilities_to_valid_json() {
        let caps = detect_cpu_capabilities().expect("CPU capability detection failed");
        let json = serde_json::to_string_pretty(&caps).expect("JSON serialization failed");
        assert!(json.contains("\"architecture\""));
        assert!(json.contains("\"physical_cores\""));
        assert!(json.contains("\"logical_cores\""));
        assert!(json.contains("\"simd\""));
        assert!(json.contains("\"memory\""));
    }
}
