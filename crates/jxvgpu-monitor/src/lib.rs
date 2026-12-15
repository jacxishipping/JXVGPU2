use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub use jxvgpu_core::telemetry::{KernelMetricsSnapshot, KernelTelemetryCounters};
use jxvgpu_core::{detect_cpu_capabilities, detect_system_memory, CpuCapabilities};
use jxvgpu_memory::MemorySnapshot;
use jxvgpu_scheduler::ExecutorMetrics;

/// Raw OS CPU time counters used to compute exact utilization between two samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTimeSample {
    pub idle_ticks: u64,
    pub busy_ticks: u64,
}

impl CpuTimeSample {
    /// Queries live host CPU time counters from the OS.
    /// Returns `None` if inaccessible; never fabricates utilization numbers.
    pub fn capture() -> Option<Self> {
        #[cfg(windows)]
        {
            #[repr(C)]
            #[derive(Default, Clone, Copy)]
            struct FileTime {
                low: u32,
                high: u32,
            }
            impl FileTime {
                fn as_u64(self) -> u64 {
                    ((self.high as u64) << 32) | (self.low as u64)
                }
            }

            #[link(name = "kernel32")]
            extern "system" {
                fn GetSystemTimes(
                    lp_idle_time: *mut FileTime,
                    lp_kernel_time: *mut FileTime,
                    lp_user_time: *mut FileTime,
                ) -> i32;
            }

            let mut idle = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            // SAFETY: Valid stack pointers passed to Win32 `GetSystemTimes`.
            let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
            if ok != 0 {
                let idle_ticks = idle.as_u64();
                // On Windows, kernel_time includes idle_time.
                let total_ticks = kernel.as_u64().saturating_add(user.as_u64());
                let busy_ticks = total_ticks.saturating_sub(idle_ticks);
                return Some(Self {
                    idle_ticks,
                    busy_ticks,
                });
            }
            None
        }

        #[cfg(target_os = "linux")]
        {
            let content = std::fs::read_to_string("/proc/stat").ok()?;
            let first = content.lines().next()?;
            let mut parts = first.split_whitespace();
            if parts.next()? != "cpu" {
                return None;
            }
            let vals: Vec<u64> = parts.filter_map(|p| p.parse::<u64>().ok()).collect();
            if vals.len() < 4 {
                return None;
            }
            let idle_ticks = vals[3].saturating_add(*vals.get(4).unwrap_or(&0));
            let total_ticks: u64 = vals.iter().copied().sum();
            let busy_ticks = total_ticks.saturating_sub(idle_ticks);
            Some(Self {
                idle_ticks,
                busy_ticks,
            })
        }

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            None
        }
    }

    /// Computes measured CPU utilization percentage `[0.0..=100.0]` between `prev` and `self`.
    pub fn utilization_percent_since(self, prev: CpuTimeSample) -> Option<f64> {
        let d_idle = self.idle_ticks.saturating_sub(prev.idle_ticks);
        let d_busy = self.busy_ticks.saturating_sub(prev.busy_ticks);
        let d_total = d_idle.saturating_add(d_busy);
        if d_total == 0 {
            return None;
        }
        Some(((d_busy as f64) / (d_total as f64)) * 100.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceTelemetry {
    pub device_id: String,
    pub memory: MemorySnapshot,
    pub executor: ExecutorMetrics,
    pub kernels: KernelMetricsSnapshot,
}

/// Complete host + virtual device telemetry snapshot.
/// Any hardware sensor unavailable on the host is explicitly `None` (never estimated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub timestamp_unix_ms: u64,
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub cpu_utilization_percent: Option<f64>,
    pub nominal_frequency_mhz: Option<u64>,
    pub thermal_celsius: Option<f32>,
    pub cache_perf_counters_available: bool,
    pub host_total_ram_bytes: u64,
    pub host_available_ram_bytes: u64,
    pub devices: Vec<DeviceTelemetry>,
}

/// Stateful telemetry collector computing real CPU utilization deltas across polling intervals.
pub struct TelemetryCollector {
    last_cpu_sample: Option<CpuTimeSample>,
    /// Static host capabilities detected once and reused across polling ticks.
    cached_host: Option<CpuCapabilities>,
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryCollector {
    pub fn new() -> Self {
        Self {
            last_cpu_sample: CpuTimeSample::capture(),
            cached_host: None,
        }
    }

    /// Captures a new telemetry snapshot. If no previous sample exists yet, waits briefly (`sample_window`)
    /// so `cpu_utilization_percent` reflects a real measured OS delta.
    pub fn collect(
        &mut self,
        host_fallback: &CpuCapabilities,
        devices: Vec<DeviceTelemetry>,
        sample_window: Duration,
    ) -> TelemetrySnapshot {
        if self.last_cpu_sample.is_none() {
            self.last_cpu_sample = CpuTimeSample::capture();
            if !sample_window.is_zero() {
                std::thread::sleep(sample_window);
            }
        }

        let current_sample = CpuTimeSample::capture();
        let cpu_util = match (self.last_cpu_sample, current_sample) {
            (Some(prev), Some(curr)) => {
                let util = curr.utilization_percent_since(prev);
                self.last_cpu_sample = Some(curr);
                util
            }
            _ => None,
        };

        // Full CPU detection (CPUID, registry/sysfs, topology, NUMA) is static and
        // comparatively expensive; detect it once and refresh only live memory counters.
        let live_host = self.cached_host.get_or_insert_with(|| {
            detect_cpu_capabilities().unwrap_or_else(|_| host_fallback.clone())
        });
        let live_memory = detect_system_memory().unwrap_or_else(|_| live_host.memory.clone());
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        TelemetrySnapshot {
            timestamp_unix_ms: ts,
            cpu_model: live_host.model_name.clone(),
            physical_cores: live_host.physical_cores,
            logical_cores: live_host.logical_cores,
            cpu_utilization_percent: cpu_util,
            nominal_frequency_mhz: live_host.frequency.base_mhz,
            thermal_celsius: read_thermal_celsius(),
            cache_perf_counters_available: false,
            host_total_ram_bytes: live_memory.total_ram,
            host_available_ram_bytes: live_memory.available_ram,
            devices,
        }
    }

    /// Formats a human-readable terminal monitoring frame.
    pub fn format_terminal_frame(snap: &TelemetrySnapshot) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "JX-VGPU Live Monitor | {} ({}P/{}L cores)\n",
            snap.cpu_model, snap.physical_cores, snap.logical_cores
        ));
        out.push_str(
            "================================================================================\n",
        );
        let cpu_str = snap
            .cpu_utilization_percent
            .map(|u| format!("{u:5.1}%"))
            .unwrap_or_else(|| "  n/a".to_string());
        let freq_str = snap
            .nominal_frequency_mhz
            .map(|m| format!("{m} MHz"))
            .unwrap_or_else(|| "unavailable".to_string());
        let temp_str = snap
            .thermal_celsius
            .map(|t| format!("{t:.1} C"))
            .unwrap_or_else(|| "unavailable".to_string());

        let total_gib = snap.host_total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let avail_gib = snap.host_available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let used_gib = (total_gib - avail_gib).max(0.0);

        out.push_str(&format!(
            "CPU Util : {cpu_str}   Clock : {freq_str}   Thermal : {temp_str}\n"
        ));
        out.push_str(&format!(
            "Host RAM : {used_gib:.2} / {total_gib:.2} GiB used ({avail_gib:.2} GiB available) [System RAM]\n"
        ));
        out.push_str(
            "--------------------------------------------------------------------------------\n",
        );
        out.push_str(&format!(
            "{:<15} {:<10} {:<10} {:<10} {:<12} {:<12} {:<8}\n",
            "DEVICE", "WORKERS", "QUEUE", "DONE/FAIL", "MEM ACTIVE", "POOL CACHE", "PRESSURE"
        ));
        for d in &snap.devices {
            let act_mib = d.memory.active_capacity_bytes as f64 / (1024.0 * 1024.0);
            let pool_mib = d.memory.pool_cached_bytes as f64 / (1024.0 * 1024.0);
            out.push_str(&format!(
                "{:<15} {:>2}/{:<7} {:>2}/{:<7} {:>4}/{:<5} {:>8.2} MiB {:>8.2} MiB {:?}\n",
                d.device_id,
                d.executor.active_workers,
                d.executor.num_workers,
                d.executor.queue_depth,
                d.executor.max_queue_depth,
                d.executor.completed_tasks,
                d.executor.failed_tasks,
                act_mib,
                pool_mib,
                d.memory.pressure
            ));
        }
        out
    }
}

fn read_thermal_celsius() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/sys/class/thermal/thermal_zone0/temp").ok()?;
        let milli = raw.trim().parse::<f32>().ok()?;
        Some(milli / 1000.0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_real_os_cpu_sample_and_formats_frame() {
        let host = detect_cpu_capabilities().expect("host");
        let mut collector = TelemetryCollector::new();
        std::thread::sleep(Duration::from_millis(25));
        let snap = collector.collect(&host, Vec::new(), Duration::from_millis(10));
        assert!(snap.host_total_ram_bytes > 0);
        assert!(snap.cpu_utilization_percent.is_some());
        let u = snap.cpu_utilization_percent.unwrap();
        assert!((0.0..=100.0).contains(&u));

        let frame = TelemetryCollector::format_terminal_frame(&snap);
        assert!(frame.contains("JX-VGPU Live Monitor"));
        assert!(frame.contains("System RAM"));
    }

    #[test]
    fn caches_static_host_capabilities_across_ticks() {
        let host = detect_cpu_capabilities().expect("host");
        let mut collector = TelemetryCollector::new();
        let first = collector.collect(&host, Vec::new(), Duration::ZERO);
        let cached = collector
            .cached_host
            .clone()
            .expect("host cached after first tick");
        let second = collector.collect(&host, Vec::new(), Duration::ZERO);

        assert_eq!(collector.cached_host.as_ref(), Some(&cached));
        assert_eq!(first.cpu_model, second.cpu_model);
        assert_eq!(first.physical_cores, second.physical_cores);
        assert_eq!(first.logical_cores, second.logical_cores);
        assert!(second.host_total_ram_bytes > 0);
        assert!(second.host_available_ram_bytes <= second.host_total_ram_bytes);
    }
}
