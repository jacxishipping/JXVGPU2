//! Per-device kernel execution telemetry shared between the kernel engine and the monitor.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Atomic kernel execution counters tracked per virtual device.
#[derive(Debug, Default)]
pub struct KernelTelemetryCounters {
    pub kernels_executed: AtomicU64,
    pub total_kernel_exec_us: AtomicU64,
    pub total_scheduler_wait_us: AtomicU64,
    pub last_kernel_exec_us: AtomicU64,
}

impl KernelTelemetryCounters {
    /// Records one completed kernel dispatch. `exec_us` is the measured kernel
    /// execution time; `wait_us` is scheduler queue latency when the dispatch path
    /// exposes it (kernel-engine dispatches record `0`).
    pub fn record(&self, exec_us: u64, wait_us: u64) {
        self.kernels_executed.fetch_add(1, Ordering::Relaxed);
        self.total_kernel_exec_us
            .fetch_add(exec_us, Ordering::Relaxed);
        self.total_scheduler_wait_us
            .fetch_add(wait_us, Ordering::Relaxed);
        self.last_kernel_exec_us.store(exec_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> KernelMetricsSnapshot {
        let count = self.kernels_executed.load(Ordering::Relaxed);
        let total_exec = self.total_kernel_exec_us.load(Ordering::Relaxed);
        let total_wait = self.total_scheduler_wait_us.load(Ordering::Relaxed);
        KernelMetricsSnapshot {
            kernels_executed: count,
            mean_kernel_exec_us: if count > 0 {
                (total_exec as f64) / (count as f64)
            } else {
                0.0
            },
            last_kernel_exec_us: self.last_kernel_exec_us.load(Ordering::Relaxed),
            mean_scheduler_latency_us: if count > 0 {
                (total_wait as f64) / (count as f64)
            } else {
                0.0
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelMetricsSnapshot {
    pub kernels_executed: u64,
    pub mean_kernel_exec_us: f64,
    pub last_kernel_exec_us: u64,
    pub mean_scheduler_latency_us: f64,
}
