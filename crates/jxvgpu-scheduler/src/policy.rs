use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SchedulingPolicy {
    /// Maximizes aggregate compute throughput across all assigned worker threads.
    Throughput,
    /// Minimizes task wakeup latency with brief spin-wait before parking.
    Latency,
    /// Balances throughput and wakeup latency for general workloads.
    Balanced,
    /// Caps worker concurrency and parks immediately when idle to reduce power draw.
    EnergyConscious,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub policy: SchedulingPolicy,
    pub num_workers: usize,
    /// Maximum queued tasks before backpressure rejects or blocks new submissions.
    pub max_queue_depth: usize,
    /// Default per-task execution timeout (`None` = no timeout unless specified on task).
    pub default_timeout: Option<Duration>,
    /// Whether worker threads should bind to distinct logical CPU cores where supported.
    pub enable_core_affinity: bool,
}

impl SchedulerConfig {
    pub fn for_workers(num_workers: usize, policy: SchedulingPolicy) -> Self {
        let effective_workers = match policy {
            SchedulingPolicy::EnergyConscious => (num_workers / 2).max(1),
            _ => num_workers.max(1),
        };
        Self {
            policy,
            num_workers: effective_workers,
            max_queue_depth: 1024,
            default_timeout: None,
            enable_core_affinity: false,
        }
    }

    /// Number of spin iterations before parking an idle worker thread.
    pub fn spin_iters(&self) -> u32 {
        match self.policy {
            SchedulingPolicy::Latency => 256,
            SchedulingPolicy::Balanced => 64,
            SchedulingPolicy::Throughput => 32,
            SchedulingPolicy::EnergyConscious => 0,
        }
    }
}
