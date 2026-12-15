use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use jxvgpu_core::config::MIN_DEVICE_MEMORY_BYTES;
use jxvgpu_core::{CpuCapabilities, JxError, JxResult, RuntimeConfig};

use crate::capabilities::DeviceCapabilities;
use crate::device_profile::{DeviceConfig, DeviceProfile};
use crate::virtual_device::{DeviceHealth, VirtualDevice};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResourceUsageSummary {
    pub active_devices: usize,
    pub max_virtual_devices: usize,
    pub committed_threads: usize,
    pub total_thread_budget: usize,
    pub committed_memory_bytes: u64,
    pub total_memory_budget_bytes: u64,
    pub thread_oversubscription_allowed: bool,
}

/// Manages lifecycle, enumeration, and host resource quotas for all virtual devices.
#[derive(Debug)]
pub struct DeviceManager {
    host: CpuCapabilities,
    config: RuntimeConfig,
    next_ordinal: usize,
    devices: BTreeMap<String, VirtualDevice>,
    committed_threads: usize,
    committed_memory_bytes: u64,
}

impl DeviceManager {
    pub fn new(host: CpuCapabilities, config: RuntimeConfig) -> JxResult<Self> {
        config.validate(&host)?;
        Ok(Self {
            host,
            config,
            next_ordinal: 0,
            devices: BTreeMap::new(),
            committed_threads: 0,
            committed_memory_bytes: 0,
        })
    }

    /// Creates, initializes, and registers a new native CPU virtual compute device.
    /// Enforces host-wide thread and RAM quotas to prevent oversubscription.
    pub fn create_device(&mut self, cfg: DeviceConfig) -> JxResult<String> {
        if self.devices.len() >= self.config.max_virtual_devices {
            return Err(JxError::ResourceLimitExceeded(format!(
                "maximum virtual device count ({}) reached",
                self.config.max_virtual_devices
            )));
        }

        let total_thread_budget = self.config.effective_global_thread_budget(&self.host);
        let remaining_threads = total_thread_budget.saturating_sub(self.committed_threads);

        let requested_threads = match cfg.max_threads {
            Some(0) => {
                return Err(JxError::InvalidArgument(
                    "device max_threads must be at least 1".to_string(),
                ));
            }
            Some(t) => t,
            None => {
                if remaining_threads == 0 {
                    return Err(JxError::ResourceLimitExceeded(format!(
                        "no unallocated CPU thread budget remaining ({}/{} threads committed)",
                        self.committed_threads, total_thread_budget
                    )));
                }
                remaining_threads
            }
        };

        if !self.config.allow_thread_oversubscription
            && self.committed_threads + requested_threads > total_thread_budget
        {
            return Err(JxError::ResourceLimitExceeded(format!(
                "requesting {} threads would exceed host thread budget ({} committed + {} requested > {} total)",
                requested_threads, self.committed_threads, requested_threads, total_thread_budget
            )));
        }

        let total_mem_budget = self.config.effective_global_memory_budget_bytes(&self.host);
        let remaining_mem = total_mem_budget.saturating_sub(self.committed_memory_bytes);

        let requested_mem = match cfg.memory_budget_bytes {
            Some(m) if m < MIN_DEVICE_MEMORY_BYTES => {
                return Err(JxError::InvalidArgument(format!(
                    "device memory_budget_bytes ({m}) must be at least {MIN_DEVICE_MEMORY_BYTES} bytes"
                )));
            }
            Some(m) => m,
            None => {
                if remaining_mem < MIN_DEVICE_MEMORY_BYTES {
                    return Err(JxError::OutOfMemory {
                        requested_bytes: MIN_DEVICE_MEMORY_BYTES,
                        available_bytes: remaining_mem,
                    });
                }
                remaining_mem
            }
        };

        if requested_mem > remaining_mem {
            return Err(JxError::OutOfMemory {
                requested_bytes: requested_mem,
                available_bytes: remaining_mem,
            });
        }

        let id = format!("JX-VGPU-CPU-{}", self.next_ordinal);
        self.next_ordinal += 1;

        let label = cfg.label.unwrap_or_else(|| id.clone());
        let profile = DeviceProfile {
            label,
            max_threads: requested_threads,
            memory_budget_bytes: requested_mem,
            simd_ceiling: cfg.simd_ceiling,
            scheduling_hint: cfg.scheduling_hint,
        };
        let caps = DeviceCapabilities::for_virtual_cpu(
            id.clone(),
            &self.host,
            requested_threads,
            requested_mem,
            cfg.simd_ceiling,
        );

        let mut device = VirtualDevice::new(id.clone(), profile, caps);
        device.initialize()?;

        self.committed_threads += requested_threads;
        self.committed_memory_bytes += requested_mem;
        self.devices.insert(id.clone(), device);

        Ok(id)
    }

    pub fn list_devices(&self) -> Vec<&VirtualDevice> {
        self.devices.values().collect()
    }

    pub fn get_device(&self, id: &str) -> JxResult<&VirtualDevice> {
        self.devices
            .get(id)
            .ok_or_else(|| JxError::DeviceNotFound(id.to_string()))
    }

    pub fn get_device_mut(&mut self, id: &str) -> JxResult<&mut VirtualDevice> {
        self.devices
            .get_mut(id)
            .ok_or_else(|| JxError::DeviceNotFound(id.to_string()))
    }

    /// Destroys a virtual device and immediately reclaims its CPU thread and RAM quotas.
    pub fn destroy_device(&mut self, id: &str) -> JxResult<()> {
        let mut dev = self
            .devices
            .remove(id)
            .ok_or_else(|| JxError::DeviceNotFound(id.to_string()))?;
        self.committed_threads = self
            .committed_threads
            .saturating_sub(dev.profile().max_threads);
        self.committed_memory_bytes = self
            .committed_memory_bytes
            .saturating_sub(dev.profile().memory_budget_bytes);
        dev.mark_destroyed();
        Ok(())
    }

    pub fn health_all(&self) -> Vec<DeviceHealth> {
        self.devices.values().map(VirtualDevice::health).collect()
    }

    pub fn resource_usage(&self) -> ResourceUsageSummary {
        ResourceUsageSummary {
            active_devices: self.devices.len(),
            max_virtual_devices: self.config.max_virtual_devices,
            committed_threads: self.committed_threads,
            total_thread_budget: self.config.effective_global_thread_budget(&self.host),
            committed_memory_bytes: self.committed_memory_bytes,
            total_memory_budget_bytes: self.config.effective_global_memory_budget_bytes(&self.host),
            thread_oversubscription_allowed: self.config.allow_thread_oversubscription,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_core::detect_cpu_capabilities;

    #[test]
    fn prevents_thread_oversubscription_across_virtual_devices() {
        let host = detect_cpu_capabilities().expect("host detection");
        let cfg = RuntimeConfig::default();
        let mut mgr = DeviceManager::new(host.clone(), cfg).expect("device manager");

        let half = (host.logical_cores / 2).max(1);
        let d0 = mgr
            .create_device(
                DeviceConfig::cpu()
                    .with_max_threads(half)
                    .with_memory_budget_bytes(64 * 1024 * 1024),
            )
            .expect("create d0");
        assert_eq!(d0, "JX-VGPU-CPU-0");

        // Requesting more than remaining threads must fail cleanly.
        let res = mgr.create_device(
            DeviceConfig::cpu()
                .with_max_threads(host.logical_cores)
                .with_memory_budget_bytes(64 * 1024 * 1024),
        );
        assert!(matches!(res, Err(JxError::ResourceLimitExceeded(_))));

        // Destroying d0 reclaims its thread and RAM quotas.
        mgr.destroy_device(&d0).expect("destroy d0");
        assert_eq!(mgr.resource_usage().committed_threads, 0);
        assert_eq!(mgr.resource_usage().committed_memory_bytes, 0);
    }

    #[test]
    fn enforces_isolated_context_quotas() {
        let host = detect_cpu_capabilities().expect("host detection");
        let mut mgr = DeviceManager::new(host, RuntimeConfig::default()).expect("manager");
        let id = mgr
            .create_device(
                DeviceConfig::cpu()
                    .with_max_threads(2)
                    .with_memory_budget_bytes(128 * 1024 * 1024),
            )
            .expect("device");

        let dev = mgr.get_device_mut(&id).expect("device lookup");
        let c1 = dev
            .create_context("client-a", Some(1), Some(64 * 1024 * 1024))
            .expect("c1");
        let c2 = dev
            .create_context("client-b", Some(1), Some(64 * 1024 * 1024))
            .expect("c2");
        assert_ne!(c1.id, c2.id);

        // Device RAM budget exhausted for new context reservations.
        let overflow = dev.create_context("client-c", Some(1), Some(16 * 1024 * 1024));
        assert!(matches!(overflow, Err(JxError::OutOfMemory { .. })));

        dev.destroy_context(c1.id).expect("destroy c1");
        assert_eq!(dev.active_context_count(), 1);
    }
}
