use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::capabilities::DeviceCapabilities;
use crate::device_context::{ContextId, ContextQuota, DeviceContext};
use crate::device_profile::DeviceProfile;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DeviceState {
    Uninitialized,
    Ready,
    Busy,
    Degraded,
    Destroyed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceHealth {
    pub device_id: String,
    pub state: DeviceState,
    pub healthy: bool,
    pub active_contexts: usize,
    pub reserved_context_memory_bytes: u64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualDevice {
    id: String,
    profile: DeviceProfile,
    capabilities: DeviceCapabilities,
    state: DeviceState,
    next_context_id: ContextId,
    contexts: BTreeMap<ContextId, DeviceContext>,
    reserved_context_memory_bytes: u64,
}

impl VirtualDevice {
    pub(crate) fn new(
        id: String,
        profile: DeviceProfile,
        capabilities: DeviceCapabilities,
    ) -> Self {
        Self {
            id,
            profile,
            capabilities,
            state: DeviceState::Uninitialized,
            next_context_id: 1,
            contexts: BTreeMap::new(),
            reserved_context_memory_bytes: 0,
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    pub fn state(&self) -> DeviceState {
        self.state
    }

    pub fn initialize(&mut self) -> JxResult<()> {
        match self.state {
            DeviceState::Uninitialized => {
                self.state = DeviceState::Ready;
                Ok(())
            }
            DeviceState::Ready => Ok(()),
            DeviceState::Destroyed => Err(JxError::Device(format!(
                "cannot initialize destroyed device '{}'",
                self.id
            ))),
            other => Err(JxError::Device(format!(
                "device '{}' cannot transition to Ready from {:?}",
                self.id, other
            ))),
        }
    }

    /// Creates an isolated execution context with explicit resource quotas inside this device.
    pub fn create_context(
        &mut self,
        name: impl Into<String>,
        requested_threads: Option<usize>,
        requested_memory_bytes: Option<u64>,
    ) -> JxResult<DeviceContext> {
        if self.state != DeviceState::Ready && self.state != DeviceState::Busy {
            return Err(JxError::Device(format!(
                "cannot create context on device '{}' in state {:?}",
                self.id, self.state
            )));
        }

        let max_threads = requested_threads.unwrap_or(self.profile.max_threads);
        if max_threads == 0 || max_threads > self.profile.max_threads {
            return Err(JxError::ResourceLimitExceeded(format!(
                "context requested {} threads, but device '{}' allows 1..={}",
                max_threads, self.id, self.profile.max_threads
            )));
        }

        let remaining_mem = self
            .profile
            .memory_budget_bytes
            .saturating_sub(self.reserved_context_memory_bytes);
        let mem = requested_memory_bytes.unwrap_or(remaining_mem);
        if mem > remaining_mem {
            return Err(JxError::OutOfMemory {
                requested_bytes: mem,
                available_bytes: remaining_mem,
            });
        }

        let id = self.next_context_id;
        self.next_context_id += 1;

        let ctx = DeviceContext::new(
            id,
            self.id.clone(),
            name.into(),
            ContextQuota {
                max_threads,
                memory_budget_bytes: mem,
            },
        );
        self.reserved_context_memory_bytes += mem;
        self.contexts.insert(id, ctx.clone());
        Ok(ctx)
    }

    pub fn destroy_context(&mut self, context_id: ContextId) -> JxResult<()> {
        let mut ctx = self.contexts.remove(&context_id).ok_or_else(|| {
            JxError::Device(format!(
                "context {context_id} not found on device '{}'",
                self.id
            ))
        })?;
        ctx.deactivate();
        self.reserved_context_memory_bytes = self
            .reserved_context_memory_bytes
            .saturating_sub(ctx.quota.memory_budget_bytes);
        Ok(())
    }

    pub fn active_context_count(&self) -> usize {
        self.contexts.len()
    }

    pub fn health(&self) -> DeviceHealth {
        let healthy = matches!(self.state, DeviceState::Ready | DeviceState::Busy);
        let message = match self.state {
            DeviceState::Ready => "Virtual CPU compute device operational".to_string(),
            DeviceState::Busy => "Virtual CPU compute device executing workloads".to_string(),
            DeviceState::Uninitialized => "Device has not been initialized".to_string(),
            DeviceState::Degraded => "Device operating in degraded state".to_string(),
            DeviceState::Destroyed => "Device has been destroyed".to_string(),
        };
        DeviceHealth {
            device_id: self.id.clone(),
            state: self.state,
            healthy,
            active_contexts: self.contexts.len(),
            reserved_context_memory_bytes: self.reserved_context_memory_bytes,
            message,
        }
    }

    pub(crate) fn mark_destroyed(&mut self) {
        for ctx in self.contexts.values_mut() {
            ctx.deactivate();
        }
        self.contexts.clear();
        self.reserved_context_memory_bytes = 0;
        self.state = DeviceState::Destroyed;
    }
}
