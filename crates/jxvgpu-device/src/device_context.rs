use serde::{Deserialize, Serialize};

pub type ContextId = u64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ContextQuota {
    pub max_threads: usize,
    pub memory_budget_bytes: u64,
}

/// Isolated execution context bound to a single virtual device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceContext {
    pub id: ContextId,
    pub device_id: String,
    pub name: String,
    pub quota: ContextQuota,
    pub active: bool,
}

impl DeviceContext {
    pub fn new(id: ContextId, device_id: String, name: String, quota: ContextQuota) -> Self {
        Self {
            id,
            device_id,
            name,
            quota,
            active: true,
        }
    }

    pub fn deactivate(&mut self) {
        self.active = false;
    }
}
