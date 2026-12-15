pub mod capabilities;
pub mod device_context;
pub mod device_profile;
pub mod manager;
pub mod virtual_device;

pub use capabilities::{DeviceCapabilities, DeviceKind, ExecutionBackend, MemoryBacking};
pub use device_context::{ContextId, ContextQuota, DeviceContext};
pub use device_profile::{DeviceConfig, DeviceProfile, SchedulingHint};
pub use manager::{DeviceManager, ResourceUsageSummary};
pub use virtual_device::{DeviceHealth, DeviceState, VirtualDevice};
