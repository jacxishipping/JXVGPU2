//! Verifies that every SDK device handle draws from one process-wide quota pool
//! (a single test in this file: it deliberately exhausts the host budget).

use jxvgpu_api::JxVgpu;
use jxvgpu_core::JxError;
use jxvgpu_device::DeviceConfig;

fn small_device() -> DeviceConfig {
    DeviceConfig::cpu()
        .with_max_threads(1)
        .with_memory_budget_bytes(32 * 1024 * 1024)
}

#[test]
fn shared_runtime_enforces_host_wide_quotas_and_reclaims_on_drop() {
    let mut held = Vec::new();
    let mut denial = None;
    for _ in 0..64 {
        match JxVgpu::create_device(small_device()) {
            Ok(device) => held.push(device),
            Err(err) => {
                denial = Some(err);
                break;
            }
        }
    }

    let denial = denial.expect("shared runtime must eventually deny a device");
    assert!(
        matches!(
            denial,
            JxError::ResourceLimitExceeded(_) | JxError::OutOfMemory { .. }
        ),
        "unexpected denial: {denial:?}"
    );
    assert!(
        !held.is_empty(),
        "at least one device must exist before the denial"
    );
    let held_count = held.len();
    assert!(held_count <= 16, "max_virtual_devices must bound the pool");

    held.clear();
    JxVgpu::create_device(small_device())
        .expect("dropping handles must return their quota to the shared pool");
}
