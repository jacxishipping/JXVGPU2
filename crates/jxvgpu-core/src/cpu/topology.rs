use crate::cpu::capabilities::AffinityCapabilities;

#[derive(Debug, Clone)]
pub struct CoreTopology {
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub smt_enabled: bool,
}

/// Detects physical cores, logical processors, and SMT / Hyper-Threading state.
pub fn detect_topology() -> CoreTopology {
    let fallback_logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformationEx, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };
        // Defined in Windows SDK winnt.h: #define LTP_PC_SMT 0x1
        const LTP_PC_SMT: u8 = 0x1;

        let mut required_bytes: u32 = 0;
        // SAFETY: First call with null buffer queries required byte count.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                std::ptr::null_mut(),
                &mut required_bytes,
            );
        }

        if required_bytes > 0 {
            let mut buffer = vec![0u8; required_bytes as usize];
            // SAFETY: `buffer` has at least `required_bytes` capacity.
            let ok = unsafe {
                GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    buffer.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                    &mut required_bytes,
                )
            };

            if ok != 0 {
                let mut offset = 0usize;
                let mut physical = 0usize;
                let mut logical = 0usize;
                let mut smt = false;

                while offset < required_bytes as usize {
                    // SAFETY: Windows writes properly sized variable-length entries with `Size`.
                    let entry = unsafe {
                        &*(buffer.as_ptr().add(offset)
                            as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
                    };
                    if entry.Size == 0 {
                        break;
                    }
                    if entry.Relationship == RelationProcessorCore {
                        physical += 1;
                        // SAFETY: `Relationship == RelationProcessorCore` selects `Anonymous.Processor`.
                        let proc_rel = unsafe { &entry.Anonymous.Processor };
                        if (proc_rel.Flags & LTP_PC_SMT) != 0 {
                            smt = true;
                        }
                        let group_count = proc_rel.GroupCount as usize;
                        let group_ptr = proc_rel.GroupMask.as_ptr();
                        for g in 0..group_count {
                            // SAFETY: `GroupCount` elements follow `GroupMask` within `entry.Size`.
                            let gm = unsafe { &*group_ptr.add(g) };
                            logical += gm.Mask.count_ones() as usize;
                        }
                    }
                    offset += entry.Size as usize;
                }

                if physical > 0 && logical > 0 {
                    return CoreTopology {
                        physical_cores: physical,
                        logical_cores: logical,
                        smt_enabled: smt || logical > physical,
                    };
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        use std::collections::BTreeSet;
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut logical = 0usize;
            let mut physical_set: BTreeSet<(String, String)> = BTreeSet::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if let Some(rest) = name.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                        logical += 1;
                        let topo = entry.path().join("topology");
                        let pkg = std::fs::read_to_string(topo.join("physical_package_id"))
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        let core = std::fs::read_to_string(topo.join("core_id"))
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        if !core.is_empty() {
                            physical_set.insert((pkg, core));
                        }
                    }
                }
            }
            if logical > 0 {
                let physical = if !physical_set.is_empty() {
                    physical_set.len()
                } else {
                    logical
                };
                return CoreTopology {
                    physical_cores: physical,
                    logical_cores: logical,
                    smt_enabled: logical > physical,
                };
            }
        }
    }

    CoreTopology {
        physical_cores: fallback_logical,
        logical_cores: fallback_logical,
        smt_enabled: false,
    }
}

/// Detects OS processor affinity support and current process/system affinity masks where available.
pub fn detect_affinity_capabilities() -> AffinityCapabilities {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};

        let mut proc_mask: usize = 0;
        let mut sys_mask: usize = 0;
        // SAFETY: `GetCurrentProcess()` returns a pseudo-handle; output pointers are valid.
        let ok =
            unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) };
        if ok != 0 {
            return AffinityCapabilities {
                supported: true,
                process_affinity_mask: Some(proc_mask as u64),
                system_affinity_mask: Some(sys_mask as u64),
            };
        }
    }

    #[cfg(target_os = "linux")]
    {
        AffinityCapabilities {
            supported: true,
            process_affinity_mask: None,
            system_affinity_mask: None,
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        AffinityCapabilities {
            supported: false,
            process_affinity_mask: None,
            system_affinity_mask: None,
        }
    }
}
