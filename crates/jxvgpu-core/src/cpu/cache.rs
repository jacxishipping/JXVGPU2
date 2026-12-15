#[cfg(windows)]
use std::collections::BTreeMap;

use crate::cpu::capabilities::{CacheHierarchy, CacheLevelInfo};

/// Detects CPU cache hierarchy from OS hardware tables. Never invents cache sizes.
pub fn detect_cache_hierarchy() -> CacheHierarchy {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{
            CacheData, CacheInstruction, CacheUnified, GetLogicalProcessorInformationEx,
            RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };

        let mut required_bytes: u32 = 0;
        // SAFETY: Queries required buffer size.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationCache,
                std::ptr::null_mut(),
                &mut required_bytes,
            );
        }

        if required_bytes > 0 {
            let mut buffer = vec![0u8; required_bytes as usize];
            // SAFETY: Buffer has `required_bytes` capacity.
            let ok = unsafe {
                GetLogicalProcessorInformationEx(
                    RelationCache,
                    buffer.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                    &mut required_bytes,
                )
            };

            if ok != 0 {
                let mut grouped: BTreeMap<(u8, String, u64, u32), u32> = BTreeMap::new();
                let mut offset = 0usize;

                while offset < required_bytes as usize {
                    // SAFETY: Windows writes variable-sized records with valid `Size`.
                    let entry = unsafe {
                        &*(buffer.as_ptr().add(offset)
                            as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
                    };
                    if entry.Size == 0 {
                        break;
                    }
                    if entry.Relationship == RelationCache {
                        // SAFETY: `Relationship == RelationCache` selects `Anonymous.Cache`.
                        let c = unsafe { &entry.Anonymous.Cache };
                        let ctype = if c.Type == CacheData {
                            "Data"
                        } else if c.Type == CacheInstruction {
                            "Instruction"
                        } else if c.Type == CacheUnified {
                            "Unified"
                        } else {
                            "Other"
                        };
                        let key = (
                            c.Level,
                            ctype.to_string(),
                            c.CacheSize as u64,
                            c.LineSize as u32,
                        );
                        *grouped.entry(key).or_insert(0) += 1;
                    }
                    offset += entry.Size as usize;
                }

                let mut hierarchy = CacheHierarchy::default();
                for ((level, ctype, size, line), instances) in grouped {
                    if hierarchy.cache_line_bytes.is_none() && line > 0 {
                        hierarchy.cache_line_bytes = Some(line);
                    }
                    match (level, ctype.as_str()) {
                        (1, "Data") => hierarchy.l1_data_bytes = Some(size),
                        (1, "Instruction") => hierarchy.l1_instruction_bytes = Some(size),
                        (2, _) => hierarchy.l2_bytes = Some(size),
                        (3, _) => hierarchy.l3_bytes = Some(size),
                        _ => {}
                    }
                    hierarchy.levels.push(CacheLevelInfo {
                        level,
                        cache_type: ctype,
                        size_bytes: size,
                        line_size_bytes: if line > 0 { Some(line) } else { None },
                        instances,
                    });
                }
                return hierarchy;
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut hierarchy = CacheHierarchy::default();
        let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut items: Vec<CacheLevelInfo> = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                let level = std::fs::read_to_string(path.join("level"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u8>().ok());
                let ctype = std::fs::read_to_string(path.join("type"))
                    .ok()
                    .map(|s| s.trim().to_string());
                let size_bytes = std::fs::read_to_string(path.join("size"))
                    .ok()
                    .and_then(|s| parse_linux_cache_size(s.trim()));
                let line = std::fs::read_to_string(path.join("coherency_line_size"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok());

                if let (Some(level), Some(ctype), Some(size_bytes)) = (level, ctype, size_bytes) {
                    if hierarchy.cache_line_bytes.is_none() {
                        hierarchy.cache_line_bytes = line;
                    }
                    match (level, ctype.as_str()) {
                        (1, "Data") => hierarchy.l1_data_bytes = Some(size_bytes),
                        (1, "Instruction") => hierarchy.l1_instruction_bytes = Some(size_bytes),
                        (2, _) => hierarchy.l2_bytes = Some(size_bytes),
                        (3, _) => hierarchy.l3_bytes = Some(size_bytes),
                        _ => {}
                    }
                    items.push(CacheLevelInfo {
                        level,
                        cache_type: ctype,
                        size_bytes,
                        line_size_bytes: line,
                        instances: 1,
                    });
                }
            }
            items.sort_by_key(|c| (c.level, c.cache_type.clone()));
            hierarchy.levels = items;
            return hierarchy;
        }
    }

    CacheHierarchy::default()
}

#[cfg(target_os = "linux")]
fn parse_linux_cache_size(raw: &str) -> Option<u64> {
    if let Some(num) = raw.strip_suffix('K') {
        num.parse::<u64>().ok().map(|v| v * 1024)
    } else if let Some(num) = raw.strip_suffix('M') {
        num.parse::<u64>().ok().map(|v| v * 1024 * 1024)
    } else {
        raw.parse::<u64>().ok()
    }
}
