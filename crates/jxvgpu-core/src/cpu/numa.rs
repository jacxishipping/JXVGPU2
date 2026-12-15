use crate::cpu::capabilities::NumaTopology;

/// Detects host NUMA node topology using OS APIs.
pub fn detect_numa_topology() -> NumaTopology {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetNumaHighestNodeNumber(highest_node_number: *mut u32) -> i32;
        }

        let mut highest_node: u32 = 0;
        // SAFETY: `highest_node` is a valid mutable u32 pointer passed to Win32 kernel32 API.
        let ok = unsafe { GetNumaHighestNodeNumber(&mut highest_node) };
        if ok != 0 {
            let count = (highest_node as usize) + 1;
            return NumaTopology {
                node_count: count,
                numa_available: count > 1,
                source: "Windows GetNumaHighestNodeNumber".to_string(),
            };
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") {
            let count = entries
                .flatten()
                .filter(|e| {
                    let name = e.file_name();
                    let name = name.to_string_lossy();
                    name.strip_prefix("node").is_some_and(|rest| {
                        !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())
                    })
                })
                .count();
            if count > 0 {
                return NumaTopology {
                    node_count: count,
                    numa_available: count > 1,
                    source: "/sys/devices/system/node".to_string(),
                };
            }
        }
    }

    NumaTopology {
        node_count: 1,
        numa_available: false,
        source: "fallback-single-node".to_string(),
    }
}
