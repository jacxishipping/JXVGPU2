use crate::cpu::capabilities::FrequencyInfo;

/// Queries CPU nominal/max frequency where exposed by the OS or CPUID.
/// Reports `None` rather than guessing when frequency telemetry is inaccessible.
pub fn detect_frequency() -> FrequencyInfo {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Registry::{
            RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD,
        };

        let subkey: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0"
            .encode_utf16()
            .collect();
        let value_name: Vec<u16> = "~MHz\0".encode_utf16().collect();
        let mut mhz: u32 = 0;
        let mut size: u32 = std::mem::size_of::<u32>() as u32;

        // SAFETY: Valid null-terminated UTF-16 strings and properly sized output buffer.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                subkey.as_ptr(),
                value_name.as_ptr(),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                &mut mhz as *mut u32 as *mut _,
                &mut size,
            )
        };

        if status == 0 && mhz > 0 {
            return FrequencyInfo {
                base_mhz: Some(mhz as u64),
                max_mhz: None,
                source: "Windows Registry (CentralProcessor\\0\\~MHz)".to_string(),
            };
        }
    }

    #[cfg(target_os = "linux")]
    {
        let read_khz = |path: &str| -> Option<u64> {
            std::fs::read_to_string(path)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|khz| khz / 1000)
        };
        let base = read_khz("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency")
            .or_else(|| read_khz("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"));
        let max = read_khz("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
        if base.is_some() || max.is_some() {
            return FrequencyInfo {
                base_mhz: base,
                max_mhz: max,
                source: "/sys/devices/system/cpu/cpu0/cpufreq".to_string(),
            };
        }
    }

    FrequencyInfo {
        base_mhz: None,
        max_mhz: None,
        source: "unavailable".to_string(),
    }
}
