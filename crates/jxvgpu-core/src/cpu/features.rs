use crate::cpu::capabilities::SimdCapabilities;

/// Detects runtime CPU SIMD instruction sets without assuming any fixed hardware.
pub fn detect_simd_capabilities() -> SimdCapabilities {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        SimdCapabilities {
            sse2: std::arch::is_x86_feature_detected!("sse2"),
            sse4_2: std::arch::is_x86_feature_detected!("sse4.2"),
            avx: std::arch::is_x86_feature_detected!("avx"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            f16c: std::arch::is_x86_feature_detected!("f16c"),
            avx512: std::arch::is_x86_feature_detected!("avx512f"),
            avx512_bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512_dq: std::arch::is_x86_feature_detected!("avx512dq"),
            avx512_vl: std::arch::is_x86_feature_detected!("avx512vl"),
            avx512_vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            avx512_bf16: std::arch::is_x86_feature_detected!("avx512bf16"),
            neon: false,
            sve: false,
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        SimdCapabilities {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            sve: std::arch::is_aarch64_feature_detected!("sve"),
            ..SimdCapabilities::default()
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdCapabilities::default()
    }
}

/// Queries CPU vendor and brand string directly from hardware CPUID on x86/x86_64,
/// or OS introspection on non-x86 platforms.
pub fn detect_vendor_and_model() -> (String, String) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::__cpuid;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::__cpuid;

        let vendor = {
            let res = __cpuid(0);
            let mut bytes = [0u8; 12];
            bytes[0..4].copy_from_slice(&res.ebx.to_le_bytes());
            bytes[4..8].copy_from_slice(&res.edx.to_le_bytes());
            bytes[8..12].copy_from_slice(&res.ecx.to_le_bytes());
            String::from_utf8_lossy(&bytes).trim().to_string()
        };

        let model = {
            let max_ext = __cpuid(0x8000_0000).eax;
            if max_ext >= 0x8000_0004 {
                let mut bytes = [0u8; 48];
                for (idx, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
                    .iter()
                    .enumerate()
                {
                    let r = __cpuid(*leaf);
                    let offset = idx * 16;
                    bytes[offset..offset + 4].copy_from_slice(&r.eax.to_le_bytes());
                    bytes[offset + 4..offset + 8].copy_from_slice(&r.ebx.to_le_bytes());
                    bytes[offset + 8..offset + 12].copy_from_slice(&r.ecx.to_le_bytes());
                    bytes[offset + 12..offset + 16].copy_from_slice(&r.edx.to_le_bytes());
                }
                let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                String::from_utf8_lossy(&bytes[..nul_pos])
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                "Unknown x86 CPU".to_string()
            }
        };

        (vendor, model)
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        #[cfg(target_os = "linux")]
        {
            if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
                let mut vendor = String::new();
                let mut model = String::new();
                for line in text.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        let val = v.trim();
                        if vendor.is_empty() && (key == "vendor_id" || key == "CPU implementer") {
                            vendor = val.to_string();
                        }
                        if model.is_empty()
                            && (key == "model name" || key == "Model" || key == "Hardware")
                        {
                            model = val.to_string();
                        }
                    }
                }
                return (
                    if vendor.is_empty() {
                        "Unknown".to_string()
                    } else {
                        vendor
                    },
                    if model.is_empty() {
                        std::env::consts::ARCH.to_string()
                    } else {
                        model
                    },
                );
            }
        }
        ("Unknown".to_string(), std::env::consts::ARCH.to_string())
    }
}
