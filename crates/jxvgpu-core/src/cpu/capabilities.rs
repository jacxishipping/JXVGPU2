use serde::{Deserialize, Serialize};

/// Ordered SIMD acceleration tiers selectable at runtime.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdTier {
    Scalar,
    Sse2,
    Sse42,
    Avx,
    Avx2,
    Avx2Fma,
    Avx512,
    Neon,
    Sve,
}

impl std::fmt::Display for SimdTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            SimdTier::Scalar => "Scalar",
            SimdTier::Sse2 => "SSE2",
            SimdTier::Sse42 => "SSE4.2",
            SimdTier::Avx => "AVX",
            SimdTier::Avx2 => "AVX2",
            SimdTier::Avx2Fma => "AVX2+FMA",
            SimdTier::Avx512 => "AVX-512",
            SimdTier::Neon => "ARM NEON",
            SimdTier::Sve => "ARM SVE",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SimdCapabilities {
    pub sse2: bool,
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512: bool,
    pub avx512_bw: bool,
    pub avx512_dq: bool,
    pub avx512_vl: bool,
    pub avx512_vnni: bool,
    pub avx512_bf16: bool,
    pub neon: bool,
    pub sve: bool,
}

impl SimdCapabilities {
    /// Returns the highest-width SIMD tier detected on the current hardware.
    pub fn best_tier(&self) -> SimdTier {
        if self.avx512 {
            SimdTier::Avx512
        } else if self.avx2 && self.fma {
            SimdTier::Avx2Fma
        } else if self.avx2 {
            SimdTier::Avx2
        } else if self.avx {
            SimdTier::Avx
        } else if self.sse4_2 {
            SimdTier::Sse42
        } else if self.sse2 {
            SimdTier::Sse2
        } else if self.sve {
            SimdTier::Sve
        } else if self.neon {
            SimdTier::Neon
        } else {
            SimdTier::Scalar
        }
    }

    /// Returns human-readable list of detected hardware SIMD accelerators.
    pub fn enabled_labels(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.sse2 {
            out.push("SSE2");
        }
        if self.sse4_2 {
            out.push("SSE4.2");
        }
        if self.avx {
            out.push("AVX");
        }
        if self.avx2 {
            out.push("AVX2");
        }
        if self.fma {
            out.push("FMA");
        }
        if self.f16c {
            out.push("F16C");
        }
        if self.avx512 {
            out.push("AVX-512F");
        }
        if self.avx512_bw {
            out.push("AVX-512BW");
        }
        if self.avx512_dq {
            out.push("AVX-512DQ");
        }
        if self.avx512_vl {
            out.push("AVX-512VL");
        }
        if self.avx512_vnni {
            out.push("AVX-512VNNI");
        }
        if self.avx512_bf16 {
            out.push("AVX-512BF16");
        }
        if self.neon {
            out.push("NEON");
        }
        if self.sve {
            out.push("SVE");
        }
        if out.is_empty() {
            out.push("Scalar");
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheLevelInfo {
    pub level: u8,
    pub cache_type: String,
    /// Size per cache instance in bytes.
    pub size_bytes: u64,
    /// Cache line size in bytes, if reported by OS.
    pub line_size_bytes: Option<u32>,
    /// Number of instances at this level (e.g., per-core L1/L2 vs shared L3).
    pub instances: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheHierarchy {
    pub l1_data_bytes: Option<u64>,
    pub l1_instruction_bytes: Option<u64>,
    pub l2_bytes: Option<u64>,
    pub l3_bytes: Option<u64>,
    pub cache_line_bytes: Option<u32>,
    pub levels: Vec<CacheLevelInfo>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct FrequencyInfo {
    /// Nominal or base frequency in MHz, if available from OS/CPUID.
    pub base_mhz: Option<u64>,
    /// Maximum turbo/boost frequency in MHz, if available from OS/CPUID.
    pub max_mhz: Option<u64>,
    /// Source of measurement (never fabricated).
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NumaTopology {
    pub node_count: usize,
    pub numa_available: bool,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryCapabilities {
    /// Total physical host System RAM in bytes.
    pub total_ram: u64,
    /// Currently available host System RAM in bytes.
    pub available_ram: u64,
    /// Always explicitly identifies host RAM (never physical VRAM).
    pub memory_kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AffinityCapabilities {
    pub supported: bool,
    pub process_affinity_mask: Option<u64>,
    pub system_affinity_mask: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpuCapabilities {
    pub architecture: String,
    pub os: String,
    pub vendor: String,
    pub model_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub smt_enabled: bool,
    pub simd: SimdCapabilities,
    pub cache: CacheHierarchy,
    pub frequency: FrequencyInfo,
    pub numa: NumaTopology,
    pub memory: MemoryCapabilities,
    pub affinity: AffinityCapabilities,
}
