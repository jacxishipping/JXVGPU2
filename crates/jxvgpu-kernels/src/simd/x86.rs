use jxvgpu_core::{SimdCapabilities, SimdTier};

/// Selects the highest safe x86/x86_64 SIMD tier supported by both CPU and optional ceiling.
pub fn select_x86_tier(simd: &SimdCapabilities, ceiling: Option<SimdTier>) -> SimdTier {
    let detected = if simd.avx512 {
        SimdTier::Avx512
    } else if simd.avx2 && simd.fma {
        SimdTier::Avx2Fma
    } else {
        SimdTier::Scalar
    };

    match ceiling {
        Some(cap) if cap < detected => {
            if cap >= SimdTier::Avx2Fma && simd.avx2 && simd.fma {
                SimdTier::Avx2Fma
            } else {
                SimdTier::Scalar
            }
        }
        _ => detected,
    }
}
