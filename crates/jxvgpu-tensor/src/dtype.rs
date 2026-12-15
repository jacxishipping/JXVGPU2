use serde::{Deserialize, Serialize};

use jxvgpu_core::{CpuCapabilities, JxError, JxResult};

/// Supported tensor element data types.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DType {
    /// 32-bit IEEE 754 floating point (4 bytes/element).
    F32,
    /// 16-bit IEEE 754 half-precision floating point (2 bytes/element).
    F16,
    /// 16-bit Brain Floating Point (2 bytes/element).
    BF16,
    /// 8-bit signed integer (1 byte/element).
    I8,
    /// 4-bit signed integer packed 2 elements per byte (`[-8..=7]`).
    I4,
}

impl DType {
    /// Number of bits per single logical element.
    pub fn bit_width(self) -> usize {
        match self {
            DType::F32 => 32,
            DType::F16 | DType::BF16 => 16,
            DType::I8 => 8,
            DType::I4 => 4,
        }
    }

    /// Computes the exact storage bytes required for `numel` elements, checking for overflow.
    pub fn storage_bytes_for(self, numel: usize) -> JxResult<usize> {
        match self {
            DType::F32 => numel.checked_mul(4),
            DType::F16 | DType::BF16 => numel.checked_mul(2),
            DType::I8 => Some(numel),
            DType::I4 => numel.checked_add(1).map(|n| n / 2),
        }
        .ok_or_else(|| JxError::InvalidArgument(format!("byte size overflow for {numel} {self:?}")))
    }

    /// Explicitly reports whether hardware-native conversion/compute instructions exist on `host`.
    /// Never advertises hardware-native FP16 or BF16 when the CPU does not support it.
    pub fn is_hardware_accelerated(self, host: &CpuCapabilities) -> bool {
        match self {
            DType::F32 => true,
            DType::F16 => host.simd.f16c,
            DType::BF16 => host.simd.avx512_bf16,
            DType::I8 => host.simd.avx2 || host.simd.avx512_bw || host.simd.neon,
            DType::I4 => false, // Sub-byte packed format uses software nibble unpack + SIMD compute
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::I8 => "i8",
            DType::I4 => "i4",
        };
        f.write_str(s)
    }
}

/// Converts IEEE 754 `f32` to IEEE 754 binary16 (`u16` bits) with round-to-nearest-even.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00; // Overflow to infinity
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let half_mant = (full_mant >> shift) as u16;
        let round_bit = (full_mant >> (shift - 1)) & 1;
        let sticky = full_mant & ((1 << (shift - 1)) - 1);
        let rounded = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | rounded;
    }

    let half_exp = (unbiased as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    let rounded = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
        half_mant + 1
    } else {
        half_mant
    };
    sign | (half_exp + rounded)
}

/// Converts IEEE 754 binary16 (`u16` bits) to `f32`.
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exp = ((half >> 10) & 0x1f) as u32;
    let mant = (half & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = mant << 13;
        return f32::from_bits(sign | 0x7f80_0000 | f32_mant);
    }

    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Converts `f32` to `bf16` (`u16` bits) with round-to-nearest-even.
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if ((bits >> 23) & 0xff) == 0xff && (bits & 0x007f_ffff) != 0 {
        // Preserve quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts `bf16` (`u16` bits) to `f32`.
pub fn bf16_to_f32(bf: u16) -> f32 {
    f32::from_bits((bf as u32) << 16)
}

/// Packs two 4-bit signed integers `[-8..=7]` into a single byte (`low` in bits `0..4`, `high` in `4..8`).
pub fn pack_i4_pair(low: i8, high: i8) -> u8 {
    let l = (low.clamp(-8, 7) as u8) & 0x0f;
    let h = (high.clamp(-8, 7) as u8) & 0x0f;
    l | (h << 4)
}

/// Unpacks a byte into two 4-bit signed integers `(low, high)` in `[-8..=7]`.
pub fn unpack_i4_pair(byte: u8) -> (i8, i8) {
    let low_raw = (byte & 0x0f) as i8;
    let high_raw = ((byte >> 4) & 0x0f) as i8;
    let low = if (low_raw & 0x08) != 0 {
        low_raw | -16i8
    } else {
        low_raw
    };
    let high = if (high_raw & 0x08) != 0 {
        high_raw | -16i8
    } else {
        high_raw
    };
    (low, high)
}
