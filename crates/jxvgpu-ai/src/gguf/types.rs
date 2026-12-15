use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" in little-endian
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;
pub const GGUF_MAX_ALIGNMENT: usize = 65_536;

/// GGML tensor quantization / storage types supported and validated by JX-VGPU.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q6K = 14,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> JxResult<Self> {
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            8 => Ok(GgmlType::Q8_0),
            14 => Ok(GgmlType::Q6K),
            30 => Ok(GgmlType::BF16),
            other => Err(JxError::Unsupported(format!(
                "GGML tensor type id {other} is not yet validated in JX-VGPU (supported: F32=0, F16=1, Q4_0=2, Q4_1=3, Q8_0=8, Q6_K=14, BF16=30)"
            ))),
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q8_0 => 32,
            GgmlType::Q6K => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::BF16 => 2,
            GgmlType::Q4_0 => 18, // 2B f16 scale + 16B nibbles
            GgmlType::Q4_1 => 20, // 2B f16 scale + 2B f16 min + 16B nibbles
            GgmlType::Q8_0 => 34, // 2B f16 scale + 32B int8
            GgmlType::Q6K => 210, // 128B ql + 64B qh + 16B scales + 2B f16 d
        }
    }

    pub fn byte_size_for_elements(self, numel: usize) -> JxResult<usize> {
        let blk_elems = self.block_elements();
        if !numel.is_multiple_of(blk_elems) {
            return Err(JxError::InvalidArgument(format!(
                "element count {numel} is not a multiple of block size {blk_elems} for {self:?}"
            )));
        }
        (numel / blk_elems)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| JxError::InvalidArgument("GGUF tensor byte size overflow".into()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum GgufMetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
    Array(Vec<GgufMetadataValue>),
}

impl GgufMetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufMetadataValue::UInt32(v) => Some(*v),
            GgufMetadataValue::UInt64(v) => u32::try_from(*v).ok(),
            GgufMetadataValue::Int32(v) if *v >= 0 => Some(*v as u32),
            GgufMetadataValue::Int64(v) if *v >= 0 => u32::try_from(*v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match self {
            GgufMetadataValue::Int32(v) => Some(*v),
            GgufMetadataValue::UInt32(v) => i32::try_from(*v).ok(),
            GgufMetadataValue::Int64(v) => i32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufMetadataValue::Float32(v) => Some(*v),
            GgufMetadataValue::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufMetadataValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufMetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufMetadataValue]> {
        match self {
            GgufMetadataValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub size_bytes: usize,
}

impl GgufTensorInfo {
    pub fn numel(&self) -> usize {
        self.dimensions
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d as usize))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ValidatedModelSpec {
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub tied_embeddings: bool,
    pub tensor_count: usize,
    pub backing_mode: String,
}
