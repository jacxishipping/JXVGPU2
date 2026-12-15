use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use jxvgpu_core::{JxError, JxResult};

use crate::gguf::mmap::{GgufBacking, MmapFile, SharedByteRegion};
use crate::gguf::types::{
    GgmlType, GgufMetadataValue, GgufTensorInfo, ValidatedModelSpec, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC, GGUF_MAX_ALIGNMENT,
};

const MAX_TENSOR_COUNT: usize = 100_000;
const MAX_KV_COUNT: usize = 100_000;
const MAX_STRING_BYTES: usize = 1_048_576;
const MAX_ARRAY_LEN: usize = 1_000_000;
const MAX_ARRAY_DEPTH: usize = 4;

/// Parsed and validated GGUF v2/v3 model container supporting demand-paged OS `mmap`
/// as well as owned in-memory byte buffers.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: BTreeMap<String, GgufMetadataValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    pub data_section_offset: usize,
    backing: Arc<GgufBacking>,
}

impl GgufFile {
    /// Opens a real `.gguf` file on disk via read-only OS memory mapping (demand-paged,
    /// avoiding full-file heap copies).
    pub fn open(path: impl AsRef<Path>) -> JxResult<Self> {
        let mmap = MmapFile::open_readonly(path.as_ref())?;
        Self::from_backing(Arc::new(GgufBacking::Mapped(mmap)))
    }

    /// Parses a GGUF v2 or v3 binary image from an owned byte buffer (primarily for tests
    /// and small embedded images).
    pub fn from_bytes(raw_bytes: Vec<u8>) -> JxResult<Self> {
        Self::from_backing(Arc::new(GgufBacking::Owned(raw_bytes)))
    }

    fn from_backing(backing: Arc<GgufBacking>) -> JxResult<Self> {
        let raw_bytes = backing.as_bytes();
        let mut cursor = Cursor::new(raw_bytes);

        let magic = cursor.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(JxError::InvalidArgument(format!(
                "invalid GGUF magic 0x{magic:08X} (expected 0x{GGUF_MAGIC:08X} 'GGUF')"
            )));
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(JxError::Unsupported(format!(
                "unsupported GGUF version {version} (only v2 and v3 are supported)"
            )));
        }

        let tensor_count = usize::try_from(cursor.read_u64()?)
            .map_err(|_| JxError::InvalidArgument("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(cursor.read_u64()?)
            .map_err(|_| JxError::InvalidArgument("GGUF kv_count overflow".into()))?;

        if tensor_count > MAX_TENSOR_COUNT || kv_count > MAX_KV_COUNT {
            return Err(JxError::InvalidArgument(
                "GGUF header counts exceed safety limits".into(),
            ));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let val = cursor.read_metadata_value(0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        if alignment == 0 || !alignment.is_power_of_two() || alignment > GGUF_MAX_ALIGNMENT {
            return Err(JxError::InvalidArgument(format!(
                "invalid GGUF general.alignment ({alignment}; must be power of two in 1..={GGUF_MAX_ALIGNMENT})"
            )));
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(JxError::InvalidArgument(format!(
                    "GGUF tensor '{name}' has invalid rank {n_dims}"
                )));
            }
            let mut dimensions = Vec::with_capacity(n_dims);
            let mut numel = 1usize;
            for _ in 0..n_dims {
                let d_u64 = cursor.read_u64()?;
                if d_u64 == 0 {
                    return Err(JxError::InvalidArgument(format!(
                        "GGUF tensor '{name}' has zero dimension"
                    )));
                }
                let d = usize::try_from(d_u64).map_err(|_| {
                    JxError::InvalidArgument(format!("GGUF tensor '{name}' dimension overflow"))
                })?;
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| JxError::InvalidArgument("GGUF tensor numel overflow".into()))?;
                dimensions.push(d_u64);
            }
            let ggml_type = GgmlType::from_u32(cursor.read_u32()?)?;
            let offset = cursor.read_u64()?;
            let size_bytes = ggml_type.byte_size_for_elements(numel)?;

            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dimensions,
                    ggml_type,
                    offset,
                    size_bytes,
                },
            );
        }

        let data_section_offset = align_up_checked(cursor.pos, alignment)?;
        for info in tensors.values() {
            let rel_off = usize::try_from(info.offset).map_err(|_| {
                JxError::InvalidArgument(format!("GGUF tensor '{}' offset overflow", info.name))
            })?;
            let start = data_section_offset
                .checked_add(rel_off)
                .ok_or_else(|| JxError::InvalidArgument("GGUF tensor offset overflow".into()))?;
            let end = start
                .checked_add(info.size_bytes)
                .ok_or_else(|| JxError::InvalidArgument("GGUF tensor end overflow".into()))?;
            if end > raw_bytes.len() {
                return Err(JxError::InvalidArgument(format!(
                    "GGUF tensor '{}' data ({start}..{end}) exceeds file size ({})",
                    info.name,
                    raw_bytes.len()
                )));
            }
        }

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_section_offset,
            backing,
        })
    }

    pub fn backing_mode(&self) -> &'static str {
        self.backing.mode_label()
    }

    pub fn file_size_bytes(&self) -> usize {
        self.backing.as_bytes().len()
    }

    /// Returns the raw byte slice for tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> JxResult<(&GgufTensorInfo, &[u8])> {
        let info = self.tensors.get(name).ok_or_else(|| {
            JxError::InvalidArgument(format!("GGUF tensor '{name}' not found in file"))
        })?;
        let rel_off = usize::try_from(info.offset)
            .map_err(|_| JxError::InvalidArgument("GGUF tensor offset overflow".into()))?;
        let start = self
            .data_section_offset
            .checked_add(rel_off)
            .ok_or_else(|| JxError::InvalidArgument("GGUF tensor start overflow".into()))?;
        let end = start
            .checked_add(info.size_bytes)
            .ok_or_else(|| JxError::InvalidArgument("GGUF tensor end overflow".into()))?;
        Ok((info, &self.backing.as_bytes()[start..end]))
    }

    /// Returns a zero-copy reference-counted `SharedByteRegion` backed directly by the
    /// underlying mmap/memory image (zero extra weight copies).
    pub fn tensor_region(&self, name: &str) -> JxResult<(&GgufTensorInfo, SharedByteRegion)> {
        let info = self.tensors.get(name).ok_or_else(|| {
            JxError::InvalidArgument(format!("GGUF tensor '{name}' not found in file"))
        })?;
        let rel_off = usize::try_from(info.offset)
            .map_err(|_| JxError::InvalidArgument("GGUF tensor offset overflow".into()))?;
        let start = self
            .data_section_offset
            .checked_add(rel_off)
            .ok_or_else(|| JxError::InvalidArgument("GGUF tensor start overflow".into()))?;
        let region = SharedByteRegion::new(Arc::clone(&self.backing), start, info.size_bytes)?;
        Ok((info, region))
    }

    /// Explicitly validates whether this GGUF model's architecture and hyperparameters are
    /// supported by JX-VGPU's transformer runtime. Supports real `llama.cpp` GGUFs where
    /// `{arch}.vocab_size` is omitted and inferred from `tokenizer.ggml.tokens` or `token_embd.weight`.
    pub fn validate_for_inference(&self) -> JxResult<ValidatedModelSpec> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufMetadataValue::as_str)
            .ok_or_else(|| {
                JxError::InvalidArgument("missing required GGUF key 'general.architecture'".into())
            })?;

        if arch != "llama" && arch != "jxvgpu_llama" && arch != "mistral" {
            return Err(JxError::Unsupported(format!(
                "GGUF architecture '{arch}' is not supported (supported: 'llama', 'mistral', 'jxvgpu_llama')"
            )));
        }

        let get_u32 = |suffix: &str| -> JxResult<usize> {
            let key = format!("{arch}.{suffix}");
            self.metadata
                .get(&key)
                .and_then(GgufMetadataValue::as_u32)
                .map(|v| v as usize)
                .ok_or_else(|| JxError::InvalidArgument(format!("missing GGUF key '{key}'")))
        };

        let hidden_dim = get_u32("embedding_length")?;
        let intermediate_dim = get_u32("feed_forward_length")?;
        let num_layers = get_u32("block_count")?;
        let num_q_heads = get_u32("attention.head_count")?;
        let num_kv_heads = self
            .metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(num_q_heads);
        let max_seq_len = self
            .metadata
            .get(&format!("{arch}.context_length"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(2048);
        let rms_norm_eps = self
            .metadata
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufMetadataValue::as_f32)
            .unwrap_or(1e-5);
        let rope_theta = self
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(GgufMetadataValue::as_f32)
            .unwrap_or(10_000.0);

        if num_q_heads == 0
            || num_kv_heads == 0
            || hidden_dim == 0
            || intermediate_dim == 0
            || num_layers == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || !hidden_dim.is_multiple_of(num_q_heads)
        {
            return Err(JxError::InvalidArgument(format!(
                "invalid transformer dimensions: hidden_dim={hidden_dim}, inter={intermediate_dim}, layers={num_layers}, q_heads={num_q_heads}, kv_heads={num_kv_heads}"
            )));
        }

        let head_dim = hidden_dim / num_q_heads;
        let rope_dim = self
            .metadata
            .get(&format!("{arch}.rope.dimension_count"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        if rope_dim == 0 || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(JxError::InvalidArgument(format!(
                "invalid rope_dim ({rope_dim}) for head_dim ({head_dim})"
            )));
        }

        // Real llama.cpp GGUF files often omit `{arch}.vocab_size`, deriving it from tokenizer or embeddings.
        let vocab_size = self
            .metadata
            .get(&format!("{arch}.vocab_size"))
            .and_then(GgufMetadataValue::as_u32)
            .map(|v| v as usize)
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufMetadataValue::as_array)
                    .map(|arr| arr.len())
            })
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dimensions.get(1).copied())
                    .map(|d| d as usize)
            })
            .ok_or_else(|| {
                JxError::InvalidArgument(
                    "unable to determine vocab_size from GGUF metadata, tokenizer, or token_embd.weight"
                        .into(),
                )
            })?;

        if vocab_size == 0 {
            return Err(JxError::InvalidArgument(
                "GGUF vocab_size must be > 0".into(),
            ));
        }

        let tied_embeddings = !self.tensors.contains_key("output.weight");

        Ok(ValidatedModelSpec {
            architecture: arch.to_string(),
            vocab_size,
            hidden_dim,
            intermediate_dim,
            num_layers,
            num_q_heads,
            num_kv_heads,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            rope_dim,
            tied_embeddings,
            tensor_count: self.tensors.len(),
            backing_mode: self.backing_mode().to_string(),
        })
    }

    /// Strictly validates that every required transformer weight tensor exists in the GGUF file
    /// with exact expected GGML `[ne0, ne1]` dimensions before constructing a `TransformerModel`.
    pub fn validate_transformer_tensors(&self, spec: &ValidatedModelSpec) -> JxResult<()> {
        let h = spec.hidden_dim as u64;
        let head_dim = (spec.hidden_dim / spec.num_q_heads) as u64;
        let kv = (spec.num_kv_heads as u64) * head_dim;
        let inter = spec.intermediate_dim as u64;
        let vocab = spec.vocab_size as u64;

        let check_tensor = |name: &str, expected_dims: &[u64]| -> JxResult<()> {
            let info = self.tensors.get(name).ok_or_else(|| {
                JxError::InvalidArgument(format!("missing required GGUF tensor '{name}'"))
            })?;
            if info.dimensions.as_slice() != expected_dims {
                return Err(JxError::InvalidArgument(format!(
                    "GGUF tensor '{name}' shape {:?} != expected {:?}",
                    info.dimensions, expected_dims
                )));
            }
            Ok(())
        };

        check_tensor("token_embd.weight", &[h, vocab])?;
        check_tensor("output_norm.weight", &[h])?;
        if !spec.tied_embeddings {
            check_tensor("output.weight", &[h, vocab])?;
        }

        for l in 0..spec.num_layers {
            check_tensor(&format!("blk.{l}.attn_norm.weight"), &[h])?;
            check_tensor(&format!("blk.{l}.attn_q.weight"), &[h, h])?;
            check_tensor(&format!("blk.{l}.attn_k.weight"), &[h, kv])?;
            check_tensor(&format!("blk.{l}.attn_v.weight"), &[h, kv])?;
            check_tensor(&format!("blk.{l}.attn_output.weight"), &[h, h])?;
            check_tensor(&format!("blk.{l}.ffn_norm.weight"), &[h])?;
            check_tensor(&format!("blk.{l}.ffn_gate.weight"), &[h, inter])?;
            check_tensor(&format!("blk.{l}.ffn_up.weight"), &[h, inter])?;
            check_tensor(&format!("blk.{l}.ffn_down.weight"), &[inter, h])?;
        }

        Ok(())
    }
}

fn align_up_checked(offset: usize, alignment: usize) -> JxResult<usize> {
    offset
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .ok_or_else(|| JxError::InvalidArgument("GGUF alignment offset overflow".into()))
}

fn min_bytes_for_gguf_type(vtype: u32) -> usize {
    match vtype {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        9 => 12,
        _ => 1,
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> JxResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| JxError::InvalidArgument("GGUF read cursor overflow".into()))?;
        if end > self.bytes.len() {
            return Err(JxError::InvalidArgument(
                "unexpected EOF while parsing GGUF".into(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> JxResult<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> JxResult<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> JxResult<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> JxResult<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> JxResult<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| JxError::InvalidArgument("GGUF string length overflow".into()))?;
        if len > MAX_STRING_BYTES {
            return Err(JxError::InvalidArgument("GGUF string exceeds 1 MiB".into()));
        }
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|e| JxError::InvalidArgument(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_metadata_value(&mut self, depth: usize) -> JxResult<GgufMetadataValue> {
        let vtype = self.read_u32()?;
        self.read_typed_value(vtype, depth)
    }

    fn read_typed_value(&mut self, vtype: u32, depth: usize) -> JxResult<GgufMetadataValue> {
        match vtype {
            0 => Ok(GgufMetadataValue::UInt8(self.read_u8()?)),
            1 => Ok(GgufMetadataValue::Int8(self.read_u8()? as i8)),
            2 => Ok(GgufMetadataValue::UInt16(self.read_u16()?)),
            3 => Ok(GgufMetadataValue::Int16(self.read_u16()? as i16)),
            4 => Ok(GgufMetadataValue::UInt32(self.read_u32()?)),
            5 => Ok(GgufMetadataValue::Int32(self.read_u32()? as i32)),
            6 => Ok(GgufMetadataValue::Float32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufMetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufMetadataValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(JxError::InvalidArgument(format!(
                        "GGUF metadata array nesting depth exceeds limit ({MAX_ARRAY_DEPTH})"
                    )));
                }
                let elem_type = self.read_u32()?;
                let len_u64 = self.read_u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| JxError::InvalidArgument("GGUF array length overflow".into()))?;
                if len > MAX_ARRAY_LEN {
                    return Err(JxError::InvalidArgument("GGUF array too large".into()));
                }
                // JXV-C04 DoS guard: never pre-allocate more elements than remaining file bytes can hold.
                let min_bytes = min_bytes_for_gguf_type(elem_type);
                let max_possible = self.remaining() / min_bytes;
                if len > max_possible {
                    return Err(JxError::InvalidArgument(format!(
                        "GGUF array length ({len}) exceeds remaining file bytes ({})",
                        self.remaining()
                    )));
                }
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_typed_value(elem_type, depth + 1)?);
                }
                Ok(GgufMetadataValue::Array(items))
            }
            10 => Ok(GgufMetadataValue::UInt64(self.read_u64()?)),
            11 => Ok(GgufMetadataValue::Int64(self.read_u64()? as i64)),
            12 => Ok(GgufMetadataValue::Float64(f64::from_bits(self.read_u64()?))),
            other => Err(JxError::InvalidArgument(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(buf: &mut Vec<u8>, v: &GgufMetadataValue, include_type_tag: bool) {
    let type_tag: u32 = match v {
        GgufMetadataValue::UInt8(_) => 0,
        GgufMetadataValue::Int8(_) => 1,
        GgufMetadataValue::UInt16(_) => 2,
        GgufMetadataValue::Int16(_) => 3,
        GgufMetadataValue::UInt32(_) => 4,
        GgufMetadataValue::Int32(_) => 5,
        GgufMetadataValue::Float32(_) => 6,
        GgufMetadataValue::Bool(_) => 7,
        GgufMetadataValue::String(_) => 8,
        GgufMetadataValue::Array(_) => 9,
        GgufMetadataValue::UInt64(_) => 10,
        GgufMetadataValue::Int64(_) => 11,
        GgufMetadataValue::Float64(_) => 12,
    };
    if include_type_tag {
        buf.extend_from_slice(&type_tag.to_le_bytes());
    }
    match v {
        GgufMetadataValue::UInt8(n) => buf.push(*n),
        GgufMetadataValue::Int8(n) => buf.push(*n as u8),
        GgufMetadataValue::UInt16(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::Int16(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::UInt32(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::Int32(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::Float32(f) => buf.extend_from_slice(&f.to_bits().to_le_bytes()),
        GgufMetadataValue::Bool(b) => buf.push(u8::from(*b)),
        GgufMetadataValue::String(s) => write_gguf_string(buf, s),
        GgufMetadataValue::UInt64(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::Int64(n) => buf.extend_from_slice(&n.to_le_bytes()),
        GgufMetadataValue::Float64(f) => buf.extend_from_slice(&f.to_bits().to_le_bytes()),
        GgufMetadataValue::Array(items) => {
            let elem_tag: u32 = items
                .first()
                .map(|first| match first {
                    GgufMetadataValue::UInt8(_) => 0,
                    GgufMetadataValue::Int8(_) => 1,
                    GgufMetadataValue::UInt16(_) => 2,
                    GgufMetadataValue::Int16(_) => 3,
                    GgufMetadataValue::UInt32(_) => 4,
                    GgufMetadataValue::Int32(_) => 5,
                    GgufMetadataValue::Float32(_) => 6,
                    GgufMetadataValue::Bool(_) => 7,
                    GgufMetadataValue::String(_) => 8,
                    GgufMetadataValue::Array(_) => 9,
                    GgufMetadataValue::UInt64(_) => 10,
                    GgufMetadataValue::Int64(_) => 11,
                    GgufMetadataValue::Float64(_) => 12,
                })
                .unwrap_or(8);
            buf.extend_from_slice(&elem_tag.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_gguf_value(buf, item, false);
            }
        }
    }
}

/// Builds a valid, spec-compliant GGUF v3 binary image in memory for unit tests and controlled benchmarks.
pub fn build_synthetic_gguf_v3(
    metadata: &[(&str, GgufMetadataValue)],
    tensors: &[(&str, Vec<u64>, GgmlType, Vec<u8>)],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, v) in metadata {
        write_gguf_string(&mut out, k);
        write_gguf_value(&mut out, v, true);
    }

    let mut running_offset = 0usize;
    for (name, dims, gtype, payload) in tensors {
        write_gguf_string(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&(*gtype as u32).to_le_bytes());
        running_offset =
            (running_offset + GGUF_DEFAULT_ALIGNMENT - 1) & !(GGUF_DEFAULT_ALIGNMENT - 1);
        out.extend_from_slice(&(running_offset as u64).to_le_bytes());
        running_offset += payload.len();
    }

    while !out.len().is_multiple_of(GGUF_DEFAULT_ALIGNMENT) {
        out.push(0);
    }

    let data_base = out.len();
    for (_name, _dims, _gtype, payload) in tensors {
        while !(out.len() - data_base).is_multiple_of(GGUF_DEFAULT_ALIGNMENT) {
            out.push(0);
        }
        out.extend_from_slice(payload);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_gguf_inputs_without_panic_or_oom() {
        // 1. Bad magic
        assert!(GgufFile::from_bytes(b"NOPE\x03\x00\x00\x00".to_vec()).is_err());

        // 2. Unsupported version 99
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        assert!(GgufFile::from_bytes(bad_ver).is_err());

        // 3. Malicious huge array length in tiny buffer (JXV-C04 DoS test: must reject immediately without OOM)
        let mut dos_arr = Vec::new();
        dos_arr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        dos_arr.extend_from_slice(&3u32.to_le_bytes());
        dos_arr.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        dos_arr.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        write_gguf_string(&mut dos_arr, "evil");
        dos_arr.extend_from_slice(&9u32.to_le_bytes()); // Array
        dos_arr.extend_from_slice(&4u32.to_le_bytes()); // UInt32
        dos_arr.extend_from_slice(&999_999u64.to_le_bytes()); // claims ~4MB in <64B buffer
        assert!(GgufFile::from_bytes(dos_arr).is_err());

        // 4. Deeply nested array (> MAX_ARRAY_DEPTH = 4)
        let mut nested = Vec::new();
        nested.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        nested.extend_from_slice(&3u32.to_le_bytes());
        nested.extend_from_slice(&0u64.to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        write_gguf_string(&mut nested, "deep");
        for _ in 0..6 {
            nested.extend_from_slice(&9u32.to_le_bytes()); // Array
            nested.extend_from_slice(&9u32.to_le_bytes()); // elem_type = Array
            nested.extend_from_slice(&1u64.to_le_bytes()); // len = 1
        }
        assert!(GgufFile::from_bytes(nested).is_err());

        // 5. Huge general.alignment (1 << 30) rejected
        let huge_align = build_synthetic_gguf_v3(
            &[("general.alignment", GgufMetadataValue::UInt32(1 << 30))],
            &[],
        );
        assert!(GgufFile::from_bytes(huge_align).is_err());
    }

    #[test]
    fn opens_gguf_via_os_mmap_and_infers_vocab_from_tokenizer() {
        let tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("<s>".into()),
            GgufMetadataValue::String("</s>".into()),
            GgufMetadataValue::String("hello".into()),
        ];
        let meta = [
            (
                "general.architecture",
                GgufMetadataValue::String("llama".into()),
            ),
            ("llama.embedding_length", GgufMetadataValue::UInt32(32)),
            ("llama.feed_forward_length", GgufMetadataValue::UInt32(64)),
            ("llama.block_count", GgufMetadataValue::UInt32(1)),
            ("llama.attention.head_count", GgufMetadataValue::UInt32(4)),
            ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
        ];
        let emb_bytes = vec![0u8; 32 * 4 * 4];
        let raw = build_synthetic_gguf_v3(
            &meta,
            &[("token_embd.weight", vec![32, 4], GgmlType::F32, emb_bytes)],
        );

        let tmp =
            std::env::temp_dir().join(format!("jxvgpu_test_mmap_{}.gguf", std::process::id()));
        std::fs::write(&tmp, &raw).expect("write temp gguf");
        let parsed = GgufFile::open(&tmp).expect("mmap open");
        assert_eq!(parsed.backing_mode(), "mmap");
        let spec = parsed.validate_for_inference().expect("validate");
        assert_eq!(spec.vocab_size, 4);
        assert!(spec.tied_embeddings);
        drop(parsed);
        let _ = std::fs::remove_file(&tmp);
    }
}
