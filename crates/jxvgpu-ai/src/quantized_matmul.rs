use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;
use jxvgpu_tensor::{bf16_to_f32, f16_to_f32, f32_to_f16};

use crate::gguf::{GgmlType, SharedByteRegion};
use crate::model_memory::WeightMemoryGuard;
use crate::send_ptr::{SendConstPtr, SendMutPtr};

pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;
pub const QK_K: usize = 256;

/// Minimum multiply-add work a parallel chunk should carry before it is worth a scheduler task.
///
/// The executor costs several microseconds per task (submit, wakeup, receipt), so chunks much
/// smaller than this make extra worker threads slower than fewer: with `workers * 2` chunks a
/// 6-layer model spent more time in the scheduler than in the kernels. Callers still scale chunk
/// count with the worker count, but never below this work floor.
const MIN_MACS_PER_CHUNK: usize = 65_536;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q6K,
}

impl WeightFormat {
    pub fn from_ggml_type(t: GgmlType) -> Self {
        match t {
            GgmlType::F32 => WeightFormat::F32,
            GgmlType::F16 => WeightFormat::F16,
            GgmlType::BF16 => WeightFormat::BF16,
            GgmlType::Q8_0 => WeightFormat::Q8_0,
            GgmlType::Q4_0 => WeightFormat::Q4_0,
            GgmlType::Q4_1 => WeightFormat::Q4_1,
            GgmlType::Q6K => WeightFormat::Q6K,
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            WeightFormat::F32 | WeightFormat::F16 | WeightFormat::BF16 => 1,
            WeightFormat::Q8_0 | WeightFormat::Q4_0 | WeightFormat::Q4_1 => 32,
            WeightFormat::Q6K => QK_K,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            WeightFormat::F32 => 4,
            WeightFormat::F16 | WeightFormat::BF16 => 2,
            WeightFormat::Q8_0 => 34,
            WeightFormat::Q4_0 => 18,
            WeightFormat::Q4_1 => 20,
            WeightFormat::Q6K => 210,
        }
    }
}

impl std::fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightFormat::F32 => f.write_str("FP32"),
            WeightFormat::F16 => f.write_str("FP16"),
            WeightFormat::BF16 => f.write_str("BF16"),
            WeightFormat::Q8_0 => f.write_str("Q8_0"),
            WeightFormat::Q4_0 => f.write_str("Q4_0"),
            WeightFormat::Q4_1 => f.write_str("Q4_1"),
            WeightFormat::Q6K => f.write_str("Q6_K"),
        }
    }
}

/// GGML-compatible `Q8_0` block: 32 weights quantized to `i8` with an IEEE-754 `f16` scale delta (34 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d_f16: u16,
    pub qs: [i8; QK8_0],
}

const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

impl BlockQ8_0 {
    pub fn quantize_block(src: &[f32; QK8_0]) -> Self {
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let mut qs = [0i8; QK8_0];
        for i in 0..QK8_0 {
            qs[i] = (src[i] * id).round().clamp(-127.0, 127.0) as i8;
        }
        Self { d_f16, qs }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK8_0]) -> f32 {
        let d = f16_to_f32(self.d_f16);
        let mut sum = 0.0f32;
        for i in 0..QK8_0 {
            sum += (self.qs[i] as f32) * x[i];
        }
        sum * d
    }
}

/// GGML-compatible `Q4_0` block: 32 weights packed 2 per byte (`0..15` shifted by `-8`) + `f16` scale (18 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4_0 {
    pub d_f16: u16,
    pub qs: [u8; QK4_0 / 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

/// GGML-compatible `Q4_1` block: 32 weights packed 2 per byte (`0..15`, unsigned) with an
/// `f16` scale and an `f16` minimum offset: `w = d * q + m` (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockQ4_1 {
    pub d_f16: u16,
    pub m_f16: u16,
    pub qs: [u8; QK4_0 / 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ4_1>() == 20);

impl BlockQ4_1 {
    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK4_0]) -> f32 {
        let d = f16_to_f32(self.d_f16);
        let m = f16_to_f32(self.m_f16);
        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for i in 0..(QK4_0 / 2) {
            let byte = self.qs[i];
            let q0 = (byte & 0x0f) as f32;
            let q1 = (byte >> 4) as f32;
            sum_qx += q0 * x[i] + q1 * x[i + QK4_0 / 2];
            sum_x += x[i] + x[i + QK4_0 / 2];
        }
        d * sum_qx + m * sum_x
    }
}

impl BlockQ4_0 {
    pub fn quantize_block(src: &[f32; QK4_0]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in src {
            max_abs = max_abs.max(v.abs());
        }
        let d = max_abs / 7.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let mut qs = [0u8; QK4_0 / 2];

        for i in 0..(QK4_0 / 2) {
            let v0 = (src[i] * id).round().clamp(-8.0, 7.0) as i8 + 8;
            let v1 = (src[i + QK4_0 / 2] * id).round().clamp(-8.0, 7.0) as i8 + 8;
            qs[i] = ((v0 as u8) & 0x0f) | (((v1 as u8) & 0x0f) << 4);
        }
        Self { d_f16, qs }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; QK4_0]) -> f32 {
        let d = f16_to_f32(self.d_f16);
        let mut sum = 0.0f32;
        for i in 0..(QK4_0 / 2) {
            let byte = self.qs[i];
            let q0 = ((byte & 0x0f) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            sum += (q0 as f32) * x[i] + (q1 as f32) * x[i + QK4_0 / 2];
        }
        sum * d
    }
}

/// Raw byte backing for a weight matrix: either zero-copy mmap `SharedByteRegion` from a GGUF file
/// or an owned aligned `Vec<u8>` (for unit tests / programmatic construction).
#[derive(Debug, Clone)]
enum WeightBytes {
    Mapped(SharedByteRegion),
    Owned(Arc<Vec<u8>>),
    OwnedF32(Arc<Vec<f32>>),
}

impl WeightBytes {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            WeightBytes::Mapped(r) => r.as_bytes(),
            WeightBytes::Owned(v) => v.as_slice(),
            WeightBytes::OwnedF32(v) => {
                // SAFETY: `f32` has no uninitialized padding bytes.
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
            }
        }
    }
}

/// Linear layer weight matrix `[out_features, in_features]` supporting `F32`, `F16`, `BF16`,
/// `Q8_0`, `Q4_0`, and `Q6_K`, backed either zero-copy via `mmap` GGUF or owned memory,
/// with RAII `ModelMemoryManager` tracking (JXV-C03, JXV-C06).
#[derive(Debug, Clone)]
pub struct QuantizedWeightMatrix {
    out_features: usize,
    in_features: usize,
    format: WeightFormat,
    row_bytes: usize,
    bytes: WeightBytes,
    _mem_guard: Option<Arc<WeightMemoryGuard>>,
}

impl QuantizedWeightMatrix {
    /// Creates a zero-copy weight matrix directly over a `SharedByteRegion` inside an `mmap` GGUF file.
    pub fn from_gguf_region(
        out_features: usize,
        in_features: usize,
        format: WeightFormat,
        region: SharedByteRegion,
        mem_guard: Option<WeightMemoryGuard>,
    ) -> JxResult<Self> {
        let blk_elems = format.block_elements();
        if !in_features.is_multiple_of(blk_elems) {
            return Err(JxError::InvalidArgument(format!(
                "{format} weight matrix requires in_features ({in_features}) to be a multiple of {blk_elems}"
            )));
        }
        let row_bytes = (in_features / blk_elems) * format.block_bytes();
        let expected_bytes = out_features
            .checked_mul(row_bytes)
            .ok_or_else(|| JxError::InvalidArgument("weight byte size overflow".into()))?;
        if region.len() != expected_bytes {
            return Err(JxError::InvalidArgument(format!(
                "GGUF {format} tensor byte size ({}) != expected ({expected_bytes}) for [{out_features}, {in_features}]",
                region.len()
            )));
        }

        Ok(Self {
            out_features,
            in_features,
            format,
            row_bytes,
            bytes: WeightBytes::Mapped(region),
            _mem_guard: mem_guard.map(Arc::new),
        })
    }

    /// Attaches an RAII `WeightMemoryGuard` to track this weight matrix's footprint until drop.
    pub fn with_memory_guard(mut self, guard: WeightMemoryGuard) -> Self {
        self._mem_guard = Some(Arc::new(guard));
        self
    }

    /// Quantizes or copies host FP32 weights `[out_features, in_features]` into the requested `WeightFormat`.
    pub fn from_f32(
        out_features: usize,
        in_features: usize,
        weights: &[f32],
        format: WeightFormat,
    ) -> JxResult<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| JxError::InvalidArgument("weight matrix size overflow".into()))?;
        if weights.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "weight length ({}) != out_features*in_features ({expected})",
                weights.len()
            )));
        }

        match format {
            WeightFormat::F32 => Ok(Self {
                out_features,
                in_features,
                format,
                row_bytes: in_features * 4,
                bytes: WeightBytes::OwnedF32(Arc::new(weights.to_vec())),
                _mem_guard: None,
            }),
            WeightFormat::F16 => {
                let mut raw = Vec::with_capacity(expected * 2);
                for &v in weights {
                    raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: in_features * 2,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    _mem_guard: None,
                })
            }
            WeightFormat::BF16 => {
                let mut raw = Vec::with_capacity(expected * 2);
                for &v in weights {
                    raw.extend_from_slice(&jxvgpu_tensor::f32_to_bf16(v).to_le_bytes());
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: in_features * 2,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    _mem_guard: None,
                })
            }
            WeightFormat::Q8_0 => {
                if !in_features.is_multiple_of(QK8_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q8_0 requires in_features ({in_features}) to be a multiple of {QK8_0}"
                    )));
                }
                let num_blocks = expected / QK8_0;
                let mut raw = Vec::with_capacity(num_blocks * 34);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK8_0..(b + 1) * QK8_0];
                    let arr: &[f32; QK8_0] = slice.try_into().expect("exact block slice");
                    let blk = BlockQ8_0::quantize_block(arr);
                    raw.extend_from_slice(&blk.d_f16.to_le_bytes());
                    for &q in &blk.qs {
                        raw.push(q as u8);
                    }
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: (in_features / QK8_0) * 34,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    _mem_guard: None,
                })
            }
            WeightFormat::Q4_0 => {
                if !in_features.is_multiple_of(QK4_0) {
                    return Err(JxError::InvalidArgument(format!(
                        "Q4_0 requires in_features ({in_features}) to be a multiple of {QK4_0}"
                    )));
                }
                let num_blocks = expected / QK4_0;
                let mut raw = Vec::with_capacity(num_blocks * 18);
                for b in 0..num_blocks {
                    let slice = &weights[b * QK4_0..(b + 1) * QK4_0];
                    let arr: &[f32; QK4_0] = slice.try_into().expect("exact block slice");
                    let blk = BlockQ4_0::quantize_block(arr);
                    raw.extend_from_slice(&blk.d_f16.to_le_bytes());
                    raw.extend_from_slice(&blk.qs);
                }
                Ok(Self {
                    out_features,
                    in_features,
                    format,
                    row_bytes: (in_features / QK4_0) * 18,
                    bytes: WeightBytes::Owned(Arc::new(raw)),
                    _mem_guard: None,
                })
            }
            WeightFormat::Q4_1 => Err(JxError::Unsupported(
                "programmatic Q4_1 quantization is not supported; load Q4_1 tensors directly from GGUF"
                    .into(),
            )),
            WeightFormat::Q6K => Err(JxError::Unsupported(
                "programmatic Q6_K quantization is not supported; load Q6_K tensors directly from GGUF"
                    .into(),
            )),
        }
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn format(&self) -> WeightFormat {
        self.format
    }

    pub fn storage_bytes(&self) -> usize {
        self.bytes.as_bytes().len()
    }

    pub fn fp32_equivalent_bytes(&self) -> usize {
        self.out_features * self.in_features * 4
    }

    /// Dequantizes a single row `row_idx` (`0..out_features`) into `dst` (`len == in_features`).
    /// Used for zero-copy embedding lookups directly from quantized/F16/mmap `token_embd.weight`.
    pub fn dequantize_row_to_f32(&self, row_idx: usize, dst: &mut [f32]) -> JxResult<()> {
        if row_idx >= self.out_features {
            return Err(JxError::InvalidArgument(format!(
                "row index {row_idx} out of bounds ({})",
                self.out_features
            )));
        }
        if dst.len() != self.in_features {
            return Err(JxError::InvalidArgument(
                "dequantize_row_to_f32 dst length mismatch".into(),
            ));
        }

        let raw = self.bytes.as_bytes();
        let row = &raw[row_idx * self.row_bytes..(row_idx + 1) * self.row_bytes];
        dequantize_row_bytes(self.format, row, dst);
        Ok(())
    }

    /// Computes `out[seq_len, out_features] = input[seq_len, in_features] * W^T[in_features, out_features]`.
    /// Uses intra-host tensor-parallel partitioning across `executor` workers when beneficial.
    pub fn linear_forward(
        &self,
        input: &[f32],
        seq_len: usize,
        out: &mut [f32],
        dispatcher: &SimdDispatcher,
        executor: Option<&ParallelExecutor>,
    ) -> JxResult<()> {
        if input.len() != seq_len * self.in_features || out.len() != seq_len * self.out_features {
            return Err(JxError::InvalidArgument(
                "linear_forward input/output dimension mismatch".into(),
            ));
        }

        let in_f = self.in_features;
        let out_f = self.out_features;
        let row_bytes = self.row_bytes;
        let fmt = self.format;
        let all_bytes = self.bytes.as_bytes();

        let use_parallel =
            executor.is_some_and(|e| e.num_workers() > 1) && seq_len * out_f * in_f >= 16_384;

        if let (true, Some(exec)) = (use_parallel, executor) {
            let per_row_macs = in_f.saturating_mul(seq_len).max(1);
            let min_rows = MIN_MACS_PER_CHUNK.div_ceil(per_row_macs);
            let chunk = out_f.div_ceil(exec.num_workers() * 2).max(16).max(min_rows);
            let pin = SendConstPtr::new(input.as_ptr());
            let pb = SendConstPtr::new(all_bytes.as_ptr());
            let pout = SendMutPtr::new(out.as_mut_ptr());
            let disp = dispatcher.clone();

            exec.parallel_for(out_f, chunk, move |o_start, o_end| {
                let rows = o_end - o_start;
                // SAFETY: `all_bytes` is read-only; chunk `[o_start..o_end)` spans `rows * row_bytes`.
                let w_chunk = unsafe {
                    std::slice::from_raw_parts(pb.get().add(o_start * row_bytes), rows * row_bytes)
                };
                if seq_len > 1 && matches!(fmt, WeightFormat::Q4_0 | WeightFormat::Q8_0) {
                    // Multi-token path: one kernel call for the whole chunk, so each weight block
                    // is loaded once per four tokens instead of once per token.
                    // SAFETY: `input` is read-only; the strided output view starts at `o_start`
                    // and touches only `out[s * out_f + o_start .. o_start + rows]`, which is
                    // disjoint across workers; `parallel_for` joins all chunks before returning.
                    let x_all = unsafe { std::slice::from_raw_parts(pin.get(), seq_len * in_f) };
                    let out_view = unsafe {
                        std::slice::from_raw_parts_mut(
                            pout.get().add(o_start),
                            (seq_len - 1) * out_f + rows,
                        )
                    };
                    return match fmt {
                        WeightFormat::Q4_0 => disp.dispatch_matmul_q4_0_f32_multi(
                            w_chunk, x_all, out_view, rows, out_f, seq_len,
                        ),
                        _ => disp.dispatch_matmul_q8_0_f32_multi(
                            w_chunk, x_all, out_view, rows, out_f, seq_len,
                        ),
                    };
                }
                for s in 0..seq_len {
                    // SAFETY: `input` is read-only; output slice `out[s * out_f + o_start .. o_end]` is disjoint across workers;
                    // `parallel_for` unconditionally joins all chunks before returning.
                    let x_row =
                        unsafe { std::slice::from_raw_parts(pin.get().add(s * in_f), in_f) };
                    let out_chunk = unsafe {
                        std::slice::from_raw_parts_mut(pout.get().add(s * out_f + o_start), rows)
                    };
                    matvec_weight_chunk(fmt, w_chunk, x_row, out_chunk, row_bytes, &disp)?;
                }
                Ok(())
            })
        } else {
            for s in 0..seq_len {
                let x_row = &input[s * in_f..(s + 1) * in_f];
                let out_row = &mut out[s * out_f..(s + 1) * out_f];
                matvec_weight_chunk(fmt, all_bytes, x_row, out_row, row_bytes, dispatcher)?;
            }
            Ok(())
        }
    }
}

#[inline]
fn matvec_weight_chunk(
    fmt: WeightFormat,
    w_chunk: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    dispatcher: &SimdDispatcher,
) -> JxResult<()> {
    match fmt {
        WeightFormat::F32 => {
            if (w_chunk.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                // SAFETY: 4-byte aligned and `w_chunk.len() == out.len() * x.len() * 4`.
                let wf = unsafe {
                    std::slice::from_raw_parts(w_chunk.as_ptr() as *const f32, out.len() * x.len())
                };
                dispatcher.dispatch_matvec_f32(wf, x, out)
            } else {
                for (o, dst) in out.iter_mut().enumerate() {
                    let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                    *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
                }
                Ok(())
            }
        }
        WeightFormat::F16 => {
            if (w_chunk.as_ptr() as usize).is_multiple_of(2) {
                dispatcher.dispatch_matvec_f16_f32(w_chunk, x, out)
            } else {
                for (o, dst) in out.iter_mut().enumerate() {
                    let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                    *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
                }
                Ok(())
            }
        }
        WeightFormat::Q8_0 => dispatcher.dispatch_matvec_q8_0_f32(w_chunk, x, out),
        WeightFormat::Q4_0 => dispatcher.dispatch_matvec_q4_0_f32(w_chunk, x, out),
        WeightFormat::Q4_1 => dispatcher.dispatch_matvec_q4_1_f32(w_chunk, x, out),
        WeightFormat::Q6K => match dispatcher.dispatch_matvec_q6_k_f32(w_chunk, x, out) {
            Ok(()) => Ok(()),
            // No NEON Q6_K kernel on this host: fall back to the scalar per-row dot.
            Err(JxError::Unsupported(_)) => {
                for (o, dst) in out.iter_mut().enumerate() {
                    let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                    *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
                }
                Ok(())
            }
            Err(e) => Err(e),
        },
        WeightFormat::BF16 => {
            for (o, dst) in out.iter_mut().enumerate() {
                let w_row = &w_chunk[o * row_bytes..(o + 1) * row_bytes];
                *dst = dot_weight_row(fmt, w_row, x, dispatcher)?;
            }
            Ok(())
        }
    }
}

#[inline]
fn dot_weight_row(
    fmt: WeightFormat,
    w_row: &[u8],
    x: &[f32],
    dispatcher: &SimdDispatcher,
) -> JxResult<f32> {
    match fmt {
        WeightFormat::F32 => {
            if (w_row.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                // SAFETY: 4-byte aligned and `w_row.len() == x.len() * 4`.
                let wf =
                    unsafe { std::slice::from_raw_parts(w_row.as_ptr() as *const f32, x.len()) };
                dispatcher.dispatch_dot(x, wf)
            } else {
                let mut acc = 0.0f64;
                for (i, chunk) in w_row.chunks_exact(4).enumerate() {
                    let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    acc += (w as f64) * (x[i] as f64);
                }
                Ok(acc as f32)
            }
        }
        WeightFormat::F16 => {
            let mut acc = 0.0f64;
            for (i, chunk) in w_row.chunks_exact(2).enumerate() {
                let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                acc += (w as f64) * (x[i] as f64);
            }
            Ok(acc as f32)
        }
        WeightFormat::BF16 => {
            let mut acc = 0.0f64;
            for (i, chunk) in w_row.chunks_exact(2).enumerate() {
                let w = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                acc += (w as f64) * (x[i] as f64);
            }
            Ok(acc as f32)
        }
        WeightFormat::Q8_0 => dispatcher.dispatch_dot_q8_0_f32(w_row, x),
        WeightFormat::Q4_0 => dispatcher.dispatch_dot_q4_0_f32(w_row, x),
        WeightFormat::Q4_1 => {
            let mut acc = 0.0f64;
            for (b, blk) in w_row.chunks_exact(20).enumerate() {
                let xb: &[f32; QK4_0] = x[b * QK4_0..(b + 1) * QK4_0]
                    .try_into()
                    .map_err(|_| JxError::InvalidArgument("Q4_1: bad x length".into()))?;
                let blk = BlockQ4_1 {
                    d_f16: u16::from_le_bytes([blk[0], blk[1]]),
                    m_f16: u16::from_le_bytes([blk[2], blk[3]]),
                    qs: blk[4..20].try_into().expect("16 nibble bytes"),
                };
                acc += blk.dot_f32(xb) as f64;
            }
            Ok(acc as f32)
        }
        WeightFormat::Q6K => Ok(dot_q6_k_f32(w_row, x, dispatcher)),
    }
}

/// Dequantizes a single row of raw GGML tensor bytes into `dst`.
pub(crate) fn dequantize_row_bytes(fmt: WeightFormat, row: &[u8], dst: &mut [f32]) {
    match fmt {
        WeightFormat::F32 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        WeightFormat::F16 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                *d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        WeightFormat::BF16 => {
            for (d, c) in dst.iter_mut().zip(row.chunks_exact(2)) {
                *d = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        WeightFormat::Q8_0 => {
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    out[i] = (blk[2 + i] as i8 as f32) * d;
                }
            }
        }
        WeightFormat::Q4_0 => {
            for (b, blk) in row.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[2 + i];
                    let q0 = ((byte & 0x0f) as i32) - 8;
                    let q1 = ((byte >> 4) as i32) - 8;
                    out[i] = (q0 as f32) * d;
                    out[i + 16] = (q1 as f32) * d;
                }
            }
        }
        WeightFormat::Q4_1 => {
            for (b, blk) in row.chunks_exact(20).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..16 {
                    let byte = blk[4 + i];
                    out[i] = ((byte & 0x0f) as f32) * d + m;
                    out[i + 16] = ((byte >> 4) as f32) * d + m;
                }
            }
        }
        WeightFormat::Q6K => {
            for (b, blk) in row.chunks_exact(210).enumerate() {
                dequantize_block_q6_k(blk, &mut dst[b * QK_K..(b + 1) * QK_K]);
            }
        }
    }
}

/// Standard GGML `block_q6_K` (210 bytes -> 256 weights) dequantization matching `llama.cpp`.
fn dequantize_block_q6_k(blk: &[u8], dst: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let scales = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

    for n_half in 0..2 {
        let y_off = n_half * 128;
        let ql_off = n_half * 64;
        let qh_off = n_half * 32;
        let sc_off = n_half * 8;

        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l]) & 3) << 4)) as i32) - 32;
            let q2 =
                (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32) - 32;
            let q4 =
                (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32) - 32;

            dst[y_off + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
            dst[y_off + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
            dst[y_off + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
            dst[y_off + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

fn dot_q6_k_f32(row: &[u8], x: &[f32], dispatcher: &SimdDispatcher) -> f32 {
    let mut tmp = [0.0f32; QK_K];
    let mut total = 0.0f64;
    for (b, blk) in row.chunks_exact(210).enumerate() {
        dequantize_block_q6_k(blk, &mut tmp);
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        // The dequantized block is a plain f32 vector, so reuse the SIMD dot instead of a
        // scalar loop (Q6_K is often the output/LM-head tensor, where this dominates).
        match dispatcher.dispatch_dot(xb, &tmp) {
            Ok(v) => total += v as f64,
            Err(_) => {
                let mut part = 0.0f32;
                for i in 0..QK_K {
                    part += tmp[i] * xb[i];
                }
                total += part as f64;
            }
        }
    }
    total as f32
}
