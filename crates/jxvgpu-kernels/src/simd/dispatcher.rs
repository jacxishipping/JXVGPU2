use serde::{Deserialize, Serialize};

use jxvgpu_core::{CppKernelBridge, CpuCapabilities, JxResult, SimdTier};

use crate::simd::{avx2, avx512, neon, scalar, x86};

/// Minimum vector length (in elements) before engaging multithreaded work partitioning.
/// Below this threshold, single-threaded SIMD avoids thread-pool wakeup overhead.
pub const VECTOR_MT_THRESHOLD_ELEMENTS: usize = 65_536;

/// Minimum length for row-batched normalization/activation kernels before engaging
/// multithreading. These kernels are memory-bandwidth bound and the 8-thread host
/// measured a crossover near 1M elements; below it, thread wakeup dominates.
pub const ROW_MT_THRESHOLD_ELEMENTS: usize = 1_048_576;

/// Minimum matrix multiplication FLOP count (`2 * M * K * N`) before engaging multithreading.
pub const MATMUL_MT_THRESHOLD_FLOPS: u64 = 2 * 64 * 64 * 64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DispatchMode {
    SingleThreadedScalar,
    SingleThreadedSimd,
    ParallelSimd,
    ParallelScalar,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DispatchReceipt {
    pub kernel_name: String,
    pub selected_isa: SimdTier,
    pub mode: DispatchMode,
    pub worker_threads_used: usize,
    pub workload_elements: usize,
}

#[derive(Debug, Clone)]
pub struct SimdDispatcher {
    selected_isa: SimdTier,
    has_f16c: bool,
    max_threads: usize,
}

impl SimdDispatcher {
    pub fn new(host: &CpuCapabilities, ceiling: Option<SimdTier>, max_threads: usize) -> Self {
        let selected_isa = if host.architecture == "x86_64" || host.architecture == "x86" {
            x86::select_x86_tier(&host.simd, ceiling)
        } else if host.architecture == "aarch64" && host.simd.neon {
            match ceiling {
                Some(SimdTier::Scalar) => SimdTier::Scalar,
                _ => SimdTier::Neon,
            }
        } else {
            SimdTier::Scalar
        };

        Self {
            selected_isa,
            has_f16c: host.simd.f16c,
            max_threads: max_threads.max(1),
        }
    }

    pub fn with_isa_override(mut self, tier: SimdTier) -> Self {
        self.selected_isa = tier;
        self
    }

    pub fn selected_isa(&self) -> SimdTier {
        self.selected_isa
    }

    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn plan_with_threshold(
        &self,
        kernel_name: &str,
        elements: usize,
        mt_threshold: usize,
    ) -> DispatchReceipt {
        let use_mt = self.max_threads > 1 && elements >= mt_threshold;
        let threads = if use_mt { self.max_threads } else { 1 };
        let mode = match (self.selected_isa, use_mt) {
            (SimdTier::Scalar, false) => DispatchMode::SingleThreadedScalar,
            (SimdTier::Scalar, true) => DispatchMode::ParallelScalar,
            (_, false) => DispatchMode::SingleThreadedSimd,
            (_, true) => DispatchMode::ParallelSimd,
        };
        DispatchReceipt {
            kernel_name: kernel_name.to_string(),
            selected_isa: self.selected_isa,
            mode,
            worker_threads_used: threads,
            workload_elements: elements,
        }
    }

    pub fn plan_vector(&self, kernel_name: &str, elements: usize) -> DispatchReceipt {
        self.plan_with_threshold(kernel_name, elements, VECTOR_MT_THRESHOLD_ELEMENTS)
    }

    /// Plans row-batched normalization/activation work with the calibrated
    /// [`ROW_MT_THRESHOLD_ELEMENTS`] crossover.
    pub fn plan_rows(&self, kernel_name: &str, elements: usize) -> DispatchReceipt {
        self.plan_with_threshold(kernel_name, elements, ROW_MT_THRESHOLD_ELEMENTS)
    }

    pub fn plan_matmul(&self, m: usize, k: usize, n: usize) -> DispatchReceipt {
        let flops = 2u64
            .saturating_mul(m as u64)
            .saturating_mul(k as u64)
            .saturating_mul(n as u64);
        let use_mt = self.max_threads > 1 && m >= 4 && flops >= MATMUL_MT_THRESHOLD_FLOPS;
        let threads = if use_mt { self.max_threads.min(m) } else { 1 };
        let mode = match (self.selected_isa, use_mt) {
            (SimdTier::Scalar, false) => DispatchMode::SingleThreadedScalar,
            (SimdTier::Scalar, true) => DispatchMode::ParallelScalar,
            (_, false) => DispatchMode::SingleThreadedSimd,
            (_, true) => DispatchMode::ParallelSimd,
        };
        DispatchReceipt {
            kernel_name: "matmul_f32".to_string(),
            selected_isa: self.selected_isa,
            mode,
            worker_threads_used: threads,
            workload_elements: m.saturating_mul(n),
        }
    }

    pub fn dispatch_vec_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::vec_add_f32(a, b, out),
            SimdTier::Avx2Fma => avx2::vec_add_f32(a, b, out),
            SimdTier::Neon => neon::vec_add_f32(a, b, out),
            _ => scalar::vec_add_f32(a, b, out),
        }
    }

    pub fn dispatch_vec_mul(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::vec_mul_f32(a, b, out),
            SimdTier::Avx2Fma => avx2::vec_mul_f32(a, b, out),
            SimdTier::Neon => neon::vec_mul_f32(a, b, out),
            _ => scalar::vec_mul_f32(a, b, out),
        }
    }

    pub fn dispatch_dot(&self, a: &[f32], b: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::dot_f32(a, b),
            SimdTier::Avx2Fma => avx2::dot_f32(a, b),
            SimdTier::Neon => neon::dot_f32(a, b),
            _ => scalar::dot_f32(a, b),
        }
    }

    pub fn dispatch_relu(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::relu_f32(input, out),
            SimdTier::Avx2Fma => avx2::relu_f32(input, out),
            SimdTier::Neon => neon::relu_f32(input, out),
            _ => scalar::relu_f32(input, out),
        }
    }

    pub fn dispatch_reduce_sum(&self, input: &[f32]) -> JxResult<f32> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::reduce_sum_f32_avx512(input),
            SimdTier::Avx2Fma => CppKernelBridge::reduce_sum_f32_avx2(input),
            SimdTier::Neon => CppKernelBridge::reduce_sum_f32_neon(input),
            _ => CppKernelBridge::reduce_sum_f32_scalar(input),
        }
    }

    pub fn dispatch_rms_norm(
        &self,
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::rms_norm_f32_avx512(input, weight, out, eps),
            SimdTier::Avx2Fma => CppKernelBridge::rms_norm_f32_avx2(input, weight, out, eps),
            SimdTier::Neon => CppKernelBridge::rms_norm_f32_neon(input, weight, out, eps),
            _ => CppKernelBridge::rms_norm_f32_scalar(input, weight, out, eps),
        }
    }

    pub fn dispatch_layer_norm(
        &self,
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => {
                CppKernelBridge::layer_norm_f32_avx512(input, weight, bias, out, eps)
            }
            SimdTier::Avx2Fma => {
                CppKernelBridge::layer_norm_f32_avx2(input, weight, bias, out, eps)
            }
            SimdTier::Neon => CppKernelBridge::layer_norm_f32_neon(input, weight, bias, out, eps),
            _ => CppKernelBridge::layer_norm_f32_scalar(input, weight, bias, out, eps),
        }
    }

    pub fn dispatch_softmax(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::softmax_f32_avx512(input, out),
            SimdTier::Avx2Fma => CppKernelBridge::softmax_f32_avx2(input, out),
            SimdTier::Neon => CppKernelBridge::softmax_f32_neon(input, out),
            _ => CppKernelBridge::softmax_f32_scalar(input, out),
        }
    }

    /// SwiGLU activation: `out = silu(gate) * up`.
    pub fn dispatch_silu_mul(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Neon => CppKernelBridge::silu_mul_f32_neon(gate, up, out),
            _ => CppKernelBridge::silu_mul_f32_scalar(gate, up, out),
        }
    }

    pub fn dispatch_gelu(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::gelu_f32_avx512(input, out),
            SimdTier::Avx2Fma => CppKernelBridge::gelu_f32_avx2(input, out),
            SimdTier::Neon => CppKernelBridge::gelu_f32_neon(input, out),
            _ => CppKernelBridge::gelu_f32_scalar(input, out),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_matmul_rows(
        &self,
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => avx512::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            SimdTier::Avx2Fma => avx2::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            SimdTier::Neon => neon::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
            _ => scalar::matmul_rows_f32(a, b, c_rows, m, k, n, row_start, row_end),
        }
    }

    /// Dispatches GGML `Q8_0` single-row dot product.
    pub fn dispatch_dot_q8_0_f32(&self, q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::dot_q8_0_f32_avx512(q8_bytes, x),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::dot_q8_0_f32_avx2(q8_bytes, x),
            (SimdTier::Neon, _) => CppKernelBridge::dot_q8_0_f32_neon(q8_bytes, x),
            _ => CppKernelBridge::dot_q8_0_f32_scalar(q8_bytes, x),
        }
    }

    /// Dispatches GGML `Q4_0` single-row dot product.
    pub fn dispatch_dot_q4_0_f32(&self, q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::dot_q4_0_f32_avx512(q4_bytes, x),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::dot_q4_0_f32_avx2(q4_bytes, x),
            (SimdTier::Neon, _) => CppKernelBridge::dot_q4_0_f32_neon(q4_bytes, x),
            _ => CppKernelBridge::dot_q4_0_f32_scalar(q4_bytes, x),
        }
    }

    /// Dispatches multi-row FP32 matrix-vector multiply `out[rows] = W[rows, cols] * x[cols]`.
    pub fn dispatch_matvec_f32(&self, w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Avx512 => CppKernelBridge::matvec_f32_avx512(w, x, out),
            SimdTier::Avx2Fma => CppKernelBridge::matvec_f32_avx2(w, x, out),
            SimdTier::Neon => CppKernelBridge::matvec_f32_neon(w, x, out),
            _ => CppKernelBridge::matvec_f32_scalar(w, x, out),
        }
    }

    /// Dispatches multi-row FP16 matrix-vector multiply using hardware F16C on AVX2/AVX-512.
    pub fn dispatch_matvec_f16_f32(
        &self,
        w_f16_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_f16_f32_avx512(w_f16_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_f16_f32_avx2(w_f16_bytes, x, out),
            (SimdTier::Neon, _) => CppKernelBridge::matvec_f16_f32_neon(w_f16_bytes, x, out),
            _ => CppKernelBridge::matvec_f16_f32_scalar(w_f16_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q8_0` matrix-vector multiply.
    pub fn dispatch_matvec_q8_0_f32(
        &self,
        w_q8_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q8_0_f32_avx512(w_q8_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q8_0_f32_avx2(w_q8_bytes, x, out),
            (SimdTier::Neon, _) if dotprod_available() => {
                CppKernelBridge::matvec_q8_0_f32_dotprod(w_q8_bytes, x, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q8_0_f32_neon(w_q8_bytes, x, out),
            _ => CppKernelBridge::matvec_q8_0_f32_scalar(w_q8_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q4_0` matrix-vector multiply.
    pub fn dispatch_matvec_q4_0_f32(
        &self,
        w_q4_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match (self.selected_isa, self.has_f16c) {
            (SimdTier::Avx512, true) => CppKernelBridge::matvec_q4_0_f32_avx512(w_q4_bytes, x, out),
            (SimdTier::Avx2Fma, true) => CppKernelBridge::matvec_q4_0_f32_avx2(w_q4_bytes, x, out),
            (SimdTier::Neon, _) if dotprod_available() => {
                CppKernelBridge::matvec_q4_0_f32_dotprod(w_q4_bytes, x, out)
            }
            (SimdTier::Neon, _) => CppKernelBridge::matvec_q4_0_f32_neon(w_q4_bytes, x, out),
            _ => CppKernelBridge::matvec_q4_0_f32_scalar(w_q4_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q4_1` matrix-vector multiply (`w = d * q + m`).
    pub fn dispatch_matvec_q4_1_f32(
        &self,
        w_q4_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Neon if dotprod_available() => {
                CppKernelBridge::matvec_q4_1_f32_dotprod(w_q4_bytes, x, out)
            }
            SimdTier::Neon => CppKernelBridge::matvec_q4_1_f32_neon(w_q4_bytes, x, out),
            _ => CppKernelBridge::matvec_q4_1_f32_scalar(w_q4_bytes, x, out),
        }
    }

    /// Dispatches multi-row GGML `Q6_K` matrix-vector multiply.
    ///
    /// Returns `Unsupported` when the host has no NEON implementation, so callers can fall back
    /// to the scalar per-row dot.
    pub fn dispatch_matvec_q6_k_f32(
        &self,
        w_q6_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
    ) -> JxResult<()> {
        match self.selected_isa {
            SimdTier::Neon => CppKernelBridge::matvec_q6_k_f32_neon(w_q6_bytes, x, out),
            _ => Err(jxvgpu_core::JxError::Unsupported(
                "Q6_K matvec needs the ARM NEON kernel on this host".into(),
            )),
        }
    }

    /// Multi-token Q4_0 matmul with a strided output view (`out[s * out_stride + o]`).
    ///
    /// Uses the SDOT kernel, which loads each weight block once for four tokens, when the host
    /// supports dot products; otherwise falls back to one GEMV per token.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_matmul_q4_0_f32_multi(
        &self,
        w_q4_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        out_rows: usize,
        out_stride: usize,
        seq_len: usize,
    ) -> JxResult<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if dotprod_available() && matches!(self.selected_isa, SimdTier::Neon) {
            return CppKernelBridge::matmul_q4_0_f32_dotprod(
                w_q4_bytes, x, out, out_rows, out_stride, seq_len,
            );
        }
        let in_cols = x.len() / seq_len;
        for s in 0..seq_len {
            let x_row = &x[s * in_cols..(s + 1) * in_cols];
            let out_row = &mut out[s * out_stride..s * out_stride + out_rows];
            self.dispatch_matvec_q4_0_f32(w_q4_bytes, x_row, out_row)?;
        }
        Ok(())
    }

    /// Multi-token Q8_0 matmul with a strided output view (`out[s * out_stride + o]`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_matmul_q8_0_f32_multi(
        &self,
        w_q8_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        out_rows: usize,
        out_stride: usize,
        seq_len: usize,
    ) -> JxResult<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if dotprod_available() && matches!(self.selected_isa, SimdTier::Neon) {
            return CppKernelBridge::matmul_q8_0_f32_dotprod(
                w_q8_bytes, x, out, out_rows, out_stride, seq_len,
            );
        }
        let in_cols = x.len() / seq_len;
        for s in 0..seq_len {
            let x_row = &x[s * in_cols..(s + 1) * in_cols];
            let out_row = &mut out[s * out_stride..s * out_stride + out_rows];
            self.dispatch_matvec_q8_0_f32(w_q8_bytes, x_row, out_row)?;
        }
        Ok(())
    }
}

/// True when the host CPU implements ARMv8.2-A integer dot-product instructions.
///
/// The dot-product kernels live in a translation unit compiled with `+dotprod`, so they are only
/// safe to call after this runtime check.
fn dotprod_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // Debug/benchmark override so the NEON path can be compared against SDOT on real models.
        if std::env::var_os("JXVGPU_DISABLE_DOTPROD").is_some() {
            return false;
        }
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4_weights(rows: usize, blocks: usize) -> Vec<u8> {
        let mut w = Vec::new();
        for r in 0..rows {
            for b in 0..blocks {
                w.extend_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
                for i in 0..16usize {
                    w.push(((r * 7 + b * 3 + i) % 251) as u8);
                }
            }
        }
        w
    }

    #[test]
    fn dotprod_q4_0_matvec_matches_scalar_reference() {
        if !dotprod_available() {
            return;
        }
        let rows = 288;
        let blocks = 9;
        let w = q4_weights(rows, blocks);
        let x: Vec<f32> = (0..blocks * 32)
            .map(|i| ((i as f32) * 0.37).sin() * 2.0)
            .collect();

        let mut dotprod = vec![0.0f32; rows];
        CppKernelBridge::matvec_q4_0_f32_dotprod(&w, &x, &mut dotprod).expect("dotprod");

        // Independent reference: per-32 activation quantization (round half away from zero,
        // matching vcvta), signed 4-bit weights (nibble - 8), f64 accumulation. This checks the
        // SDOT arithmetic and block layout exactly, not the expected int8 quantization error.
        let mut qx = vec![0i8; blocks * 32];
        let mut dx = vec![0f64; blocks];
        for b in 0..blocks {
            let xb = &x[b * 32..b * 32 + 32];
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            dx[b] = d as f64;
            for (i, v) in xb.iter().enumerate() {
                qx[b * 32 + i] = if d == 0.0 {
                    0
                } else {
                    ((v / d).round() as i32).clamp(-128, 127) as i8
                };
            }
        }
        for (r, got) in dotprod.iter().enumerate() {
            let mut expect = 0f64;
            for b in 0..blocks {
                let base = (r * blocks + b) * 18;
                let mut s = 0f64;
                for i in 0..16 {
                    let byte = w[base + 2 + i];
                    s += ((byte & 0x0f) as i32 - 8) as f64 * qx[b * 32 + i] as f64;
                    s += ((byte >> 4) as i32 - 8) as f64 * qx[b * 32 + 16 + i] as f64;
                }
                expect += dx[b] * s;
            }
            let tol = 1e-4 * expect.abs().max(1.0);
            assert!(
                (*got as f64 - expect).abs() <= tol,
                "row {r}: expect={expect} got={got}"
            );
        }
    }

    fn q8_weights(rows: usize, blocks: usize) -> Vec<u8> {
        let mut w = Vec::new();
        for r in 0..rows {
            for b in 0..blocks {
                w.extend_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
                for i in 0..32usize {
                    w.push((((r * 5 + b * 11 + i) % 251) as i32 - 125) as u8);
                }
            }
        }
        w
    }

    #[test]
    fn dotprod_q8_0_matvec_matches_quantized_reference() {
        if !dotprod_available() {
            return;
        }
        let rows = 64;
        let blocks = 9;
        let w = q8_weights(rows, blocks);
        let x: Vec<f32> = (0..blocks * 32)
            .map(|i| ((i as f32) * 0.23).cos() * 1.5)
            .collect();
        let mut dotprod = vec![0.0f32; rows];
        CppKernelBridge::matvec_q8_0_f32_dotprod(&w, &x, &mut dotprod).expect("dotprod");

        // Independent reference: per-16 activation quantization (round half away from zero,
        // matching vcvta) with f64 accumulation. This checks the SDOT arithmetic and layout
        // exactly, not the (expected) int8 quantization error against an FP32 dot.
        let mut qx = vec![0i8; blocks * 32];
        let mut dx = vec![0f64; blocks];
        for b in 0..blocks {
            let xb = &x[b * 32..b * 32 + 32];
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            dx[b] = d as f64;
            for (i, v) in xb.iter().enumerate() {
                qx[b * 32 + i] = if d == 0.0 {
                    0
                } else {
                    ((v / d).round() as i32).clamp(-128, 127) as i8
                };
            }
        }
        for (r, got) in dotprod.iter().enumerate() {
            let mut expect = 0f64;
            for b in 0..blocks {
                let base = (r * blocks + b) * 34;
                let mut s = 0f64;
                for i in 0..32 {
                    s += (w[base + 2 + i] as i8) as f64 * qx[b * 32 + i] as f64;
                }
                // every weight scale in this fixture is f16 1.0
                expect += dx[b] * s;
            }
            let tol = 1e-4 * expect.abs().max(1.0);
            assert!(
                (*got as f64 - expect).abs() <= tol,
                "row {r}: expect={expect} got={got}"
            );
        }
    }

    #[test]
    fn multi_token_q4_0_matmul_matches_per_token_matvec() {
        let rows = 16;
        let blocks = 2;
        let seq = 5;
        let w = q4_weights(rows, blocks);
        let x: Vec<f32> = (0..seq * blocks * 32)
            .map(|i| ((i as f32) * 0.11).sin() * 1.5)
            .collect();
        let stride = rows + 3; // non-contiguous token rows exercise the strided view

        let host = jxvgpu_core::detect_cpu_capabilities().expect("host capabilities");
        let disp = SimdDispatcher::new(&host, None, 1);

        let mut out = vec![f32::NAN; (seq - 1) * stride + rows];
        disp.dispatch_matmul_q4_0_f32_multi(&w, &x, &mut out, rows, stride, seq)
            .expect("multi-token matmul");

        for s in 0..seq {
            let mut expected = vec![0.0f32; rows];
            disp.dispatch_matvec_q4_0_f32(
                &w,
                &x[s * blocks * 32..(s + 1) * blocks * 32],
                &mut expected,
            )
            .expect("per-token matvec");
            for r in 0..rows {
                let got = out[s * stride + r];
                let tol = 1e-3 * expected[r].abs().max(1.0);
                assert!(
                    (got - expected[r]).abs() <= tol,
                    "token {s} row {r}: matvec={} gemm={got}",
                    expected[r]
                );
            }
        }
    }
}
