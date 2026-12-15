pub mod activation;
pub mod matrix;
pub mod normalization;
mod parallel;
pub mod quantization;
pub mod reduction;
pub mod softmax;
pub mod vector;

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{CpuCapabilities, JxResult, KernelTelemetryCounters, SimdTier};
use jxvgpu_scheduler::ParallelExecutor;

use crate::simd::dispatcher::{DispatchReceipt, SimdDispatcher};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub id: u32,
    pub name: String,
    pub category: String,
    pub data_types: Vec<String>,
    pub supports_simd: bool,
    pub supports_parallel: bool,
    pub active_isa: SimdTier,
}

/// Returns the catalog of all 14 native compute kernels registered in Module D.
/// Capability flags strictly reflect actual implemented SIMD and parallel execution paths (JXV-H05).
pub fn list_registered_kernels(active_isa: SimdTier) -> Vec<KernelDescriptor> {
    let entries = [
        (1, "vector_add", "vector", &["f32"][..], true, true),
        (2, "vector_mul", "vector", &["f32"][..], true, true),
        (3, "vector_reduce", "reduction", &["f32"][..], true, false),
        (4, "matmul", "matrix", &["f32"][..], true, true),
        (5, "matrix_transpose", "matrix", &["f32"][..], false, false),
        (6, "dot_product", "vector", &["f32"][..], true, true),
        (7, "softmax", "activation", &["f32"][..], true, true),
        (8, "relu", "activation", &["f32"][..], true, false),
        (9, "gelu", "activation", &["f32"][..], true, true),
        (10, "layer_norm", "normalization", &["f32"][..], true, true),
        (11, "rms_norm", "normalization", &["f32"][..], true, true),
        (
            12,
            "quantize_i8",
            "quantization",
            &["f32->i8"][..],
            false,
            false,
        ),
        (
            13,
            "dequantize_i8",
            "quantization",
            &["i8->f32"][..],
            false,
            false,
        ),
        (
            14,
            "tensor_copy",
            "memory",
            &["f32", "u8"][..],
            false,
            false,
        ),
    ];

    entries
        .into_iter()
        .map(
            |(id, name, category, dtypes, supports_simd, supports_parallel)| KernelDescriptor {
                id,
                name: name.to_string(),
                category: category.to_string(),
                data_types: dtypes.iter().map(|s| (*s).to_string()).collect(),
                supports_simd,
                supports_parallel,
                active_isa: if supports_simd {
                    active_isa
                } else {
                    SimdTier::Scalar
                },
            },
        )
        .collect()
}

/// High-level Compute Kernel Engine binding the `SimdDispatcher` and `ParallelExecutor`.
#[derive(Debug, Clone)]
pub struct KernelEngine {
    dispatcher: SimdDispatcher,
    executor: Arc<ParallelExecutor>,
    telemetry: Option<Arc<KernelTelemetryCounters>>,
}

impl KernelEngine {
    pub fn new(
        host: &CpuCapabilities,
        simd_ceiling: Option<SimdTier>,
        executor: Arc<ParallelExecutor>,
    ) -> Self {
        let dispatcher = SimdDispatcher::new(host, simd_ceiling, executor.num_workers());
        Self {
            dispatcher,
            executor,
            telemetry: None,
        }
    }

    /// Attaches per-device kernel telemetry counters to this engine.
    pub fn with_telemetry(mut self, telemetry: Arc<KernelTelemetryCounters>) -> Self {
        self.telemetry = Some(telemetry);
        self
    }

    pub fn with_isa_override(&self, tier: SimdTier) -> Self {
        Self {
            dispatcher: self.dispatcher.clone().with_isa_override(tier),
            executor: Arc::clone(&self.executor),
            telemetry: self.telemetry.clone(),
        }
    }

    /// Runs one kernel dispatch, recording its execution time when telemetry is attached.
    fn timed<R>(&self, f: impl FnOnce() -> JxResult<R>) -> JxResult<R> {
        let start = Instant::now();
        let result = f();
        if result.is_ok() {
            if let Some(telemetry) = &self.telemetry {
                telemetry.record(start.elapsed().as_micros() as u64, 0);
            }
        }
        result
    }

    pub fn dispatcher(&self) -> &SimdDispatcher {
        &self.dispatcher
    }

    pub fn executor(&self) -> &Arc<ParallelExecutor> {
        &self.executor
    }

    pub fn list_kernels(&self) -> Vec<KernelDescriptor> {
        list_registered_kernels(self.dispatcher.selected_isa())
    }

    pub fn vec_add_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt> {
        self.timed(|| vector::vector_add_f32(&self.dispatcher, Some(&self.executor), a, b, out))
    }

    pub fn vec_mul_f32(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<DispatchReceipt> {
        self.timed(|| vector::vector_mul_f32(&self.dispatcher, Some(&self.executor), a, b, out))
    }

    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> JxResult<(f32, DispatchReceipt)> {
        self.timed(|| vector::dot_product_f32(&self.dispatcher, Some(&self.executor), a, b))
    }

    pub fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> JxResult<DispatchReceipt> {
        self.timed(|| matrix::matmul_f32(&self.dispatcher, Some(&self.executor), a, b, c, m, k, n))
    }

    pub fn softmax_f32(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        self.timed(|| self.dispatcher.dispatch_softmax(input, out))
    }

    /// Row-batched SIMD + parallel Softmax over `[rows, row_len]`.
    pub fn softmax_rows_f32(&self, input: &[f32], out: &mut [f32], row_len: usize) -> JxResult<()> {
        self.timed(|| {
            softmax::softmax_rows_f32(&self.dispatcher, Some(&self.executor), input, out, row_len)
        })
    }

    /// Elementwise SIMD + parallel GELU.
    pub fn gelu_f32(&self, input: &[f32], out: &mut [f32]) -> JxResult<()> {
        self.timed(|| {
            activation::gelu_f32_dispatch(&self.dispatcher, Some(&self.executor), input, out)
        })
    }

    pub fn layer_norm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        self.timed(|| {
            self.dispatcher
                .dispatch_layer_norm(input, weight, bias, out, eps)
        })
    }

    /// Row-batched SIMD + parallel LayerNorm over `[rows, row_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_rows_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        row_len: usize,
        eps: f32,
    ) -> JxResult<()> {
        self.timed(|| {
            normalization::layer_norm_rows_f32(
                &self.dispatcher,
                Some(&self.executor),
                input,
                weight,
                bias,
                out,
                row_len,
                eps,
            )
        })
    }

    pub fn rms_norm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        self.timed(|| self.dispatcher.dispatch_rms_norm(input, weight, out, eps))
    }

    /// Row-batched SIMD + parallel RMSNorm over `[rows, row_len]`.
    pub fn rms_norm_rows_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        row_len: usize,
        eps: f32,
    ) -> JxResult<()> {
        self.timed(|| {
            normalization::rms_norm_rows_f32(
                &self.dispatcher,
                Some(&self.executor),
                input,
                weight,
                out,
                row_len,
                eps,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_scheduler::{SchedulerConfig, SchedulingPolicy};

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn parallel_row_normalization_matches_scalar_reference() {
        let host = detect_cpu_capabilities().expect("host detection");
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            4,
            SchedulingPolicy::Balanced,
        )));
        let engine = KernelEngine::new(&host, None, Arc::clone(&exec));
        let disp_scalar = SimdDispatcher::new(&host, Some(SimdTier::Scalar), 1);

        let row_len = 512;
        let rows = 2_048; // 1,048,576 elements: at ROW_MT_THRESHOLD_ELEMENTS
        let n = row_len * rows;
        let input: Vec<f32> = (0..n).map(|i| ((i % 251) as f32 - 125.0) * 0.01).collect();
        let weight: Vec<f32> = (0..row_len).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
        let bias: Vec<f32> = (0..row_len)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.01)
            .collect();

        let mut expected = vec![0.0f32; n];
        let mut actual = vec![0.0f32; n];

        for row in 0..rows {
            let range = row * row_len..(row + 1) * row_len;
            disp_scalar
                .dispatch_layer_norm(
                    &input[range.clone()],
                    &weight,
                    Some(&bias),
                    &mut expected[range],
                    1e-5,
                )
                .unwrap();
        }
        engine
            .layer_norm_rows_f32(&input, &weight, Some(&bias), &mut actual, row_len, 1e-5)
            .unwrap();
        assert!(
            max_abs_diff(&expected, &actual) < 2e-4,
            "layer_norm parallel rows mismatch"
        );

        for row in 0..rows {
            let range = row * row_len..(row + 1) * row_len;
            disp_scalar
                .dispatch_rms_norm(&input[range.clone()], &weight, &mut expected[range], 1e-5)
                .unwrap();
        }
        engine
            .rms_norm_rows_f32(&input, &weight, &mut actual, row_len, 1e-5)
            .unwrap();
        assert!(
            max_abs_diff(&expected, &actual) < 2e-4,
            "rms_norm parallel rows mismatch"
        );

        for row in 0..rows {
            let range = row * row_len..(row + 1) * row_len;
            disp_scalar
                .dispatch_softmax(&input[range.clone()], &mut expected[range])
                .unwrap();
        }
        engine
            .softmax_rows_f32(&input, &mut actual, row_len)
            .unwrap();
        assert!(
            max_abs_diff(&expected, &actual) < 2e-6,
            "softmax parallel rows mismatch"
        );

        disp_scalar.dispatch_gelu(&input, &mut expected).unwrap();
        engine.gelu_f32(&input, &mut actual).unwrap();
        assert!(
            max_abs_diff(&expected, &actual) < 2e-5,
            "gelu parallel mismatch"
        );

        exec.shutdown();
    }
}
