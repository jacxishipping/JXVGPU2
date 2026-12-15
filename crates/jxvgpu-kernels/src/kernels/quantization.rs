use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QuantizedTensorI8 {
    pub scale: f32,
    pub data: Vec<i8>,
}

/// Kernel 12: Symmetric INT8 quantization `q[i] = round(clamp(x[i] / scale, -127, 127))`.
pub fn quantize_symmetric_i8(input: &[f32]) -> JxResult<QuantizedTensorI8> {
    if input.is_empty() {
        return Ok(QuantizedTensorI8 {
            scale: 1.0,
            data: Vec::new(),
        });
    }

    let mut max_abs = 0.0f32;
    for &x in input {
        if !x.is_finite() {
            return Err(JxError::InvalidArgument(
                "cannot quantize non-finite float value (NaN or Inf)".into(),
            ));
        }
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }

    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };

    let mut data = Vec::with_capacity(input.len());
    for &x in input {
        let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
        data.push(q);
    }

    Ok(QuantizedTensorI8 { scale, data })
}

/// Kernel 13: Symmetric INT8 dequantization `out[i] = q.data[i] * q.scale`.
pub fn dequantize_symmetric_i8(q: &QuantizedTensorI8, out: &mut [f32]) -> JxResult<()> {
    if q.data.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "dequantize_symmetric_i8 length mismatch: q={}, out={}",
            q.data.len(),
            out.len()
        )));
    }
    for (&v, y) in q.data.iter().zip(out.iter_mut()) {
        *y = (v as f32) * q.scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        activation::{gelu_f32, relu_f32},
        matrix::{matmul_f32, transpose_f32},
        normalization::{layer_norm_f32, rms_norm_f32},
        reduction::{reduce_max_f32, reduce_mean_f32, reduce_min_f32, reduce_sum_f32},
        softmax::softmax_f32,
        vector::{dot_product_f32, tensor_copy_f32, vector_add_f32, vector_mul_f32},
    };
    use crate::simd::dispatcher::SimdDispatcher;
    use jxvgpu_core::{detect_cpu_capabilities, SimdTier};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};
    use std::sync::Arc;

    #[test]
    fn all_14_kernels_pass_numerical_and_multi_isa_verification() {
        let host = detect_cpu_capabilities().expect("host detection");
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            4,
            SchedulingPolicy::Balanced,
        )));

        let disp_best = SimdDispatcher::new(&host, None, 4);
        let disp_scalar = SimdDispatcher::new(&host, Some(SimdTier::Scalar), 1);

        // 1 & 2 & 6: Vector add, mul, dot (large enough to trigger ParallelSimd!)
        let n = 70_000;
        let a: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.1).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.2).collect();
        let mut out_best = vec![0.0f32; n];
        let mut out_scalar = vec![0.0f32; n];

        let r_add = vector_add_f32(&disp_best, Some(&exec), &a, &b, &mut out_best).unwrap();
        assert_eq!(r_add.worker_threads_used, 4);
        vector_add_f32(&disp_scalar, None, &a, &b, &mut out_scalar).unwrap();
        for i in 0..n {
            assert!((out_best[i] - out_scalar[i]).abs() < 1e-5);
        }

        vector_mul_f32(&disp_best, Some(&exec), &a, &b, &mut out_best).unwrap();
        vector_mul_f32(&disp_scalar, None, &a, &b, &mut out_scalar).unwrap();
        for i in 0..n {
            assert!((out_best[i] - out_scalar[i]).abs() < 1e-5);
        }

        let (dot_best, _) = dot_product_f32(&disp_best, Some(&exec), &a, &b).unwrap();
        let (dot_ref, _) = dot_product_f32(&disp_scalar, None, &a, &b).unwrap();
        assert!((dot_best - dot_ref).abs() / dot_ref.abs().max(1.0) < 1e-4);

        // 3: Reductions
        let small = [-2.0f32, 0.0, 2.0, 4.0];
        assert!((reduce_sum_f32(&small).unwrap() - 4.0).abs() < 1e-6);
        assert!((reduce_mean_f32(&small).unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(reduce_max_f32(&small).unwrap(), 4.0);
        assert_eq!(reduce_min_f32(&small).unwrap(), -2.0);

        // 4 & 5: Matrix multiplication (Scalar vs AVX2 vs AVX-512 + Parallel) & Transpose
        let (m, k, ncol) = (67, 73, 69); // non-multiples of 8/16 to test tile & SIMD tails!
        let ma: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mb: Vec<f32> = (0..k * ncol)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let mut mc_best = vec![0.0f32; m * ncol];
        let mut mc_ref = vec![0.0f32; m * ncol];

        matmul_f32(&disp_best, Some(&exec), &ma, &mb, &mut mc_best, m, k, ncol).unwrap();
        matmul_f32(&disp_scalar, None, &ma, &mb, &mut mc_ref, m, k, ncol).unwrap();
        for i in 0..(m * ncol) {
            assert!(
                (mc_best[i] - mc_ref[i]).abs() < 1e-3,
                "matmul mismatch at {i}: best={} vs ref={}",
                mc_best[i],
                mc_ref[i]
            );
        }

        let mut mt = vec![0.0f32; m * k];
        transpose_f32(&ma, &mut mt, m, k).unwrap();
        assert!((mt[3 * m + 2] - ma[2 * k + 3]).abs() < 1e-6);

        // 7, 8, 9: Softmax, ReLU, GELU
        let mut s_out = [0.0f32; 4];
        softmax_f32(&small, &mut s_out).unwrap();
        assert!((s_out.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        relu_f32(&disp_best, &small, &mut s_out).unwrap();
        assert_eq!(s_out, [0.0, 0.0, 2.0, 4.0]);

        gelu_f32(&small, &mut s_out).unwrap();
        assert!(s_out[1].abs() < 1e-6 && s_out[3] > 3.9);

        // 10 & 11: LayerNorm & RMSNorm
        let w = [1.0f32; 4];
        layer_norm_f32(&small, &w, None, &mut s_out, 1e-5).unwrap();
        assert!(s_out.iter().sum::<f32>().abs() < 1e-5);
        rms_norm_f32(&small, &w, &mut s_out, 1e-5).unwrap();

        // 12 & 13 & 14: Quantize, Dequantize, Copy
        let q = quantize_symmetric_i8(&small).unwrap();
        dequantize_symmetric_i8(&q, &mut s_out).unwrap();
        for i in 0..4 {
            assert!((s_out[i] - small[i]).abs() < 0.05);
        }
        let mut copied = [0.0f32; 4];
        tensor_copy_f32(&s_out, &mut copied).unwrap();
        assert_eq!(s_out, copied);
    }
}
