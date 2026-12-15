use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::{reduce_max_f32, reduce_mean_f32, reduce_min_f32, reduce_sum_f32, relu_f32};

use crate::dtype::DType;
use crate::shape::Shape;
use crate::tensor::Tensor;

impl Tensor {
    /// Elementwise tensor addition (`self + rhs`) with automatic NumPy broadcasting and SIMD dispatch.
    pub fn add(&self, rhs: &Tensor) -> JxResult<Tensor> {
        if self.shape() == rhs.shape()
            && self.dtype == DType::F32
            && rhs.dtype == DType::F32
            && self.is_contiguous()
            && rhs.is_contiguous()
        {
            let a = self.to_f32_vec()?;
            let b = rhs.to_f32_vec()?;
            let mut out = vec![0.0f32; a.len()];
            self.backend.kernels().vec_add_f32(&a, &b, &mut out)?;
            return Tensor::from_f32(&self.backend, self.shape().clone(), &out);
        }
        self.broadcast_binary_op(rhs, |x, y| x + y)
    }

    /// Elementwise tensor subtraction (`self - rhs`) with NumPy broadcasting.
    pub fn sub(&self, rhs: &Tensor) -> JxResult<Tensor> {
        self.broadcast_binary_op(rhs, |x, y| x - y)
    }

    /// Elementwise tensor multiplication (`self * rhs`) with automatic NumPy broadcasting and SIMD dispatch.
    pub fn mul(&self, rhs: &Tensor) -> JxResult<Tensor> {
        if self.shape() == rhs.shape()
            && self.dtype == DType::F32
            && rhs.dtype == DType::F32
            && self.is_contiguous()
            && rhs.is_contiguous()
        {
            let a = self.to_f32_vec()?;
            let b = rhs.to_f32_vec()?;
            let mut out = vec![0.0f32; a.len()];
            self.backend.kernels().vec_mul_f32(&a, &b, &mut out)?;
            return Tensor::from_f32(&self.backend, self.shape().clone(), &out);
        }
        self.broadcast_binary_op(rhs, |x, y| x * y)
    }

    /// Elementwise tensor division (`self / rhs`) with NumPy broadcasting.
    pub fn div(&self, rhs: &Tensor) -> JxResult<Tensor> {
        self.broadcast_binary_op(rhs, |x, y| x / y)
    }

    fn broadcast_binary_op<F>(&self, rhs: &Tensor, op: F) -> JxResult<Tensor>
    where
        F: Fn(f32, f32) -> f32,
    {
        let out_shape = self.shape().broadcast_with(rhs.shape())?;
        let lhs_view = self.broadcast_to(&out_shape)?;
        let rhs_view = rhs.broadcast_to(&out_shape)?;

        let lhs_vals = lhs_view.to_f32_vec()?;
        let rhs_vals = rhs_view.to_f32_vec()?;
        let out: Vec<f32> = lhs_vals
            .into_iter()
            .zip(rhs_vals)
            .map(|(x, y)| op(x, y))
            .collect();

        Tensor::from_f32(&self.backend, out_shape, &out)
    }

    /// 2D and Batched N-D Matrix Multiplication (`[..., M, K] x [..., K, N] -> [..., M, N]`)
    /// dispatched through the SIMD + parallel C++20 `KernelEngine`.
    pub fn matmul(&self, rhs: &Tensor) -> JxResult<Tensor> {
        let (out_shape, batch_count, m, k, n) = self.shape().matmul_output_with(rhs.shape())?;
        let a_data = self.to_f32_vec()?;
        let b_data = rhs.to_f32_vec()?;
        let mut c_data = vec![0.0f32; out_shape.numel()];

        let a_stride = m * k;
        let b_stride = k * n;
        let c_stride = m * n;

        for batch in 0..batch_count {
            let a_slice = &a_data[batch * a_stride..(batch + 1) * a_stride];
            let b_slice = &b_data[batch * b_stride..(batch + 1) * b_stride];
            let c_slice = &mut c_data[batch * c_stride..(batch + 1) * c_stride];
            self.backend
                .kernels()
                .matmul_f32(a_slice, b_slice, c_slice, m, k, n)?;
        }

        Tensor::from_f32(&self.backend, out_shape, &c_data)
    }

    /// Full tensor sum reduction.
    pub fn sum_all(&self) -> JxResult<f32> {
        let data = self.to_f32_vec()?;
        reduce_sum_f32(&data)
    }

    /// Full tensor mean reduction.
    pub fn mean_all(&self) -> JxResult<f32> {
        let data = self.to_f32_vec()?;
        reduce_mean_f32(&data)
    }

    /// Full tensor maximum reduction.
    pub fn max_all(&self) -> JxResult<f32> {
        let data = self.to_f32_vec()?;
        reduce_max_f32(&data)
    }

    /// Full tensor minimum reduction.
    pub fn min_all(&self) -> JxResult<f32> {
        let data = self.to_f32_vec()?;
        reduce_min_f32(&data)
    }

    /// Sums along a specific axis `axis`.
    pub fn sum_axis(&self, axis: usize, keep_dim: bool) -> JxResult<Tensor> {
        let dims = self.shape().dims();
        if axis >= dims.len() {
            return Err(JxError::InvalidArgument(format!(
                "sum_axis {axis} out of bounds for rank {}",
                dims.len()
            )));
        }

        let outer: usize = dims[..axis].iter().product();
        let axis_len = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();

        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; outer * inner];

        for o in 0..outer {
            for k in 0..axis_len {
                let base = (o * axis_len + k) * inner;
                for i in 0..inner {
                    out[o * inner + i] += src[base + i];
                }
            }
        }

        let mut out_dims = Vec::new();
        for (idx, &d) in dims.iter().enumerate() {
            if idx == axis {
                if keep_dim {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(d);
            }
        }
        if out_dims.is_empty() {
            out_dims.push(1);
        }

        Tensor::from_f32(&self.backend, Shape::new(out_dims)?, &out)
    }

    /// Applies SIMD-accelerated ReLU activation (`max(0, x)`).
    pub fn relu(&self) -> JxResult<Tensor> {
        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; src.len()];
        relu_f32(self.backend.kernels().dispatcher(), &src, &mut out)?;
        Tensor::from_f32(&self.backend, self.shape().clone(), &out)
    }

    /// Applies GELU activation elementwise.
    pub fn gelu(&self) -> JxResult<Tensor> {
        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; src.len()];
        self.backend.kernels().gelu_f32(&src, &mut out)?;
        Tensor::from_f32(&self.backend, self.shape().clone(), &out)
    }

    /// Applies numerically stable Softmax along the last dimension of the tensor.
    pub fn softmax_last_dim(&self) -> JxResult<Tensor> {
        let last_dim = *self.shape().dims().last().unwrap_or(&1);
        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; src.len()];
        self.backend
            .kernels()
            .softmax_rows_f32(&src, &mut out, last_dim)?;
        Tensor::from_f32(&self.backend, self.shape().clone(), &out)
    }

    /// Applies Layer Normalization along the last dimension of the tensor.
    pub fn layer_norm(&self, weight: &[f32], bias: Option<&[f32]>, eps: f32) -> JxResult<Tensor> {
        let last_dim = *self.shape().dims().last().unwrap_or(&1);
        if weight.len() != last_dim || bias.is_some_and(|b| b.len() != last_dim) {
            return Err(JxError::InvalidArgument(format!(
                "layer_norm weight/bias length must match last dimension ({last_dim})"
            )));
        }

        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; src.len()];
        self.backend
            .kernels()
            .layer_norm_rows_f32(&src, weight, bias, &mut out, last_dim, eps)?;
        Tensor::from_f32(&self.backend, self.shape().clone(), &out)
    }

    /// Applies Root Mean Square Normalization (RMSNorm) along the last dimension of the tensor.
    pub fn rms_norm(&self, weight: &[f32], eps: f32) -> JxResult<Tensor> {
        let last_dim = *self.shape().dims().last().unwrap_or(&1);
        if weight.len() != last_dim {
            return Err(JxError::InvalidArgument(format!(
                "rms_norm weight length ({}) must match last dimension ({last_dim})",
                weight.len()
            )));
        }

        let src = self.to_f32_vec()?;
        let mut out = vec![0.0f32; src.len()];
        self.backend
            .kernels()
            .rms_norm_rows_f32(&src, weight, &mut out, last_dim, eps)?;
        Tensor::from_f32(&self.backend, self.shape().clone(), &out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::TensorBackend;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_kernels::KernelEngine;
    use jxvgpu_memory::{MemoryPolicy, VirtualMemoryEngine};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};
    use std::sync::Arc;

    fn make_test_backend() -> TensorBackend {
        let host = detect_cpu_capabilities().expect("host detection");
        let mem =
            VirtualMemoryEngine::new("JX-VGPU-CPU-0", MemoryPolicy::with_budget(64 * 1024 * 1024));
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            4,
            SchedulingPolicy::Balanced,
        )));
        let kernels = KernelEngine::new(&host, None, exec);
        TensorBackend::new(host, mem, kernels)
    }

    #[test]
    fn tensor_dtypes_f32_f16_bf16_i8_i4_roundtrip_accurately() {
        let backend = make_test_backend();
        let shape = Shape::new(vec![2, 4]).unwrap();
        let vals = [-3.5f32, -1.25, -0.5, 0.0, 0.5, 1.25, 2.5, 3.5];

        let t_f32 = Tensor::from_f32(&backend, shape.clone(), &vals).unwrap();
        assert_eq!(t_f32.to_f32_vec().unwrap(), vals);

        let t_f16 = Tensor::from_f16_f32(&backend, shape.clone(), &vals).unwrap();
        for (a, b) in t_f16.to_f32_vec().unwrap().into_iter().zip(vals) {
            assert!((a - b).abs() < 1e-3);
        }

        let t_bf16 = Tensor::from_bf16_f32(&backend, shape.clone(), &vals).unwrap();
        for (a, b) in t_bf16.to_f32_vec().unwrap().into_iter().zip(vals) {
            assert!((a - b).abs() < 2e-2);
        }

        let t_i8 = Tensor::quantize_i8(&backend, shape.clone(), &vals).unwrap();
        for (a, b) in t_i8.to_f32_vec().unwrap().into_iter().zip(vals) {
            assert!((a - b).abs() < 0.05);
        }

        let t_i4 = Tensor::quantize_i4(&backend, shape, &vals).unwrap();
        for (a, b) in t_i4.to_f32_vec().unwrap().into_iter().zip(vals) {
            assert!((a - b).abs() < 0.30);
        }
    }

    #[test]
    fn views_broadcasting_and_transposed_matmul_work() {
        let backend = make_test_backend();

        // Broadcasting [2, 3] + [1, 3] -> [2, 3]
        let a = Tensor::from_f32(
            &backend,
            Shape::new(vec![2, 3]).unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();
        let bias = Tensor::from_f32(
            &backend,
            Shape::new(vec![1, 3]).unwrap(),
            &[10.0, 20.0, 30.0],
        )
        .unwrap();
        let added = a.add(&bias).unwrap();
        assert_eq!(
            added.to_f32_vec().unwrap(),
            vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
        );

        // Zero-copy transpose [2, 3] -> [3, 2] and matmul: [2, 3] x [3, 2] -> [2, 2]
        let a_t = a.transpose(0, 1).unwrap();
        assert!(!a_t.is_contiguous());
        assert_eq!(a_t.shape().dims(), &[3, 2]);

        let prod = a.matmul(&a_t).unwrap();
        assert_eq!(prod.shape().dims(), &[2, 2]);
        // Row 0 dot Row 0 = 1+4+9 = 14; Row 0 dot Row 1 = 4+10+18 = 32; Row 1 dot Row 1 = 16+25+36 = 77
        assert_eq!(prod.to_f32_vec().unwrap(), vec![14.0, 32.0, 32.0, 77.0]);

        // Axis sum, Softmax, LayerNorm, RMSNorm
        let col_sum = a.sum_axis(0, false).unwrap();
        assert_eq!(col_sum.shape().dims(), &[3]);
        assert_eq!(col_sum.to_f32_vec().unwrap(), vec![5.0, 7.0, 9.0]);

        let sm = a.softmax_last_dim().unwrap().to_f32_vec().unwrap();
        assert!((sm[0..3].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((sm[3..6].iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let ln = a.layer_norm(&[1.0, 1.0, 1.0], None, 1e-5).unwrap();
        let ln_vals = ln.to_f32_vec().unwrap();
        assert!(ln_vals[0..3].iter().sum::<f32>().abs() < 1e-5);
    }
}
