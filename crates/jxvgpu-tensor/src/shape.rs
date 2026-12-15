use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

/// N-dimensional tensor shape with overflow-checked element counting and broadcasting rules.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> JxResult<Self> {
        let dims = dims.into();
        if dims.is_empty() {
            return Err(JxError::InvalidArgument(
                "tensor shape must have at least 1 dimension".into(),
            ));
        }
        let mut total = 1usize;
        for &d in &dims {
            if d == 0 {
                return Err(JxError::InvalidArgument(
                    "tensor dimension cannot be 0".into(),
                ));
            }
            total = total
                .checked_mul(d)
                .ok_or_else(|| JxError::InvalidArgument("tensor shape numel overflow".into()))?;
        }
        let _ = total;
        Ok(Self { dims })
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn dim(&self, index: usize) -> JxResult<usize> {
        self.dims.get(index).copied().ok_or_else(|| {
            JxError::InvalidArgument(format!(
                "dimension index {index} out of bounds for rank {}",
                self.dims.len()
            ))
        })
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().copied().product()
    }

    /// Computes the NumPy-style broadcasted output shape for two shapes `a` and `b`.
    pub fn broadcast_with(&self, other: &Shape) -> JxResult<Shape> {
        let max_rank = self.rank().max(other.rank());
        let mut out = vec![1usize; max_rank];

        for (i, out_dim) in out.iter_mut().enumerate() {
            let da = if i < max_rank - self.rank() {
                1
            } else {
                self.dims[i - (max_rank - self.rank())]
            };
            let db = if i < max_rank - other.rank() {
                1
            } else {
                other.dims[i - (max_rank - other.rank())]
            };

            if da == db {
                *out_dim = da;
            } else if da == 1 {
                *out_dim = db;
            } else if db == 1 {
                *out_dim = da;
            } else {
                return Err(JxError::InvalidArgument(format!(
                    "shapes {:?} and {:?} are not broadcast-compatible",
                    self.dims, other.dims
                )));
            }
        }

        Shape::new(out)
    }

    /// Validates and computes output shape for matrix multiplication (`[..., M, K] x [..., K, N] -> [..., M, N]`).
    pub fn matmul_output_with(&self, rhs: &Shape) -> JxResult<(Shape, usize, usize, usize, usize)> {
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(JxError::InvalidArgument(format!(
                "matmul requires rank >= 2 tensors, got {:?} and {:?}",
                self.dims, rhs.dims
            )));
        }

        let m = self.dims[self.rank() - 2];
        let k_lhs = self.dims[self.rank() - 1];
        let k_rhs = rhs.dims[rhs.rank() - 2];
        let n = rhs.dims[rhs.rank() - 1];

        if k_lhs != k_rhs {
            return Err(JxError::InvalidArgument(format!(
                "matmul inner dimension mismatch: {:?} vs {:?}",
                self.dims, rhs.dims
            )));
        }

        let lhs_batch = &self.dims[..self.rank() - 2];
        let rhs_batch = &rhs.dims[..rhs.rank() - 2];
        if lhs_batch != rhs_batch {
            return Err(JxError::InvalidArgument(format!(
                "matmul batch dimensions must match: {:?} vs {:?}",
                lhs_batch, rhs_batch
            )));
        }

        let batch_count: usize = lhs_batch.iter().copied().product::<usize>().max(1);
        let mut out_dims = lhs_batch.to_vec();
        out_dims.push(m);
        out_dims.push(n);
        Ok((Shape::new(out_dims)?, batch_count, m, k_lhs, n))
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.dims)
    }
}
