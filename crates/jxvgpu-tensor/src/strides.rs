use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::shape::Shape;

/// Per-dimension element strides supporting contiguous, transposed, sliced, and broadcast views.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Strides {
    strides: Vec<usize>,
}

impl Strides {
    pub fn new(strides: Vec<usize>) -> Self {
        Self { strides }
    }

    /// Computes standard C / row-major contiguous strides for `shape`.
    pub fn contiguous_row_major(shape: &Shape) -> Self {
        let dims = shape.dims();
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        Self { strides }
    }

    /// Computes Fortran / column-major strides for `shape`.
    pub fn contiguous_col_major(shape: &Shape) -> Self {
        let dims = shape.dims();
        let mut strides = vec![1usize; dims.len()];
        for i in 1..dims.len() {
            strides[i] = strides[i - 1] * dims[i - 1];
        }
        Self { strides }
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// Checks whether `self` represents a dense row-major contiguous layout for `shape`.
    pub fn is_row_major_contiguous(&self, shape: &Shape) -> bool {
        if self.strides.len() != shape.rank() {
            return false;
        }
        let expected = Self::contiguous_row_major(shape);
        for ((&s, &exp), &dim) in self
            .strides
            .iter()
            .zip(expected.strides.iter())
            .zip(shape.dims().iter())
        {
            if dim > 1 && s != exp {
                return false;
            }
            if s == 0 && dim > 1 {
                return false;
            }
        }
        true
    }

    /// Computes broadcasted strides (with stride `0` along broadcast-expanded dimensions)
    /// when viewing a tensor of `(src_shape, self)` as `target_shape`.
    pub fn broadcast_to(&self, src_shape: &Shape, target_shape: &Shape) -> JxResult<Self> {
        if src_shape.rank() > target_shape.rank() {
            return Err(JxError::InvalidArgument(format!(
                "cannot broadcast higher rank {} to lower rank {}",
                src_shape.rank(),
                target_shape.rank()
            )));
        }

        let rank_diff = target_shape.rank() - src_shape.rank();
        let mut out = vec![0usize; target_shape.rank()];

        for (i, out_stride) in out.iter_mut().enumerate() {
            let t_dim = target_shape.dims()[i];
            if i < rank_diff {
                *out_stride = 0;
            } else {
                let s_idx = i - rank_diff;
                let s_dim = src_shape.dims()[s_idx];
                if s_dim == t_dim {
                    *out_stride = self.strides[s_idx];
                } else if s_dim == 1 {
                    *out_stride = 0;
                } else {
                    return Err(JxError::InvalidArgument(format!(
                        "cannot broadcast dimension {s_dim} to {t_dim}"
                    )));
                }
            }
        }

        Ok(Self { strides: out })
    }

    /// Converts a flat row-major logical index `0..shape.numel()` into the strided element offset.
    pub fn offset_for_linear_index(&self, shape: &Shape, mut linear_idx: usize) -> usize {
        let dims = shape.dims();
        let mut offset = 0usize;
        for i in (0..dims.len()).rev() {
            let d = dims[i];
            let coord = linear_idx % d;
            linear_idx /= d;
            offset += coord * self.strides[i];
        }
        offset
    }
}
