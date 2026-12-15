use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::shape::Shape;
use crate::strides::Strides;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MemoryOrder {
    RowMajorContiguous,
    Strided,
    Broadcasted,
}

/// Complete layout descriptor for a tensor view (shape, strides, and starting element offset).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorLayout {
    shape: Shape,
    strides: Strides,
    element_offset: usize,
}

impl TensorLayout {
    pub fn contiguous(shape: Shape) -> Self {
        let strides = Strides::contiguous_row_major(&shape);
        Self {
            shape,
            strides,
            element_offset: 0,
        }
    }

    pub fn new(shape: Shape, strides: Strides, element_offset: usize) -> JxResult<Self> {
        if strides.as_slice().len() != shape.rank() {
            return Err(JxError::InvalidArgument(
                "strides rank must match shape rank".into(),
            ));
        }
        Ok(Self {
            shape,
            strides,
            element_offset,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn element_offset(&self) -> usize {
        self.element_offset
    }

    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    pub fn is_contiguous(&self) -> bool {
        self.element_offset == 0 && self.strides.is_row_major_contiguous(&self.shape)
    }

    pub fn memory_order(&self) -> MemoryOrder {
        if self.strides.as_slice().contains(&0) {
            MemoryOrder::Broadcasted
        } else if self.strides.is_row_major_contiguous(&self.shape) {
            MemoryOrder::RowMajorContiguous
        } else {
            MemoryOrder::Strided
        }
    }

    /// Returns a transposed layout swapping `dim0` and `dim1` without copying data.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> JxResult<Self> {
        let rank = self.shape.rank();
        if dim0 >= rank || dim1 >= rank {
            return Err(JxError::InvalidArgument(format!(
                "transpose dims ({dim0}, {dim1}) out of bounds for rank {rank}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        dims.swap(dim0, dim1);
        let mut strides = self.strides.as_slice().to_vec();
        strides.swap(dim0, dim1);

        Ok(Self {
            shape: Shape::new(dims)?,
            strides: Strides::new(strides),
            element_offset: self.element_offset,
        })
    }

    /// Returns a sliced layout along dimension `dim` for `[start..end)` without copying data.
    pub fn slice_dim(&self, dim: usize, start: usize, end: usize) -> JxResult<Self> {
        let dim_len = self.shape.dim(dim)?;
        if start >= end || end > dim_len {
            return Err(JxError::InvalidArgument(format!(
                "invalid slice range {start}..{end} on dimension {dim} of size {dim_len}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        dims[dim] = end - start;
        let new_offset = self.element_offset + start * self.strides.as_slice()[dim];

        Ok(Self {
            shape: Shape::new(dims)?,
            strides: self.strides.clone(),
            element_offset: new_offset,
        })
    }

    /// Returns a broadcasted layout matching `target_shape` without copying data.
    pub fn broadcast_to(&self, target_shape: &Shape) -> JxResult<Self> {
        let new_strides = self.strides.broadcast_to(&self.shape, target_shape)?;
        Ok(Self {
            shape: target_shape.clone(),
            strides: new_strides,
            element_offset: self.element_offset,
        })
    }

    /// Maps logical index `0..self.numel()` to the underlying storage element index.
    pub fn storage_index(&self, linear_idx: usize) -> usize {
        self.element_offset
            + self
                .strides
                .offset_for_linear_index(&self.shape, linear_idx)
    }
}
