//! Shared raw-pointer wrappers for partitioning disjoint slice ranges across
//! `ParallelExecutor` worker threads.
//!
//! `ParallelExecutor::parallel_for` requires a `'static` closure, so borrowed
//! slices are passed as pointers instead. Callers guarantee that every range
//! handed to a worker is disjoint and that the underlying slices outlive the
//! `parallel_for` call (which always joins all submitted chunks before returning).

/// Shared pointer to a slice, `Send + Sync` under the same bounds as `&[T]`.
#[derive(Clone, Copy)]
pub(crate) struct SendConstPtr<T>(*const T);

// SAFETY: Equivalent to sharing `&[T]` across threads.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    pub(crate) fn new(slice: &[T]) -> Self {
        Self(slice.as_ptr())
    }

    /// # Safety
    ///
    /// `start + len` must not exceed the original slice length, and the original
    /// slice must stay alive and unmodified for lifetime `'a`.
    pub(crate) unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a [T] {
        // SAFETY: Guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(self.0.add(start), len) }
    }
}

/// Exclusive pointer to a slice, `Send + Sync` under the same bounds as `&mut [T]`.
#[derive(Clone, Copy)]
pub(crate) struct SendMutPtr<T>(*mut T);

// SAFETY: Equivalent to sending an exclusive `&mut [T]` across threads.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    pub(crate) fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    /// # Safety
    ///
    /// `start + len` must not exceed the original slice length, ranges handed to
    /// different workers must be disjoint, and the original slice must stay alive
    /// for lifetime `'a`.
    pub(crate) unsafe fn slice_mut<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        // SAFETY: Guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

use jxvgpu_core::{JxError, JxResult};

/// Validates a flat row-major buffer for a row-wise kernel and returns the row count.
pub(crate) fn validate_row_layout(
    kernel: &str,
    input: &[f32],
    out: &[f32],
    row_len: usize,
) -> JxResult<usize> {
    if row_len == 0 {
        return Err(JxError::InvalidArgument(format!(
            "{kernel}: row_len must be non-zero"
        )));
    }
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "{kernel} length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    if !input.len().is_multiple_of(row_len) {
        return Err(JxError::InvalidArgument(format!(
            "{kernel}: input length {} is not a multiple of row_len {row_len}",
            input.len()
        )));
    }
    Ok(input.len() / row_len)
}
