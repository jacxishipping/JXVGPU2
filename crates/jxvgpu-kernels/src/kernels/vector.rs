use std::sync::Mutex;

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_memory::DeviceBuffer;
use jxvgpu_scheduler::ParallelExecutor;

use super::parallel::{SendConstPtr, SendMutPtr};
use crate::simd::dispatcher::{DispatchMode, DispatchReceipt, SimdDispatcher};
/// Kernel 1: Vector addition `out[i] = a[i] + b[i]` with automatic SIMD & parallel dispatch.
pub fn vector_add_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) -> JxResult<DispatchReceipt> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "vector_add_f32 length mismatch: a={}, b={}, out={}",
            a.len(),
            b.len(),
            out.len()
        )));
    }
    let receipt = dispatcher.plan_vector("vector_add", a.len());

    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk = (a.len() / receipt.worker_threads_used.max(1)).max(16_384);
        let pa = SendConstPtr::new(a);
        let pb = SendConstPtr::new(b);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(a.len(), chunk, move |start, end| {
            let len = end - start;
            // SAFETY: Each chunk `[start..end)` is strictly disjoint across worker threads.
            let sa = unsafe { pa.slice(start, len) };
            let sb = unsafe { pb.slice(start, len) };
            let sout = unsafe { pout.slice_mut(start, len) };
            disp.dispatch_vec_add(sa, sb, sout)
        })?;
    } else {
        dispatcher.dispatch_vec_add(a, b, out)?;
    }

    Ok(receipt)
}

/// Executes `vector_add_f32` directly on virtual `DeviceBuffer`s backed by aligned host RAM.
pub fn vector_add_buffers_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    a_buf: &DeviceBuffer,
    b_buf: &DeviceBuffer,
    out_buf: &DeviceBuffer,
    elements: usize,
) -> JxResult<DispatchReceipt> {
    let byte_len = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| JxError::InvalidArgument("elements byte overflow".into()))?;
    let ga = a_buf.map()?;
    let gb = b_buf.map()?;
    let mut gout = out_buf.map_mut()?;
    if ga.len() < byte_len || gb.len() < byte_len || gout.len() < byte_len {
        return Err(JxError::InvalidArgument(
            "device buffer smaller than requested f32 element count".into(),
        ));
    }
    // SAFETY: `DeviceBuffer` guarantees >= 64-byte alignment, which satisfies `f32` alignment.
    let sa = unsafe { std::slice::from_raw_parts(ga.as_ptr() as *const f32, elements) };
    let sb = unsafe { std::slice::from_raw_parts(gb.as_ptr() as *const f32, elements) };
    let sout = unsafe { std::slice::from_raw_parts_mut(gout.as_mut_ptr() as *mut f32, elements) };
    vector_add_f32(dispatcher, executor, sa, sb, sout)
}

/// Kernel 2: Vector multiplication `out[i] = a[i] * b[i]` with automatic SIMD & parallel dispatch.
pub fn vector_mul_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) -> JxResult<DispatchReceipt> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "vector_mul_f32 length mismatch: a={}, b={}, out={}",
            a.len(),
            b.len(),
            out.len()
        )));
    }
    let receipt = dispatcher.plan_vector("vector_mul", a.len());

    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk = (a.len() / receipt.worker_threads_used.max(1)).max(16_384);
        let pa = SendConstPtr::new(a);
        let pb = SendConstPtr::new(b);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(a.len(), chunk, move |start, end| {
            let len = end - start;
            // SAFETY: Each chunk `[start..end)` is strictly disjoint across worker threads.
            let sa = unsafe { pa.slice(start, len) };
            let sb = unsafe { pb.slice(start, len) };
            let sout = unsafe { pout.slice_mut(start, len) };
            disp.dispatch_vec_mul(sa, sb, sout)
        })?;
    } else {
        dispatcher.dispatch_vec_mul(a, b, out)?;
    }

    Ok(receipt)
}

/// Kernel 6: Dot product `sum(a[i] * b[i])`.
pub fn dot_product_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    a: &[f32],
    b: &[f32],
) -> JxResult<(f32, DispatchReceipt)> {
    if a.len() != b.len() {
        return Err(JxError::InvalidArgument(format!(
            "dot_product_f32 length mismatch: a={}, b={}",
            a.len(),
            b.len()
        )));
    }
    let receipt = dispatcher.plan_vector("dot_product", a.len());

    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk = (a.len() / receipt.worker_threads_used.max(1)).max(16_384);
        let pa = SendConstPtr::new(a);
        let pb = SendConstPtr::new(b);
        let disp = dispatcher.clone();
        let partial_sums = std::sync::Arc::new(Mutex::new(0.0f64));
        let partial_clone = std::sync::Arc::clone(&partial_sums);

        exec.parallel_for(a.len(), chunk, move |start, end| {
            let len = end - start;
            // SAFETY: `pa` and `pb` are valid for `[start..end)`.
            let sa = unsafe { pa.slice(start, len) };
            let sb = unsafe { pb.slice(start, len) };
            let part = disp.dispatch_dot(sa, sb)?;
            if let Ok(mut g) = partial_clone.lock() {
                *g += part as f64;
            }
            Ok(())
        })?;

        let total = *partial_sums
            .lock()
            .map_err(|_| JxError::Device("dot_product lock poisoned".into()))?
            as f32;
        Ok((total, receipt))
    } else {
        let sum = dispatcher.dispatch_dot(a, b)?;
        Ok((sum, receipt))
    }
}

/// Kernel 14: Tensor copying `dst[i] = src[i]`.
pub fn tensor_copy_f32(src: &[f32], dst: &mut [f32]) -> JxResult<()> {
    if src.len() != dst.len() {
        return Err(JxError::InvalidArgument(format!(
            "tensor_copy_f32 length mismatch: src={}, dst={}",
            src.len(),
            dst.len()
        )));
    }
    dst.copy_from_slice(src);
    Ok(())
}
