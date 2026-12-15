use jxvgpu_core::{JxError, JxResult};
use jxvgpu_scheduler::ParallelExecutor;

use crate::kernels::parallel::{validate_row_layout, SendConstPtr, SendMutPtr};
use crate::simd::dispatcher::{DispatchMode, SimdDispatcher};

use crate::kernels::reduction::reduce_max_f32;

/// Kernel 7: Numerically stable Softmax `exp(x_i - max(x)) / sum_j exp(x_j - max(x))`.
pub fn softmax_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    if input.is_empty() {
        return Ok(());
    }
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "softmax_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }

    let max_val = reduce_max_f32(input)?;
    let mut sum = 0.0f64;
    for (&x, y) in input.iter().zip(out.iter_mut()) {
        let e = (x - max_val).exp();
        *y = e;
        sum += e as f64;
    }

    let inv_sum = (1.0 / sum) as f32;
    for y in out.iter_mut() {
        *y *= inv_sum;
    }
    Ok(())
}

/// Row-batched Softmax over a flat `[rows, row_len]` buffer, parallelized across
/// disjoint rows when the workload crosses the multithreading threshold.
pub fn softmax_rows_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    input: &[f32],
    out: &mut [f32],
    row_len: usize,
) -> JxResult<()> {
    let rows = validate_row_layout("softmax_rows_f32", input, out, row_len)?;
    if rows == 0 {
        return Ok(());
    }

    let receipt = dispatcher.plan_rows("softmax", input.len());
    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk_rows = (rows / receipt.worker_threads_used.max(1)).max(1);
        let pin = SendConstPtr::new(input);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(rows, chunk_rows, move |start, end| {
            for row in start..end {
                let offset = row * row_len;
                // SAFETY: Row ranges are disjoint across workers and both buffers
                // outlive `parallel_for`, which joins all chunks before returning.
                let src = unsafe { pin.slice(offset, row_len) };
                let dst = unsafe { pout.slice_mut(offset, row_len) };
                disp.dispatch_softmax(src, dst)?;
            }
            Ok(())
        })?;
    } else {
        for row in 0..rows {
            let offset = row * row_len;
            dispatcher.dispatch_softmax(
                &input[offset..offset + row_len],
                &mut out[offset..offset + row_len],
            )?;
        }
    }
    Ok(())
}
