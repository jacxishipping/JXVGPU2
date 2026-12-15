use jxvgpu_core::{JxError, JxResult};

use jxvgpu_scheduler::ParallelExecutor;

use crate::kernels::parallel::{SendConstPtr, SendMutPtr};
use crate::simd::dispatcher::{DispatchMode, DispatchReceipt, SimdDispatcher};

/// Kernel 8: Rectified Linear Unit `out[i] = max(0, input[i])` with SIMD dispatch.
pub fn relu_f32(
    dispatcher: &SimdDispatcher,
    input: &[f32],
    out: &mut [f32],
) -> JxResult<DispatchReceipt> {
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "relu_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    let receipt = DispatchReceipt {
        kernel_name: "relu".to_string(),
        selected_isa: dispatcher.selected_isa(),
        mode: crate::simd::dispatcher::DispatchMode::SingleThreadedSimd,
        worker_threads_used: 1,
        workload_elements: input.len(),
    };
    dispatcher.dispatch_relu(input, out)?;
    Ok(receipt)
}

/// Kernel 9: Gaussian Error Linear Unit (GELU) `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "gelu_f32 length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;

    for (x, y) in input.iter().copied().zip(out.iter_mut()) {
        let x3 = x * x * x;
        let inner = SQRT_2_OVER_PI * (x + COEFF * x3);
        *y = 0.5 * x * (1.0 + inner.tanh());
    }
    Ok(())
}

/// SIMD + parallel GELU dispatch over a flat elementwise buffer.
pub fn gelu_f32_dispatch(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    input: &[f32],
    out: &mut [f32],
) -> JxResult<()> {
    if input.len() != out.len() {
        return Err(JxError::InvalidArgument(format!(
            "gelu_f32_dispatch length mismatch: in={}, out={}",
            input.len(),
            out.len()
        )));
    }
    if input.is_empty() {
        return Ok(());
    }

    let receipt = dispatcher.plan_rows("gelu", input.len());
    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk = (input.len() / receipt.worker_threads_used.max(1)).max(4_096);
        let pin = SendConstPtr::new(input);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(input.len(), chunk, move |start, end| {
            let len = end - start;
            // SAFETY: Element ranges are disjoint across workers and both buffers
            // outlive `parallel_for`, which joins all chunks before returning.
            let src = unsafe { pin.slice(start, len) };
            let dst = unsafe { pout.slice_mut(start, len) };
            disp.dispatch_gelu(src, dst)
        })?;
    } else {
        dispatcher.dispatch_gelu(input, out)?;
    }
    Ok(())
}
