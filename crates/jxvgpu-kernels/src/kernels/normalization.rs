use jxvgpu_core::{JxError, JxResult};
use jxvgpu_scheduler::ParallelExecutor;

use crate::kernels::parallel::{validate_row_layout, SendConstPtr, SendMutPtr};
use crate::simd::dispatcher::{DispatchMode, SimdDispatcher};

/// Kernel 10: Layer Normalization `(x - mean) / sqrt(var + eps) * weight + bias`.
pub fn layer_norm_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    eps: f32,
) -> JxResult<()> {
    let n = input.len();
    if n == 0 {
        return Ok(());
    }
    if weight.len() != n || out.len() != n || bias.is_some_and(|b| b.len() != n) {
        return Err(JxError::InvalidArgument(
            "layer_norm_f32 slice length mismatch".into(),
        ));
    }

    let mean: f64 = input.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
    let var: f64 = input
        .iter()
        .map(|&x| {
            let d = (x as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);

    let inv_std = 1.0f32 / ((var as f32) + eps).sqrt();
    let mean_f32 = mean as f32;

    if let Some(b) = bias {
        for i in 0..n {
            out[i] = (input[i] - mean_f32) * inv_std * weight[i] + b[i];
        }
    } else {
        for i in 0..n {
            out[i] = (input[i] - mean_f32) * inv_std * weight[i];
        }
    }
    Ok(())
}

/// Kernel 11: Root Mean Square Normalization `x / sqrt(mean(x^2) + eps) * weight`.
pub fn rms_norm_f32(input: &[f32], weight: &[f32], out: &mut [f32], eps: f32) -> JxResult<()> {
    let n = input.len();
    if n == 0 {
        return Ok(());
    }
    if weight.len() != n || out.len() != n {
        return Err(JxError::InvalidArgument(
            "rms_norm_f32 slice length mismatch".into(),
        ));
    }

    let mean_sq: f64 = input
        .iter()
        .map(|&x| {
            let d = x as f64;
            d * d
        })
        .sum::<f64>()
        / (n as f64);

    let inv_rms = 1.0f32 / ((mean_sq as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = input[i] * inv_rms * weight[i];
    }
    Ok(())
}

fn layer_norm_dispatch(
    dispatcher: &SimdDispatcher,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    eps: f32,
) -> JxResult<()> {
    dispatcher.dispatch_layer_norm(input, weight, bias, out, eps)
}

/// Row-batched LayerNorm over a flat `[rows, row_len]` buffer, parallelized across
/// disjoint rows when the workload crosses the multithreading threshold.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_rows_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_len: usize,
    eps: f32,
) -> JxResult<()> {
    let rows = validate_row_layout("layer_norm_rows_f32", input, out, row_len)?;
    if weight.len() != row_len || bias.is_some_and(|b| b.len() != row_len) {
        return Err(JxError::InvalidArgument(format!(
            "layer_norm_rows_f32 weight/bias length must match row_len ({row_len})"
        )));
    }
    if rows == 0 {
        return Ok(());
    }

    let receipt = dispatcher.plan_rows("layer_norm", input.len());
    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk_rows = (rows / receipt.worker_threads_used.max(1)).max(1);
        let pin = SendConstPtr::new(input);
        let pweight = SendConstPtr::new(weight);
        let pbias = bias.map(SendConstPtr::new);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(rows, chunk_rows, move |start, end| {
            for row in start..end {
                let offset = row * row_len;
                // SAFETY: Row ranges are disjoint across workers and every source slice
                // outlives `parallel_for`, which joins all chunks before returning.
                let (src, dst) =
                    unsafe { (pin.slice(offset, row_len), pout.slice_mut(offset, row_len)) };
                let w = unsafe { pweight.slice(0, row_len) };
                let b = pbias.map(|p| unsafe { p.slice(0, row_len) });
                layer_norm_dispatch(&disp, src, w, b, dst, eps)?;
            }
            Ok(())
        })?;
    } else {
        for row in 0..rows {
            let offset = row * row_len;
            layer_norm_dispatch(
                dispatcher,
                &input[offset..offset + row_len],
                weight,
                bias,
                &mut out[offset..offset + row_len],
                eps,
            )?;
        }
    }
    Ok(())
}

/// Row-batched RMSNorm over a flat `[rows, row_len]` buffer, parallelized across
/// disjoint rows when the workload crosses the multithreading threshold.
pub fn rms_norm_rows_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    input: &[f32],
    weight: &[f32],
    out: &mut [f32],
    row_len: usize,
    eps: f32,
) -> JxResult<()> {
    let rows = validate_row_layout("rms_norm_rows_f32", input, out, row_len)?;
    if weight.len() != row_len {
        return Err(JxError::InvalidArgument(format!(
            "rms_norm_rows_f32 weight length must match row_len ({row_len})"
        )));
    }
    if rows == 0 {
        return Ok(());
    }

    let receipt = dispatcher.plan_rows("rms_norm", input.len());
    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let chunk_rows = (rows / receipt.worker_threads_used.max(1)).max(1);
        let pin = SendConstPtr::new(input);
        let pweight = SendConstPtr::new(weight);
        let pout = SendMutPtr::new(out);
        let disp = dispatcher.clone();

        exec.parallel_for(rows, chunk_rows, move |start, end| {
            for row in start..end {
                let offset = row * row_len;
                // SAFETY: Row ranges are disjoint across workers and every source slice
                // outlives `parallel_for`, which joins all chunks before returning.
                let src = unsafe { pin.slice(offset, row_len) };
                let dst = unsafe { pout.slice_mut(offset, row_len) };
                let w = unsafe { pweight.slice(0, row_len) };
                disp.dispatch_rms_norm(src, w, dst, eps)?;
            }
            Ok(())
        })?;
    } else {
        for row in 0..rows {
            let offset = row * row_len;
            dispatcher.dispatch_rms_norm(
                &input[offset..offset + row_len],
                weight,
                &mut out[offset..offset + row_len],
                eps,
            )?;
        }
    }
    Ok(())
}
