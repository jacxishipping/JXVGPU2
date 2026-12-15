use jxvgpu_core::{JxError, JxResult};
use jxvgpu_scheduler::ParallelExecutor;

use crate::simd::dispatcher::{DispatchMode, DispatchReceipt, SimdDispatcher};

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Disjoint row blocks `[row_start * n .. row_end * n)` are mutated by separate worker threads.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr(*const f32);
// SAFETY: Shared read-only matrix inputs `a` and `b` outlive `parallel_for`.
unsafe impl Send for SendConstPtr {}
unsafe impl Sync for SendConstPtr {}

impl SendConstPtr {
    #[inline]
    fn get(self) -> *const f32 {
        self.0
    }
}

/// Kernel 4: Dense FP32 matrix multiplication `C[M, N] = A[M, K] * B[K, N]`
/// with cache-blocked C++20 SIMD micro-kernels and row-partitioned work stealing.
#[allow(clippy::too_many_arguments)]
pub fn matmul_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> JxResult<DispatchReceipt> {
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| JxError::InvalidArgument("m * k overflow".into()))?;
    let expected_b = k
        .checked_mul(n)
        .ok_or_else(|| JxError::InvalidArgument("k * n overflow".into()))?;
    let expected_c = m
        .checked_mul(n)
        .ok_or_else(|| JxError::InvalidArgument("m * n overflow".into()))?;

    if a.len() != expected_a || b.len() != expected_b || c.len() != expected_c {
        return Err(JxError::InvalidArgument(format!(
            "matmul_f32 shape mismatch for ({m}x{k}) * ({k}x{n}): a={}/{expected_a}, b={}/{expected_b}, c={}/{expected_c}",
            a.len(),
            b.len(),
            c.len()
        )));
    }

    let receipt = dispatcher.plan_matmul(m, k, n);
    if m == 0 || k == 0 || n == 0 {
        return Ok(receipt);
    }

    if let (Some(exec), DispatchMode::ParallelSimd | DispatchMode::ParallelScalar) =
        (executor, receipt.mode)
    {
        let rows_per_task = m.div_ceil(receipt.worker_threads_used.max(1) * 2).max(1);
        let pa = SendConstPtr(a.as_ptr());
        let pb = SendConstPtr(b.as_ptr());
        let pc = SendMutPtr(c.as_mut_ptr());
        let len_a = a.len();
        let len_b = b.len();
        let disp = dispatcher.clone();

        exec.parallel_for(m, rows_per_task, move |row_start, row_end| {
            let rows = row_end - row_start;
            // SAFETY: `a` and `b` are read-only; `c_rows` covers rows `[row_start..row_end)` exclusively.
            let sa = unsafe { std::slice::from_raw_parts(pa.get(), len_a) };
            let sb = unsafe { std::slice::from_raw_parts(pb.get(), len_b) };
            let sc =
                unsafe { std::slice::from_raw_parts_mut(pc.get().add(row_start * n), rows * n) };
            disp.dispatch_matmul_rows(sa, sb, sc, m, k, n, row_start, row_end)
        })?;
    } else {
        dispatcher.dispatch_matmul_rows(a, b, c, m, k, n, 0, m)?;
    }

    Ok(receipt)
}

/// Kernel 5: Cache-blocked matrix transpose `out[cols, rows] = input[rows, cols]^T`.
pub fn transpose_f32(input: &[f32], out: &mut [f32], rows: usize, cols: usize) -> JxResult<()> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| JxError::InvalidArgument("rows * cols overflow".into()))?;
    if input.len() != total || out.len() != total {
        return Err(JxError::InvalidArgument(format!(
            "transpose_f32 size mismatch for {rows}x{cols}: in={}, out={}",
            input.len(),
            out.len()
        )));
    }

    const TILE: usize = 32;
    for r0 in (0..rows).step_by(TILE) {
        let r_lim = (r0 + TILE).min(rows);
        for c0 in (0..cols).step_by(TILE) {
            let c_lim = (c0 + TILE).min(cols);
            for r in r0..r_lim {
                for c in c0..c_lim {
                    out[c * rows + r] = input[r * cols + c];
                }
            }
        }
    }
    Ok(())
}
