use jxvgpu_core::{CppKernelBridge, JxResult};

pub fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
    CppKernelBridge::vec_add_f32_avx512(a, b, out)
}

pub fn vec_mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
    CppKernelBridge::vec_mul_f32_avx512(a, b, out)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> JxResult<f32> {
    CppKernelBridge::dot_f32_avx512(a, b)
}

pub fn relu_f32(input: &[f32], out: &mut [f32]) -> JxResult<()> {
    CppKernelBridge::relu_f32_avx512(input, out)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_rows_f32(
    a: &[f32],
    b: &[f32],
    c_rows: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
) -> JxResult<()> {
    CppKernelBridge::matmul_f32_avx512_rows(a, b, c_rows, m, k, n, row_start, row_end)
}
