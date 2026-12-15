use std::ffi::CStr;
use std::os::raw::c_char;

use serde::{Deserialize, Serialize};

use crate::error::{JxError, JxResult};

pub const EXPECTED_ABI_MAJOR: u32 = 0;
pub const EXPECTED_ABI_MINOR: u32 = 5;

const STATUS_OK: i32 = 0;
const STATUS_INVALID_ARG: i32 = 1;
const STATUS_UNSUPPORTED_ISA: i32 = 2;
const STATUS_MISALIGNED: i32 = 3;
const STATUS_OVERFLOW: i32 = 4;

#[repr(C)]
struct RawAbiInfo {
    abi_major: u32,
    abi_minor: u32,
    abi_patch: u32,
    pointer_size_bytes: u32,
    recommended_alignment_bytes: u32,
    compiler_id: *const c_char,
    build_profile: *const c_char,
    cxx_standard: *const c_char,
}

extern "C" {
    fn jxvgpu_get_abi_info(out_info: *mut RawAbiInfo) -> i32;

    // Scalar baseline
    fn jxvgpu_kernel_vec_add_f32_scalar(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_scalar(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_scalar(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_scalar(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_scalar_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // AVX2 + FMA
    fn jxvgpu_kernel_vec_add_f32_avx2(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_avx2(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_avx2(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_avx2(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_avx2_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // AVX-512
    fn jxvgpu_kernel_vec_add_f32_avx512(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_avx512(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_avx512(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_avx512(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_avx512_rows(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;

    // Quantized block dot products (Q8_0: 34B/32 weights, Q4_0: 18B/32 weights)
    fn jxvgpu_kernel_dot_q8_0_f32_scalar(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_avx2(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_avx512(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    fn jxvgpu_kernel_dot_q4_0_f32_scalar(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_avx2(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_avx512(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    // Reduce sum & RMSNorm
    fn jxvgpu_kernel_reduce_sum_f32_scalar(input: *const f32, len: usize, out_sum: *mut f32)
        -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_avx2(input: *const f32, len: usize, out_sum: *mut f32) -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_avx512(input: *const f32, len: usize, out_sum: *mut f32)
        -> i32;
    fn jxvgpu_kernel_reduce_sum_f32_neon(input: *const f32, len: usize, out_sum: *mut f32) -> i32;

    fn jxvgpu_kernel_rms_norm_f32_scalar(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_avx2(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_avx512(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_rms_norm_f32_neon(
        input: *const f32,
        weight: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;

    // LayerNorm, Softmax & GELU
    fn jxvgpu_kernel_layer_norm_f32_scalar(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_layer_norm_f32_avx2(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_layer_norm_f32_avx512(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_layer_norm_f32_neon(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        len: usize,
        eps: f32,
    ) -> i32;
    fn jxvgpu_kernel_softmax_f32_scalar(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_softmax_f32_avx2(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_softmax_f32_avx512(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_softmax_f32_neon(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_gelu_f32_scalar(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_gelu_f32_avx2(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_gelu_f32_avx512(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_gelu_f32_neon(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_silu_mul_f32_scalar(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_silu_mul_f32_neon(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    // ARM NEON kernels
    fn jxvgpu_kernel_vec_add_f32_neon(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_vec_mul_f32_neon(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        len: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_f32_neon(
        a: *const f32,
        b: *const f32,
        len: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_relu_f32_neon(input: *const f32, out: *mut f32, len: usize) -> i32;
    fn jxvgpu_kernel_matmul_f32_neon_rows(
        a: *const f32,
        b: *const f32,
        c_rows: *mut f32,
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> i32;
    fn jxvgpu_kernel_dot_q8_0_f32_neon(
        q8_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;
    fn jxvgpu_kernel_dot_q4_0_f32_neon(
        q4_blocks: *const core::ffi::c_void,
        x: *const f32,
        num_blocks: usize,
        out_sum: *mut f32,
    ) -> i32;

    // Multi-row GEMV kernels (F32, F16, Q8_0, Q4_0)
    fn jxvgpu_kernel_matvec_f32_scalar(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_avx2(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_avx512(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f32_neon(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_f16_f32_scalar(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_avx2(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_avx512(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_f16_f32_neon(
        w_f16: *const u16,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q8_0_f32_scalar(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_avx2(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_avx512(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q8_0_f32_neon(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q4_0_f32_scalar(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_avx2(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_avx512(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_neon(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;

    fn jxvgpu_kernel_matvec_q8_0_f32_dotprod(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_0_f32_dotprod(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q4_0_f32_dotprod(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
        seq_len: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matmul_q8_0_f32_dotprod(
        w_q8: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        in_cols: usize,
        seq_len: usize,
        out_stride: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_scalar(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_neon(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q4_1_f32_dotprod(
        w_q4: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
    fn jxvgpu_kernel_matvec_q6_k_f32_neon(
        w_q6: *const core::ffi::c_void,
        x: *const f32,
        out: *mut f32,
        out_rows: usize,
        blocks_per_row: usize,
    ) -> i32;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AbiInfo {
    pub abi_major: u32,
    pub abi_minor: u32,
    pub abi_patch: u32,
    pub pointer_size_bytes: u32,
    pub recommended_alignment_bytes: u32,
    pub compiler_id: String,
    pub build_profile: String,
    pub cxx_standard: String,
}

fn map_status(code: i32, context: &str) -> JxResult<()> {
    match code {
        STATUS_OK => Ok(()),
        STATUS_INVALID_ARG => Err(JxError::InvalidArgument(format!(
            "C++ ABI rejected argument in {context}"
        ))),
        STATUS_UNSUPPORTED_ISA => Err(JxError::Unsupported(format!(
            "unsupported ISA requested in {context}"
        ))),
        STATUS_MISALIGNED => Err(JxError::Abi {
            code,
            message: format!("buffer alignment requirement violated in {context}"),
        }),
        STATUS_OVERFLOW => Err(JxError::Abi {
            code,
            message: format!("integer overflow detected in {context}"),
        }),
        other => Err(JxError::Abi {
            code: other,
            message: format!("internal C++ kernel failure in {context}"),
        }),
    }
}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return "unknown".to_string();
    }
    // SAFETY: The C++ ABI returns pointers to static string literals with lifetime 'static.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Safe Rust facade over the linked C++20 `jxvgpu_kernels` library.
pub struct CppKernelBridge;

#[allow(clippy::too_many_arguments)]
impl CppKernelBridge {
    /// Queries C++20 kernel library metadata and verifies ABI version compatibility.
    pub fn verify_and_get_info() -> JxResult<AbiInfo> {
        let mut raw = RawAbiInfo {
            abi_major: 0,
            abi_minor: 0,
            abi_patch: 0,
            pointer_size_bytes: 0,
            recommended_alignment_bytes: 0,
            compiler_id: std::ptr::null(),
            build_profile: std::ptr::null(),
            cxx_standard: std::ptr::null(),
        };

        // SAFETY: `raw` is a valid, stack-allocated `RawAbiInfo` matching `jxvgpu_abi_info_t`.
        let status = unsafe { jxvgpu_get_abi_info(&mut raw) };
        map_status(status, "jxvgpu_get_abi_info")?;

        if raw.abi_major != EXPECTED_ABI_MAJOR || raw.abi_minor < EXPECTED_ABI_MINOR {
            return Err(JxError::AbiVersionMismatch {
                expected_major: EXPECTED_ABI_MAJOR,
                expected_minor: EXPECTED_ABI_MINOR,
                actual_major: raw.abi_major,
                actual_minor: raw.abi_minor,
                actual_patch: raw.abi_patch,
            });
        }

        if raw.pointer_size_bytes as usize != std::mem::size_of::<usize>() {
            return Err(JxError::Abi {
                code: -1,
                message: format!(
                    "pointer width mismatch: Rust={} bytes, C++={} bytes",
                    std::mem::size_of::<usize>(),
                    raw.pointer_size_bytes
                ),
            });
        }

        Ok(AbiInfo {
            abi_major: raw.abi_major,
            abi_minor: raw.abi_minor,
            abi_patch: raw.abi_patch,
            pointer_size_bytes: raw.pointer_size_bytes,
            recommended_alignment_bytes: raw.recommended_alignment_bytes,
            compiler_id: cstr_to_string(raw.compiler_id),
            build_profile: cstr_to_string(raw.build_profile),
            cxx_standard: cstr_to_string(raw.cxx_standard),
        })
    }

    // --- Scalar wrappers ---

    pub fn vec_add_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_scalar")?;
        // SAFETY: Slices are validated equal length and non-overlapping.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_scalar(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_scalar")
    }

    pub fn vec_mul_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_scalar")?;
        // SAFETY: Slices are validated equal length and non-overlapping.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_scalar(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_scalar")
    }

    pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> JxResult<f32> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in dot_f32_scalar: a={}, b={}",
                a.len(),
                b.len()
            )));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: `a` and `b` have equal length `a.len()`, and `out_sum` is a valid mutable f32.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_scalar(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn relu_f32_scalar(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_scalar length mismatch".into(),
            ));
        }
        // SAFETY: Slices have equal length and valid pointers.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_scalar(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_scalar")
    }

    pub fn matmul_f32_scalar_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: `c_rows` points directly to row `row_start` with exact validated length `(row_end - row_start) * n`.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_scalar_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_scalar_rows")
    }

    // --- AVX2 + FMA wrappers (require runtime feature check!) ---

    pub fn vec_add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_avx2")?;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_avx2")
    }

    pub fn vec_mul_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_avx2")?;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_avx2")
    }

    pub fn dot_f32_avx2(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_avx2 length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn relu_f32_avx2(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_avx2 length mismatch".into(),
            ));
        }
        // SAFETY: AVX2+FMA verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_avx2(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_avx2")
    }

    pub fn matmul_f32_avx2_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: AVX2+FMA verified at runtime; `c_rows` points directly to row `row_start` with validated bounds.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_avx2_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_avx2_rows")
    }

    // --- AVX-512 wrappers (require runtime feature check!) ---

    pub fn vec_add_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_avx512")?;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_avx512(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_avx512")
    }

    pub fn vec_mul_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_avx512")?;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_avx512(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_avx512")
    }

    pub fn dot_f32_avx512(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_avx512 length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_dot_f32_avx512(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_avx512")?;
        Ok(out_sum)
    }

    pub fn relu_f32_avx512(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_avx512 length mismatch".into(),
            ));
        }
        // SAFETY: AVX-512F verified at runtime; slices validated.
        let status =
            unsafe { jxvgpu_kernel_relu_f32_avx512(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_avx512")
    }

    pub fn matmul_f32_avx512_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        // SAFETY: AVX-512F verified at runtime; `c_rows` points directly to row `row_start` with validated bounds.
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_avx512_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_avx512_rows")
    }

    // --- Quantized Q8_0 & Q4_0 block dot-product wrappers ---

    pub fn dot_q8_0_f32_scalar(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_scalar")?;
        let mut out_sum = 0.0f32;
        // SAFETY: Byte length verified to equal `num_blocks * 34` and `x.len() == num_blocks * 32`.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_scalar(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn dot_q8_0_f32_avx2(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma_f16c()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_avx2")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_avx2(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn dot_q8_0_f32_avx512(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f_f16c()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_avx512")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_avx512(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_avx512")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_scalar(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_scalar")?;
        let mut out_sum = 0.0f32;
        // SAFETY: Byte length verified to equal `num_blocks * 18` and `x.len() == num_blocks * 32`.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_scalar(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_scalar")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_avx2(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma_f16c()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_avx2")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX2+FMA+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_avx2(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_avx2")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_avx512(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f_f16c()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_avx512")?;
        let mut out_sum = 0.0f32;
        // SAFETY: AVX-512F+F16C verified; buffer lengths validated.
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_avx512(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_avx512")?;
        Ok(out_sum)
    }

    // --- ARM NEON wrappers ---

    pub fn vec_add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_add_f32_neon")?;
        let status = unsafe {
            jxvgpu_kernel_vec_add_f32_neon(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_add_f32_neon")
    }

    pub fn vec_mul_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(a.len(), b.len(), out.len(), "vec_mul_f32_neon")?;
        let status = unsafe {
            jxvgpu_kernel_vec_mul_f32_neon(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len())
        };
        map_status(status, "jxvgpu_kernel_vec_mul_f32_neon")
    }

    pub fn dot_f32_neon(a: &[f32], b: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "dot_f32_neon length mismatch".into(),
            ));
        }
        let mut out_sum = 0.0f32;
        let status =
            unsafe { jxvgpu_kernel_dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len(), &mut out_sum) };
        map_status(status, "jxvgpu_kernel_dot_f32_neon")?;
        Ok(out_sum)
    }

    pub fn relu_f32_neon(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(
                "relu_f32_neon length mismatch".into(),
            ));
        }
        let status =
            unsafe { jxvgpu_kernel_relu_f32_neon(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(status, "jxvgpu_kernel_relu_f32_neon")
    }

    pub fn matmul_f32_neon_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matmul_rows(a, b, c_rows, m, k, n, row_start, row_end)?;
        let status = unsafe {
            jxvgpu_kernel_matmul_f32_neon_rows(
                a.as_ptr(),
                b.as_ptr(),
                c_rows.as_mut_ptr(),
                m,
                k,
                n,
                row_start,
                row_end,
            )
        };
        map_status(status, "jxvgpu_kernel_matmul_f32_neon_rows")
    }

    pub fn dot_q8_0_f32_neon(q8_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let num_blocks = Self::check_quant_dot(q8_bytes.len(), x.len(), 34, "dot_q8_0_f32_neon")?;
        let mut out_sum = 0.0f32;
        let status = unsafe {
            jxvgpu_kernel_dot_q8_0_f32_neon(
                q8_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q8_0_f32_neon")?;
        Ok(out_sum)
    }

    pub fn dot_q4_0_f32_neon(q4_bytes: &[u8], x: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let num_blocks = Self::check_quant_dot(q4_bytes.len(), x.len(), 18, "dot_q4_0_f32_neon")?;
        let mut out_sum = 0.0f32;
        let status = unsafe {
            jxvgpu_kernel_dot_q4_0_f32_neon(
                q4_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                num_blocks,
                &mut out_sum,
            )
        };
        map_status(status, "jxvgpu_kernel_dot_q4_0_f32_neon")?;
        Ok(out_sum)
    }

    // --- Reduce sum & RMSNorm wrappers ---

    pub fn reduce_sum_f32_scalar(input: &[f32]) -> JxResult<f32> {
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_scalar(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_scalar")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_avx2(input: &[f32]) -> JxResult<f32> {
        Self::ensure_avx2_fma()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_avx2(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_avx2")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_avx512(input: &[f32]) -> JxResult<f32> {
        Self::ensure_avx512f()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_avx512(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_avx512")?;
        Ok(out)
    }

    pub fn reduce_sum_f32_neon(input: &[f32]) -> JxResult<f32> {
        Self::ensure_neon()?;
        let mut out = 0.0f32;
        let st =
            unsafe { jxvgpu_kernel_reduce_sum_f32_neon(input.as_ptr(), input.len(), &mut out) };
        map_status(st, "jxvgpu_kernel_reduce_sum_f32_neon")?;
        Ok(out)
    }

    pub fn rms_norm_f32_scalar(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_scalar(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_scalar")
    }

    pub fn rms_norm_f32_avx2(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_avx2(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_avx2")
    }

    pub fn rms_norm_f32_avx512(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_avx512(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_avx512")
    }

    pub fn rms_norm_f32_neon(
        input: &[f32],
        weight: &[f32],
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_binary_len(input.len(), weight.len(), out.len(), "rms_norm_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_rms_norm_f32_neon(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_rms_norm_f32_neon")
    }

    // --- LayerNorm, Softmax & GELU wrappers ---

    pub fn layer_norm_f32_scalar(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::check_layer_norm_len(
            input.len(),
            weight.len(),
            bias.map(<[f32]>::len),
            out.len(),
            "layer_norm_f32_scalar",
        )?;
        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        let st = unsafe {
            jxvgpu_kernel_layer_norm_f32_scalar(
                input.as_ptr(),
                weight.as_ptr(),
                bias_ptr,
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_layer_norm_f32_scalar")
    }

    pub fn layer_norm_f32_avx2(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_layer_norm_len(
            input.len(),
            weight.len(),
            bias.map(<[f32]>::len),
            out.len(),
            "layer_norm_f32_avx2",
        )?;
        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        let st = unsafe {
            jxvgpu_kernel_layer_norm_f32_avx2(
                input.as_ptr(),
                weight.as_ptr(),
                bias_ptr,
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_layer_norm_f32_avx2")
    }

    pub fn layer_norm_f32_avx512(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_layer_norm_len(
            input.len(),
            weight.len(),
            bias.map(<[f32]>::len),
            out.len(),
            "layer_norm_f32_avx512",
        )?;
        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        let st = unsafe {
            jxvgpu_kernel_layer_norm_f32_avx512(
                input.as_ptr(),
                weight.as_ptr(),
                bias_ptr,
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_layer_norm_f32_avx512")
    }

    pub fn layer_norm_f32_neon(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        eps: f32,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_layer_norm_len(
            input.len(),
            weight.len(),
            bias.map(<[f32]>::len),
            out.len(),
            "layer_norm_f32_neon",
        )?;
        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        let st = unsafe {
            jxvgpu_kernel_layer_norm_f32_neon(
                input.as_ptr(),
                weight.as_ptr(),
                bias_ptr,
                out.as_mut_ptr(),
                input.len(),
                eps,
            )
        };
        map_status(st, "jxvgpu_kernel_layer_norm_f32_neon")
    }

    pub fn softmax_f32_scalar(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in softmax_f32_scalar: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_softmax_f32_scalar(input.as_ptr(), out.as_mut_ptr(), input.len())
        };
        map_status(st, "jxvgpu_kernel_softmax_f32_scalar")
    }

    pub fn softmax_f32_avx2(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in softmax_f32_avx2: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_softmax_f32_avx2(input.as_ptr(), out.as_mut_ptr(), input.len())
        };
        map_status(st, "jxvgpu_kernel_softmax_f32_avx2")
    }

    pub fn softmax_f32_avx512(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in softmax_f32_avx512: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_softmax_f32_avx512(input.as_ptr(), out.as_mut_ptr(), input.len())
        };
        map_status(st, "jxvgpu_kernel_softmax_f32_avx512")
    }

    pub fn softmax_f32_neon(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in softmax_f32_neon: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_softmax_f32_neon(input.as_ptr(), out.as_mut_ptr(), input.len())
        };
        map_status(st, "jxvgpu_kernel_softmax_f32_neon")
    }

    pub fn gelu_f32_scalar(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in gelu_f32_scalar: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st =
            unsafe { jxvgpu_kernel_gelu_f32_scalar(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(st, "jxvgpu_kernel_gelu_f32_scalar")
    }

    pub fn gelu_f32_avx2(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in gelu_f32_avx2: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st =
            unsafe { jxvgpu_kernel_gelu_f32_avx2(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(st, "jxvgpu_kernel_gelu_f32_avx2")
    }

    pub fn gelu_f32_avx512(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in gelu_f32_avx512: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st =
            unsafe { jxvgpu_kernel_gelu_f32_avx512(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(st, "jxvgpu_kernel_gelu_f32_avx512")
    }

    pub fn gelu_f32_neon(input: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        if input.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in gelu_f32_neon: input={}, out={}",
                input.len(),
                out.len()
            )));
        }
        let st =
            unsafe { jxvgpu_kernel_gelu_f32_neon(input.as_ptr(), out.as_mut_ptr(), input.len()) };
        map_status(st, "jxvgpu_kernel_gelu_f32_neon")
    }

    pub fn silu_mul_f32_scalar(gate: &[f32], up: &[f32], out: &mut [f32]) -> JxResult<()> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in silu_mul_f32_scalar: gate={}, up={}, out={}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_silu_mul_f32_scalar(
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                gate.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_silu_mul_f32_scalar")
    }

    pub fn silu_mul_f32_neon(gate: &[f32], up: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in silu_mul_f32_neon: gate={}, up={}, out={}",
                gate.len(),
                up.len(),
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_silu_mul_f32_neon(
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                gate.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_silu_mul_f32_neon")
    }
    // --- Multi-row GEMV wrappers (F32, F16, Q8_0, Q4_0) ---

    pub fn matvec_f32_scalar(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_scalar(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_scalar")
    }

    pub fn matvec_f32_avx2(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_avx2(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_avx2")
    }

    pub fn matvec_f32_avx512(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_avx512(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_avx512")
    }

    pub fn matvec_f32_neon(w: &[f32], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matvec_dense(w.len(), x.len(), out.len(), "matvec_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f32_neon(
                w.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f32_neon")
    }

    pub fn matvec_f16_f32_scalar(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_scalar")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_scalar(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_scalar")
    }

    pub fn matvec_f16_f32_avx2(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_avx2")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_avx2(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_avx2")
    }

    pub fn matvec_f16_f32_avx512(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_avx512")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_avx512(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_avx512")
    }

    pub fn matvec_f16_f32_neon(w_f16_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        Self::check_matvec_f16(w_f16_bytes, x.len(), out.len(), "matvec_f16_f32_neon")?;
        let st = unsafe {
            jxvgpu_kernel_matvec_f16_f32_neon(
                w_f16_bytes.as_ptr() as *const u16,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_f16_f32_neon")
    }

    pub fn matvec_q8_0_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_scalar")
    }

    pub fn matvec_q8_0_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_avx2")
    }

    pub fn matvec_q8_0_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_avx512")
    }

    pub fn matvec_q8_0_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_neon")
    }

    pub fn matvec_q4_0_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_scalar")
    }

    pub fn matvec_q4_0_f32_avx2(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx2_fma_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_avx2",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_avx2(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_avx2")
    }

    pub fn matvec_q4_0_f32_avx512(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_avx512f_f16c()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_avx512",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_avx512(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_avx512")
    }

    pub fn matvec_q4_0_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_neon")
    }

    /// ARMv8.2-A dot-product variants (compiled only on aarch64; dispatched when the CPU
    /// advertises dot-product support).
    pub fn matvec_q8_0_f32_dotprod(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            34,
            "matvec_q8_0_f32_dotprod",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q8_0_f32_dotprod(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q8_0_f32_dotprod")
    }

    pub fn matvec_q4_0_f32_dotprod(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            18,
            "matvec_q4_0_f32_dotprod",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_0_f32_dotprod(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_0_f32_dotprod")
    }

    /// Multi-token Q4_0 matmul: `out[s * out_stride + o] = dot(w_row o, x_row s)`.
    ///
    /// `out` is a strided view: `seq_len` token rows of `out_rows` values each, `out_stride`
    /// floats apart. Requires `x.len() == seq_len * in_cols`.
    pub fn matmul_q4_0_f32_dotprod(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        out_rows: usize,
        out_stride: usize,
        seq_len: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        const NAME: &str = "matmul_q4_0_f32_dotprod";
        if seq_len == 0 {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: seq_len must be greater than zero"
            )));
        }
        if !x.len().is_multiple_of(seq_len) {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: x length ({}) is not seq_len ({seq_len}) times in_cols",
                x.len()
            )));
        }
        let in_cols = x.len() / seq_len;
        let _ = Self::check_matvec_quant(w_bytes.len(), in_cols, out_rows, 18, NAME)?;
        let needed = (seq_len - 1)
            .checked_mul(out_stride)
            .and_then(|v| v.checked_add(out_rows))
            .ok_or_else(|| JxError::InvalidArgument(format!("{NAME}: output size overflow")))?;
        if out_stride < out_rows || out.len() < needed {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: output view too small (len {}, stride {out_stride}, rows {out_rows}, tokens {seq_len})",
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q4_0_f32_dotprod(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out_rows,
                in_cols,
                seq_len,
                out_stride,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q4_0_f32_dotprod")
    }

    /// Multi-token Q8_0 matmul into a strided output view (`out[s * out_stride + o]`).
    pub fn matmul_q8_0_f32_dotprod(
        w_bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        out_rows: usize,
        out_stride: usize,
        seq_len: usize,
    ) -> JxResult<()> {
        Self::ensure_neon()?;
        const NAME: &str = "matmul_q8_0_f32_dotprod";
        if seq_len == 0 {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: seq_len must be greater than zero"
            )));
        }
        if !x.len().is_multiple_of(seq_len) {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: x length ({}) is not seq_len ({seq_len}) times in_cols",
                x.len()
            )));
        }
        let in_cols = x.len() / seq_len;
        let _ = Self::check_matvec_quant(w_bytes.len(), in_cols, out_rows, 34, NAME)?;
        let needed = (seq_len - 1)
            .checked_mul(out_stride)
            .and_then(|v| v.checked_add(out_rows))
            .ok_or_else(|| JxError::InvalidArgument(format!("{NAME}: output size overflow")))?;
        if out_stride < out_rows || out.len() < needed {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: output view too small (len {}, stride {out_stride}, rows {out_rows}, tokens {seq_len})",
                out.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_matmul_q8_0_f32_dotprod(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out_rows,
                in_cols,
                seq_len,
                out_stride,
            )
        };
        map_status(st, "jxvgpu_kernel_matmul_q8_0_f32_dotprod")
    }

    pub fn matvec_q4_1_f32_scalar(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_scalar",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_scalar(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_scalar")
    }

    pub fn matvec_q4_1_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_neon",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_neon")
    }

    pub fn matvec_q4_1_f32_dotprod(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        let bpr = Self::check_matvec_quant(
            w_bytes.len(),
            x.len(),
            out.len(),
            20,
            "matvec_q4_1_f32_dotprod",
        )?;
        let st = unsafe {
            jxvgpu_kernel_matvec_q4_1_f32_dotprod(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                bpr,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q4_1_f32_dotprod")
    }

    pub fn matvec_q6_k_f32_neon(w_bytes: &[u8], x: &[f32], out: &mut [f32]) -> JxResult<()> {
        Self::ensure_neon()?;
        const NAME: &str = "matvec_q6_k_f32_neon";
        // Q6_K blocks hold 256 elements (unlike the 32-element Q4_0/Q8_0 blocks), so this
        // validates directly instead of using `check_matvec_quant`.
        if x.is_empty() || !x.len().is_multiple_of(256) {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: in_cols ({}) must be a multiple of 256",
                x.len()
            )));
        }
        let blocks = x.len() / 256;
        let expected = out
            .len()
            .checked_mul(blocks)
            .and_then(|v| v.checked_mul(210))
            .ok_or_else(|| JxError::InvalidArgument(format!("{NAME}: dimension overflow")))?;
        if w_bytes.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "{NAME}: quantized bytes ({}) != expected ({expected})",
                w_bytes.len()
            )));
        }
        let st = unsafe {
            jxvgpu_kernel_matvec_q6_k_f32_neon(
                w_bytes.as_ptr() as *const core::ffi::c_void,
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                blocks,
            )
        };
        map_status(st, "jxvgpu_kernel_matvec_q6_k_f32_neon")
    }

    fn check_matvec_dense(
        w_len: usize,
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<()> {
        let expected = out_rows
            .checked_mul(in_cols)
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_len != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w length ({w_len}) != out_rows*in_cols ({expected})"
            )));
        }
        Ok(())
    }

    fn check_matvec_f16(
        w_bytes: &[u8],
        in_cols: usize,
        out_rows: usize,
        name: &str,
    ) -> JxResult<()> {
        let expected = out_rows
            .checked_mul(in_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes.len() != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w_f16 bytes ({}) != expected ({expected})",
                w_bytes.len()
            )));
        }
        if !(w_bytes.as_ptr() as usize).is_multiple_of(2) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: w_f16 buffer is not 2-byte aligned"
            )));
        }
        Ok(())
    }

    fn check_matvec_quant(
        w_bytes: usize,
        in_cols: usize,
        out_rows: usize,
        bytes_per_block: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !in_cols.is_multiple_of(32) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: in_cols ({in_cols}) must be a multiple of 32"
            )));
        }
        let bpr = in_cols / 32;
        let expected = out_rows
            .checked_mul(bpr)
            .and_then(|v| v.checked_mul(bytes_per_block))
            .ok_or_else(|| JxError::InvalidArgument(format!("{name}: dimension overflow")))?;
        if w_bytes != expected {
            return Err(JxError::InvalidArgument(format!(
                "{name}: quantized bytes ({w_bytes}) != expected ({expected})"
            )));
        }
        Ok(bpr)
    }

    fn check_quant_dot(
        block_bytes: usize,
        x_len: usize,
        bytes_per_block: usize,
        name: &str,
    ) -> JxResult<usize> {
        if !x_len.is_multiple_of(32) {
            return Err(JxError::InvalidArgument(format!(
                "{name}: x length ({x_len}) must be a multiple of 32"
            )));
        }
        let num_blocks = x_len / 32;
        if block_bytes != num_blocks * bytes_per_block {
            return Err(JxError::InvalidArgument(format!(
                "{name}: block byte len ({block_bytes}) != num_blocks*bytes_per_block ({})",
                num_blocks * bytes_per_block
            )));
        }
        Ok(num_blocks)
    }

    fn ensure_avx2_fma() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU does not support AVX2 + FMA instructions".into(),
        ))
    }

    fn ensure_avx2_fma_f16c() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU does not support AVX2 + FMA + F16C instructions".into(),
        ))
    }

    fn ensure_avx512f() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU does not support AVX-512F instructions".into(),
        ))
    }

    fn ensure_avx512f_f16c() -> JxResult<()> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Ok(());
            }
        }
        Err(JxError::Unsupported(
            "CPU does not support AVX-512F + F16C instructions".into(),
        ))
    }

    fn ensure_neon() -> JxResult<()> {
        #[cfg(target_arch = "aarch64")]
        {
            Ok(())
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Err(JxError::Unsupported(
                "CPU does not support ARM NEON instructions".into(),
            ))
        }
    }

    fn check_binary_len(a: usize, b: usize, out: usize, name: &str) -> JxResult<()> {
        if a != b || a != out {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in {name}: a={a}, b={b}, out={out}"
            )));
        }
        Ok(())
    }

    fn check_layer_norm_len(
        len: usize,
        weight: usize,
        bias: Option<usize>,
        out: usize,
        name: &str,
    ) -> JxResult<()> {
        if weight != len || out != len || bias.is_some_and(|b| b != len) {
            return Err(JxError::InvalidArgument(format!(
                "slice length mismatch in {name}: input={len}, weight={weight}, bias={bias:?}, out={out}"
            )));
        }
        Ok(())
    }
    fn check_matmul_rows(
        a: &[f32],
        b: &[f32],
        c_rows: &[f32],
        m: usize,
        k: usize,
        n: usize,
        row_start: usize,
        row_end: usize,
    ) -> JxResult<()> {
        if row_start > row_end || row_end > m {
            return Err(JxError::InvalidArgument(format!(
                "invalid matmul row range {row_start}..{row_end} for m={m}"
            )));
        }
        let expected_a = m
            .checked_mul(k)
            .ok_or_else(|| JxError::InvalidArgument("m * k overflow".into()))?;
        let expected_b = k
            .checked_mul(n)
            .ok_or_else(|| JxError::InvalidArgument("k * n overflow".into()))?;
        let expected_c = (row_end - row_start)
            .checked_mul(n)
            .ok_or_else(|| JxError::InvalidArgument("rows * n overflow".into()))?;

        if a.len() < expected_a || b.len() < expected_b || c_rows.len() < expected_c {
            return Err(JxError::InvalidArgument(format!(
                "matmul buffer too small: a={}/{expected_a}, b={}/{expected_b}, c_rows={}/{expected_c}",
                a.len(),
                b.len(),
                c_rows.len()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_handshake_succeeds() {
        let info = CppKernelBridge::verify_and_get_info().expect("C++ ABI handshake failed");
        assert_eq!(info.abi_major, EXPECTED_ABI_MAJOR);
        assert!(info.abi_minor >= EXPECTED_ABI_MINOR);
        assert_eq!(
            info.pointer_size_bytes as usize,
            std::mem::size_of::<usize>()
        );
        assert_eq!(info.recommended_alignment_bytes, 64);
        assert!(!info.compiler_id.is_empty());
    }

    #[test]
    fn scalar_and_simd_kernels_match_numerically() {
        let n = 259; // non-multiple of 16 to exercise scalar tails
        let a: Vec<f32> = (0..n).map(|i| (i as f32 - 50.0) * 0.125).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25).collect();

        let mut out_scalar = vec![0.0f32; n];
        CppKernelBridge::vec_add_f32_scalar(&a, &b, &mut out_scalar).expect("scalar add");
        let dot_scalar = CppKernelBridge::dot_f32_scalar(&a, &b).expect("scalar dot");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut out_avx2 = vec![0.0f32; n];
                CppKernelBridge::vec_add_f32_avx2(&a, &b, &mut out_avx2).expect("avx2 add");
                for i in 0..n {
                    assert!((out_scalar[i] - out_avx2[i]).abs() < 1e-6);
                }
                let dot_avx2 = CppKernelBridge::dot_f32_avx2(&a, &b).expect("avx2 dot");
                assert!((dot_scalar - dot_avx2).abs() < 1e-2);
            }

            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut out_avx512 = vec![0.0f32; n];
                CppKernelBridge::vec_add_f32_avx512(&a, &b, &mut out_avx512).expect("avx512 add");
                for i in 0..n {
                    assert!((out_scalar[i] - out_avx512[i]).abs() < 1e-6);
                }
                let dot_avx512 = CppKernelBridge::dot_f32_avx512(&a, &b).expect("avx512 dot");
                assert!((dot_scalar - dot_avx512).abs() < 1e-2);
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            let mut out_neon = vec![0.0f32; n];
            CppKernelBridge::vec_add_f32_neon(&a, &b, &mut out_neon).expect("neon add");
            for i in 0..n {
                assert!((out_scalar[i] - out_neon[i]).abs() < 1e-6);
            }
            let dot_neon = CppKernelBridge::dot_f32_neon(&a, &b).expect("neon dot");
            assert!((dot_scalar - dot_neon).abs() < 1e-2);
        }
    }

    #[test]
    fn quantized_q8_0_and_q4_0_simd_kernels_match_scalar() {
        let num_blocks = 8usize;
        let x: Vec<f32> = (0..num_blocks * 32)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
            .collect();

        // Build deterministic Q8_0 blocks (34 bytes each: 2B f16(0.25)=0x3400 + 32B i8)
        let mut q8_bytes = Vec::with_capacity(num_blocks * 34);
        for b in 0..num_blocks {
            q8_bytes.extend_from_slice(&0x3400u16.to_le_bytes()); // f16 0.25
            for i in 0..32 {
                q8_bytes.push((((b * 7 + i) % 100) as i8 - 50) as u8);
            }
        }

        // Build deterministic Q4_0 blocks (18 bytes each: 2B f16(0.5)=0x3800 + 16B packed nibbles)
        let mut q4_bytes = Vec::with_capacity(num_blocks * 18);
        for b in 0..num_blocks {
            q4_bytes.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
            for i in 0..16 {
                let lo = ((b + i) % 15) as u8;
                let hi = ((b * 3 + i + 5) % 15) as u8;
                q4_bytes.push(lo | (hi << 4));
            }
        }

        let q8_ref = CppKernelBridge::dot_q8_0_f32_scalar(&q8_bytes, &x).expect("q8 scalar");
        let q4_ref = CppKernelBridge::dot_q4_0_f32_scalar(&q4_bytes, &x).expect("q4 scalar");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let q8_avx2 = CppKernelBridge::dot_q8_0_f32_avx2(&q8_bytes, &x).expect("q8 avx2");
                let q4_avx2 = CppKernelBridge::dot_q4_0_f32_avx2(&q4_bytes, &x).expect("q4 avx2");
                assert!(
                    (q8_ref - q8_avx2).abs() < 1e-2,
                    "q8 avx2={q8_avx2} vs ref={q8_ref}"
                );
                assert!(
                    (q4_ref - q4_avx2).abs() < 1e-2,
                    "q4 avx2={q4_avx2} vs ref={q4_ref}"
                );
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let q8_512 =
                    CppKernelBridge::dot_q8_0_f32_avx512(&q8_bytes, &x).expect("q8 avx512");
                let q4_512 =
                    CppKernelBridge::dot_q4_0_f32_avx512(&q4_bytes, &x).expect("q4 avx512");
                assert!(
                    (q8_ref - q8_512).abs() < 1e-2,
                    "q8 512={q8_512} vs ref={q8_ref}"
                );
                assert!(
                    (q4_ref - q4_512).abs() < 1e-2,
                    "q4 512={q4_512} vs ref={q4_ref}"
                );
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            let q8_neon = CppKernelBridge::dot_q8_0_f32_neon(&q8_bytes, &x).expect("q8 neon");
            let q4_neon = CppKernelBridge::dot_q4_0_f32_neon(&q4_bytes, &x).expect("q4 neon");
            assert!(
                (q8_ref - q8_neon).abs() < 1e-2,
                "q8 neon={q8_neon} vs ref={q8_ref}"
            );
            assert!(
                (q4_ref - q4_neon).abs() < 1e-2,
                "q4 neon={q4_neon} vs ref={q4_ref}"
            );
        }
    }

    #[test]
    fn mismatched_lengths_return_invalid_argument() {
        let a = [1.0f32, 2.0];
        let b = [1.0f32];
        let mut out = [0.0f32; 2];
        assert!(matches!(
            CppKernelBridge::vec_add_f32_scalar(&a, &b, &mut out),
            Err(JxError::InvalidArgument(_))
        ));
        assert!(matches!(
            CppKernelBridge::dot_f32_scalar(&a, &b),
            Err(JxError::InvalidArgument(_))
        ));
    }

    #[test]
    fn layer_norm_softmax_gelu_simd_match_scalar() {
        let n = 259; // non-multiple of 8/16 to exercise scalar tails
        let input: Vec<f32> = (0..n).map(|i| (i as f32 - 130.0) * 0.05).collect();
        let weight: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.1).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.02 - 0.04).collect();

        let mut ln_ref = vec![0.0f32; n];
        CppKernelBridge::layer_norm_f32_scalar(&input, &weight, Some(&bias), &mut ln_ref, 1e-5)
            .expect("scalar layer_norm");
        let mut ln_no_bias = vec![0.0f32; n];
        CppKernelBridge::layer_norm_f32_scalar(&input, &weight, None, &mut ln_no_bias, 1e-5)
            .expect("scalar layer_norm without bias");
        for i in 0..n {
            assert!((ln_ref[i] - ln_no_bias[i] - bias[i]).abs() < 1e-5);
        }

        let mut sm_ref = vec![0.0f32; n];
        CppKernelBridge::softmax_f32_scalar(&input, &mut sm_ref).expect("scalar softmax");
        let sm_sum: f32 = sm_ref.iter().sum();
        assert!((sm_sum - 1.0).abs() < 1e-5, "softmax sum={sm_sum}");

        let mut gelu_ref = vec![0.0f32; n];
        CppKernelBridge::gelu_f32_scalar(&input, &mut gelu_ref).expect("scalar gelu");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut ln_avx2 = vec![0.0f32; n];
                CppKernelBridge::layer_norm_f32_avx2(
                    &input,
                    &weight,
                    Some(&bias),
                    &mut ln_avx2,
                    1e-5,
                )
                .expect("avx2 layer_norm");
                let mut sm_avx2 = vec![0.0f32; n];
                CppKernelBridge::softmax_f32_avx2(&input, &mut sm_avx2).expect("avx2 softmax");
                let mut gelu_avx2 = vec![0.0f32; n];
                CppKernelBridge::gelu_f32_avx2(&input, &mut gelu_avx2).expect("avx2 gelu");
                for i in 0..n {
                    assert!(
                        (ln_ref[i] - ln_avx2[i]).abs() < 2e-4,
                        "layer_norm avx2 mismatch at {i}: {} vs {}",
                        ln_ref[i],
                        ln_avx2[i]
                    );
                    assert!(
                        (sm_ref[i] - sm_avx2[i]).abs() < 2e-6,
                        "softmax avx2 mismatch at {i}: {} vs {}",
                        sm_ref[i],
                        sm_avx2[i]
                    );
                    assert!(
                        (gelu_ref[i] - gelu_avx2[i]).abs() < 2e-5,
                        "gelu avx2 mismatch at {i}: {} vs {}",
                        gelu_ref[i],
                        gelu_avx2[i]
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut ln_512 = vec![0.0f32; n];
                CppKernelBridge::layer_norm_f32_avx512(
                    &input,
                    &weight,
                    Some(&bias),
                    &mut ln_512,
                    1e-5,
                )
                .expect("avx512 layer_norm");
                let mut sm_512 = vec![0.0f32; n];
                CppKernelBridge::softmax_f32_avx512(&input, &mut sm_512).expect("avx512 softmax");
                let mut gelu_512 = vec![0.0f32; n];
                CppKernelBridge::gelu_f32_avx512(&input, &mut gelu_512).expect("avx512 gelu");
                for i in 0..n {
                    assert!(
                        (ln_ref[i] - ln_512[i]).abs() < 2e-4,
                        "layer_norm avx512 mismatch at {i}"
                    );
                    assert!(
                        (sm_ref[i] - sm_512[i]).abs() < 2e-6,
                        "softmax avx512 mismatch at {i}"
                    );
                    assert!(
                        (gelu_ref[i] - gelu_512[i]).abs() < 2e-5,
                        "gelu avx512 mismatch at {i}"
                    );
                }
            }
        }
    }
}
