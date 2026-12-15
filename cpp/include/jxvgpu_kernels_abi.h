#ifndef JXVGPU_KERNELS_ABI_H
#define JXVGPU_KERNELS_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JXVGPU_ABI_MAJOR 0u
#define JXVGPU_ABI_MINOR 5u
#define JXVGPU_ABI_PATCH 0u

#define JXVGPU_RECOMMENDED_ALIGNMENT_BYTES 64u

typedef int32_t jxvgpu_status_t;

enum jxvgpu_status_code {
    JXVGPU_STATUS_OK = 0,
    JXVGPU_STATUS_INVALID_ARG = 1,
    JXVGPU_STATUS_UNSUPPORTED_ISA = 2,
    JXVGPU_STATUS_MISALIGNED = 3,
    JXVGPU_STATUS_OVERFLOW = 4,
    JXVGPU_STATUS_INTERNAL_ERROR = 5
};

typedef struct jxvgpu_abi_info_t {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t abi_patch;
    uint32_t pointer_size_bytes;
    uint32_t recommended_alignment_bytes;
    const char* compiler_id;
    const char* build_profile;
    const char* cxx_standard;
} jxvgpu_abi_info_t;

jxvgpu_status_t jxvgpu_get_abi_info(jxvgpu_abi_info_t* out_info);

/* --- Scalar Portable Kernels --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_scalar(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_scalar(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_scalar(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_scalar(
    const float* input, float* out, size_t len);
/* c_rows points directly to row `row_start` and must hold `(row_end - row_start) * n` floats. */
jxvgpu_status_t jxvgpu_kernel_matmul_f32_scalar_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_scalar(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_scalar(
    const float* input, const float* weight, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_scalar(
    const float* input, const float* weight, const float* bias, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_softmax_f32_scalar(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_gelu_f32_scalar(
    const float* input, float* out, size_t len);

/* --- AVX2 + FMA (+ F16C) Kernels (x86_64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx2(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx2(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_avx2(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_avx2(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx2_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx2(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx2(
    const float* input, const float* weight, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_avx2(
    const float* input, const float* weight, const float* bias, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_softmax_f32_avx2(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_gelu_f32_avx2(
    const float* input, float* out, size_t len);

/* --- AVX-512F (+ F16C) Kernels (x86_64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx512(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx512(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_avx512(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_avx512(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx512_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx512(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx512(
    const float* input, const float* weight, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_avx512(
    const float* input, const float* weight, const float* bias, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_softmax_f32_avx512(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_gelu_f32_avx512(
    const float* input, float* out, size_t len);

/* --- ARM NEON Kernels (aarch64) --- */
jxvgpu_status_t jxvgpu_kernel_vec_add_f32_neon(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_neon(
    const float* a, const float* b, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_dot_f32_neon(
    const float* a, const float* b, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_relu_f32_neon(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_matmul_f32_neon_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n,
    size_t row_start, size_t row_end);
jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_neon(
    const float* input, size_t len, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_neon(
    const float* input, const float* weight, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_neon(
    const float* input, const float* weight, const float* bias, float* out, size_t len, float eps);
jxvgpu_status_t jxvgpu_kernel_softmax_f32_neon(
    const float* input, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_gelu_f32_neon(
    const float* input, float* out, size_t len);

/* --- Quantized Block Dot Products (GGML Q8_0 & Q4_0, 32 weights/block) --- */
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_scalar(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx2(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx512(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_neon(
    const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum);

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_scalar(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx2(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx512(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);
jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_neon(
    const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum);

/* --- Multi-Row Matrix-Vector Kernels (F32, F16, Q8_0, Q4_0) --- */
jxvgpu_status_t jxvgpu_kernel_matvec_f32_scalar(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx2(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx512(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f32_neon(
    const float* w, const float* x, float* out, size_t out_rows, size_t in_cols);

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_scalar(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx2(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx512(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_neon(
    const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols);

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_scalar(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx2(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx512(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_neon(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row);

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_scalar(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx2(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx512(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_neon(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_scalar(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_neon(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_neon(
    const void* w_q6, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_silu_mul_f32_scalar(
    const float* gate, const float* up, float* out, size_t len);
jxvgpu_status_t jxvgpu_kernel_silu_mul_f32_neon(
    const float* gate, const float* up, float* out, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* JXVGPU_KERNELS_ABI_H */
