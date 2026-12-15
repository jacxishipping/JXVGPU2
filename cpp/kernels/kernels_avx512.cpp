#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JXVGPU_HAS_X86_AVX512_TU 1
#else
#define JXVGPU_HAS_X86_AVX512_TU 0
#endif

namespace {

#if JXVGPU_HAS_X86_AVX512_TU

inline __m512 exp512_ps(__m512 x) noexcept {
    x = _mm512_min_ps(x, _mm512_set1_ps(88.0f));
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512i ni = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)));
    const __m512 n = _mm512_cvtepi32_ps(ni);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 5040.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 720.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i e = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(e));
}

inline __m512 tanh512_ps(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 e = exp512_ps(_mm512_add_ps(x, x));
    return _mm512_sub_ps(one, _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(one, e)));
}
inline float f16_to_f32_f16c_512(uint16_t half) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(half))));
}

#endif

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
};

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
#pragma pack(pop)

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_avx512(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
        }
        for (; i < len; ++i) {
            out[i] = a[i] + b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_avx512(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
        }
        for (; i < len; ++i) {
            out[i] = a[i] * b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_avx512(
    const float* a,
    const float* b,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (len == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t unroll_end = len & ~static_cast<size_t>(31);
        for (; i < unroll_end; i += 32) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        double total = static_cast<double>(_mm512_reduce_add_ps(acc0));
        for (; i < len; ++i) {
            total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_relu_f32_avx512(
    const float* input,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const __m512 zero = _mm512_setzero_ps();
        size_t i = 0;
        const size_t vec_end = len & ~static_cast<size_t>(15);
        for (; i < vec_end; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_max_ps(_mm512_loadu_ps(input + i), zero));
        }
        for (; i < len; ++i) {
            const float v = input[i];
            out[i] = v > 0.0f ? v : 0.0f;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* Register-blocked 8x32 AVX-512F GEMM with L1-resident B-panel packing (JXV-H04). */
jxvgpu_status_t jxvgpu_kernel_matmul_f32_avx512_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c_rows == nullptr || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        constexpr size_t KC = 128;
        constexpr size_t NR = 32;
        constexpr size_t MR = 8;
        alignas(64) float packed_b[KC * NR];

        const size_t local_rows = row_end - row_start;
        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);

                // Pack B[kk..kk+k_len, jj..jj+j_len] into L1-resident unit-stride panel [k_len, 32]
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        _mm512_store_ps(b_dst, _mm512_loadu_ps(b_src));
                        _mm512_store_ps(b_dst + 16, _mm512_loadu_ps(b_src + 16));
                    } else {
                        std::memcpy(b_dst, b_src, j_len * sizeof(float));
                        std::memset(b_dst + j_len, 0, (NR - j_len) * sizeof(float));
                    }
                }

                size_t i = row_start;
                for (; i + MR <= row_end; i += MR) {
                    const float* a0 = &a[(i + 0) * k + kk];
                    const float* a1 = &a[(i + 1) * k + kk];
                    const float* a2 = &a[(i + 2) * k + kk];
                    const float* a3 = &a[(i + 3) * k + kk];
                    const float* a4 = &a[(i + 4) * k + kk];
                    const float* a5 = &a[(i + 5) * k + kk];
                    const float* a6 = &a[(i + 6) * k + kk];
                    const float* a7 = &a[(i + 7) * k + kk];

                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
                    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
                    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
                    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m512 b0 = _mm512_load_ps(pb);
                        const __m512 b1 = _mm512_load_ps(pb + 16);

                        __m512 va = _mm512_set1_ps(a0[p]);
                        c00 = _mm512_fmadd_ps(va, b0, c00);
                        c01 = _mm512_fmadd_ps(va, b1, c01);

                        va = _mm512_set1_ps(a1[p]);
                        c10 = _mm512_fmadd_ps(va, b0, c10);
                        c11 = _mm512_fmadd_ps(va, b1, c11);

                        va = _mm512_set1_ps(a2[p]);
                        c20 = _mm512_fmadd_ps(va, b0, c20);
                        c21 = _mm512_fmadd_ps(va, b1, c21);

                        va = _mm512_set1_ps(a3[p]);
                        c30 = _mm512_fmadd_ps(va, b0, c30);
                        c31 = _mm512_fmadd_ps(va, b1, c31);

                        va = _mm512_set1_ps(a4[p]);
                        c40 = _mm512_fmadd_ps(va, b0, c40);
                        c41 = _mm512_fmadd_ps(va, b1, c41);

                        va = _mm512_set1_ps(a5[p]);
                        c50 = _mm512_fmadd_ps(va, b0, c50);
                        c51 = _mm512_fmadd_ps(va, b1, c51);

                        va = _mm512_set1_ps(a6[p]);
                        c60 = _mm512_fmadd_ps(va, b0, c60);
                        c61 = _mm512_fmadd_ps(va, b1, c61);

                        va = _mm512_set1_ps(a7[p]);
                        c70 = _mm512_fmadd_ps(va, b0, c70);
                        c71 = _mm512_fmadd_ps(va, b1, c71);
                    }

                    const __m512 accs[MR][2] = {
                        {c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
                        {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}
                    };
                    for (size_t r = 0; r < MR; ++r) {
                        float* cdst = &c_rows[(i - row_start + r) * n + jj];
                        if (full_nr) {
                            _mm512_storeu_ps(cdst, _mm512_add_ps(_mm512_loadu_ps(cdst), accs[r][0]));
                            _mm512_storeu_ps(cdst + 16, _mm512_add_ps(_mm512_loadu_ps(cdst + 16), accs[r][1]));
                        } else {
                            alignas(64) float tmp[NR];
                            _mm512_store_ps(tmp, accs[r][0]);
                            _mm512_store_ps(tmp + 16, accs[r][1]);
                            for (size_t j = 0; j < j_len; ++j) {
                                cdst[j] += tmp[j];
                            }
                        }
                    }
                }

                // Remaining rows (< MR)
                for (; i < row_end; ++i) {
                    const float* a_row = &a[i * k + kk];
                    __m512 c0 = _mm512_setzero_ps();
                    __m512 c1 = _mm512_setzero_ps();
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const __m512 va = _mm512_set1_ps(a_row[p]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(pb), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(pb + 16), c1);
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        _mm512_storeu_ps(cdst, _mm512_add_ps(_mm512_loadu_ps(cdst), c0));
                        _mm512_storeu_ps(cdst + 16, _mm512_add_ps(_mm512_loadu_ps(cdst + 16), c1));
                    } else {
                        alignas(64) float tmp[NR];
                        _mm512_store_ps(tmp, c0);
                        _mm512_store_ps(tmp + 16, c1);
                        for (size_t j = 0; j < j_len; ++j) {
                            cdst[j] += tmp[j];
                        }
                    }
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)c_rows; (void)m; (void)k; (void)n; (void)row_start; (void)row_end;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_avx512(
    const float* input,
    size_t len,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (len == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(input + i));
            acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(input + i + 16));
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        double total = static_cast<double>(_mm512_reduce_add_ps(acc0));
        for (; i < len; ++i) {
            total += static_cast<double>(input[i]);
        }
        *out_sum = static_cast<float>(total);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)len; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_avx512(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || weight == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m512 sq0 = _mm512_setzero_ps();
        __m512 sq1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            const __m512 v0 = _mm512_loadu_ps(input + i);
            const __m512 v1 = _mm512_loadu_ps(input + i + 16);
            sq0 = _mm512_fmadd_ps(v0, v0, sq0);
            sq1 = _mm512_fmadd_ps(v1, v1, sq1);
        }
        sq0 = _mm512_add_ps(sq0, sq1);
        double sum_sq = static_cast<double>(_mm512_reduce_add_ps(sq0));
        for (; i < len; ++i) {
            const double v = static_cast<double>(input[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const __m512 vinv = _mm512_set1_ps(inv_rms);
        i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        for (; i < end16; i += 16) {
            const __m512 vx = _mm512_loadu_ps(input + i);
            const __m512 vw = _mm512_loadu_ps(weight + i);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
        }
        for (; i < len; ++i) {
            out[i] = input[i] * inv_rms * weight[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_avx512(
    const float* input,
    const float* weight,
    const float* bias,
    float* out,
    size_t len,
    float eps
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || weight == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            sum0 = _mm512_add_ps(sum0, _mm512_loadu_ps(input + i));
            sum1 = _mm512_add_ps(sum1, _mm512_loadu_ps(input + i + 16));
        }
        double total = static_cast<double>(_mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)));
        for (; i < len; ++i) {
            total += static_cast<double>(input[i]);
        }
        const float mean = static_cast<float>(total / static_cast<double>(len));
        const __m512 meanv = _mm512_set1_ps(mean);

        __m512 var0 = _mm512_setzero_ps();
        __m512 var1 = _mm512_setzero_ps();
        i = 0;
        for (; i < end32; i += 32) {
            const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(input + i), meanv);
            const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(input + i + 16), meanv);
            var0 = _mm512_fmadd_ps(d0, d0, var0);
            var1 = _mm512_fmadd_ps(d1, d1, var1);
        }
        double var_sum = static_cast<double>(_mm512_reduce_add_ps(_mm512_add_ps(var0, var1)));
        for (; i < len; ++i) {
            const double d = static_cast<double>(input[i]) - static_cast<double>(mean);
            var_sum += d * d;
        }
        const float inv_std =
            1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(len)) + eps);
        const __m512 invv = _mm512_set1_ps(inv_std);

        i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        if (bias != nullptr) {
            for (; i < end16; i += 16) {
                const __m512 vx = _mm512_loadu_ps(input + i);
                const __m512 vw = _mm512_loadu_ps(weight + i);
                const __m512 vb = _mm512_loadu_ps(bias + i);
                const __m512 norm = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(vx, meanv), invv), vw);
                _mm512_storeu_ps(out + i, _mm512_add_ps(norm, vb));
            }
            for (; i < len; ++i) {
                out[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
            }
        } else {
            for (; i < end16; i += 16) {
                const __m512 vx = _mm512_loadu_ps(input + i);
                const __m512 vw = _mm512_loadu_ps(weight + i);
                _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(vx, meanv), invv), vw));
            }
            for (; i < len; ++i) {
                out[i] = (input[i] - mean) * inv_std * weight[i];
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)bias; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_softmax_f32_avx512(
    const float* input,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        __m512 max0 = _mm512_set1_ps(-INFINITY);
        __m512 max1 = _mm512_set1_ps(-INFINITY);
        size_t i = 0;
        const size_t end32 = len & ~static_cast<size_t>(31);
        for (; i < end32; i += 32) {
            max0 = _mm512_max_ps(max0, _mm512_loadu_ps(input + i));
            max1 = _mm512_max_ps(max1, _mm512_loadu_ps(input + i + 16));
        }
        float max_val = _mm512_reduce_max_ps(_mm512_max_ps(max0, max1));
        for (; i < len; ++i) {
            max_val = std::max(max_val, input[i]);
        }
        const __m512 maxv = _mm512_set1_ps(max_val);
        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        i = 0;
        for (; i < end32; i += 32) {
            const __m512 e0 = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(input + i), maxv));
            const __m512 e1 = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(input + i + 16), maxv));
            _mm512_storeu_ps(out + i, e0);
            _mm512_storeu_ps(out + i + 16, e1);
            sum0 = _mm512_add_ps(sum0, e0);
            sum1 = _mm512_add_ps(sum1, e1);
        }
        double total = static_cast<double>(_mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)));
        for (; i < len; ++i) {
            const float e = std::exp(input[i] - max_val);
            out[i] = e;
            total += static_cast<double>(e);
        }
        const __m512 invv = _mm512_set1_ps(static_cast<float>(1.0 / total));
        i = 0;
        for (; i < end32; i += 32) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(out + i), invv));
            _mm512_storeu_ps(out + i + 16, _mm512_mul_ps(_mm512_loadu_ps(out + i + 16), invv));
        }
        const float inv_sum = static_cast<float>(1.0 / total);
        for (; i < len; ++i) {
            out[i] *= inv_sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_gelu_f32_avx512(
    const float* input,
    float* out,
    size_t len
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const __m512 kSqrt2OverPi = _mm512_set1_ps(0.7978845608028654f);
        const __m512 kCoeff = _mm512_set1_ps(0.044715f);
        const __m512 half = _mm512_set1_ps(0.5f);
        const __m512 one = _mm512_set1_ps(1.0f);
        size_t i = 0;
        const size_t end16 = len & ~static_cast<size_t>(15);
        for (; i < end16; i += 16) {
            const __m512 x = _mm512_loadu_ps(input + i);
            const __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
            const __m512 inner = _mm512_mul_ps(kSqrt2OverPi, _mm512_fmadd_ps(kCoeff, x3, x));
            const __m512 y = _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, tanh512_ps(inner)));
            _mm512_storeu_ps(out + i, y);
        }
        for (; i < len; ++i) {
            const float x = input[i];
            const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            out[i] = 0.5f * x * (1.0f + std::tanh(inner));
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_avx512(
    const void* q8_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (num_blocks == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (q8_blocks == nullptr || x == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return jxvgpu_kernel_matvec_q8_0_f32_avx512(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_avx512(
    const void* q4_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_sum == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    if (num_blocks == 0) {
        *out_sum = 0.0f;
        return JXVGPU_STATUS_OK;
    }
    if (q4_blocks == nullptr || x == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    return jxvgpu_kernel_matvec_q4_0_f32_avx512(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_avx512(
    const float* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(15);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const float* w0 = w + (r + 0) * in_cols;
            const float* w1 = w + (r + 1) * in_cols;
            const float* w2 = w + (r + 2) * in_cols;
            const float* w3 = w + (r + 3) * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                const __m512 vx = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), vx, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
            for (; c < in_cols; ++c) {
                const float xv = x[c];
                s0 += w0[c] * xv;
                s1 += w1[c] * xv;
                s2 += w2[c] * xv;
                s3 += w3[c] * xv;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c), _mm512_loadu_ps(x + c), a0);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            for (; c < in_cols; ++c) {
                s0 += wr[c] * x[c];
            }
            out[r] = s0;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 4-row unrolled AVX-512F + F16C FP16 weight GEMV (16 FP16->FP32 per cycle). */
jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_avx512(
    const uint16_t* w_f16,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_f16 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const size_t vec_end = in_cols & ~static_cast<size_t>(15);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const uint16_t* w0 = w_f16 + (r + 0) * in_cols;
            const uint16_t* w1 = w_f16 + (r + 1) * in_cols;
            const uint16_t* w2 = w_f16 + (r + 2) * in_cols;
            const uint16_t* w3 = w_f16 + (r + 3) * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                const __m512 vx = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + c))), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + c))), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + c))), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + c))), vx, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            float s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2);
            float s3 = _mm512_reduce_add_ps(a3);
            for (; c < in_cols; ++c) {
                const float xv = x[c];
                s0 += f16_to_f32_f16c_512(w0[c]) * xv;
                s1 += f16_to_f32_f16c_512(w1[c]) * xv;
                s2 += f16_to_f32_f16c_512(w2[c]) * xv;
                s3 += f16_to_f32_f16c_512(w3[c]) * xv;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            __m512 a0 = _mm512_setzero_ps();
            size_t c = 0;
            for (; c < vec_end; c += 16) {
                a0 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c))),
                    _mm512_loadu_ps(x + c),
                    a0);
            }
            float s0 = _mm512_reduce_add_ps(a0);
            for (; c < in_cols; ++c) {
                s0 += f16_to_f32_f16c_512(wr[c]) * x[c];
            }
            out[r] = s0;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_f16; (void)x; (void)out; (void)out_rows; (void)in_cols;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 4-row unrolled AVX-512F + F16C Q8_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_avx512(
    const void* w_q8,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q8 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ8_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ8_0* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ8_0* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ8_0* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);

                auto accum_row = [&](const RawBlockQ8_0& blk, __m512& acc) {
                    const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
                    const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));
                    __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), x_lo);
                    t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), x_hi, t);
                    acc = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(blk.d_f16)), acc);
                };

                accum_row(r0[b], acc0);
                accum_row(r1[b], acc1);
                accum_row(r2[b], acc2);
                accum_row(r3[b], acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ8_0* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
                __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), _mm512_loadu_ps(xb));
                t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), _mm512_loadu_ps(xb + 16), t);
                acc0 = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q8; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/* 4-row unrolled AVX-512F + F16C Q4_0 GEMV. */
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_avx512(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
#if JXVGPU_HAS_X86_AVX512_TU
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q4 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const __m128i mask_lo = _mm_set1_epi8(0x0f);
        const __m128i eight = _mm_set1_epi8(8);

        size_t r = 0;
        for (; r + 4 <= out_rows; r += 4) {
            const RawBlockQ4_0* r0 = base + (r + 0) * blocks_per_row;
            const RawBlockQ4_0* r1 = base + (r + 1) * blocks_per_row;
            const RawBlockQ4_0* r2 = base + (r + 2) * blocks_per_row;
            const RawBlockQ4_0* r3 = base + (r + 3) * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                const __m512 x_lo = _mm512_loadu_ps(xb);
                const __m512 x_hi = _mm512_loadu_ps(xb + 16);

                auto accum_row = [&](const RawBlockQ4_0& blk, __m512& acc) {
                    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
                    const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
                    const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);
                    __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), x_lo);
                    t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), x_hi, t);
                    acc = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(blk.d_f16)), acc);
                };

                accum_row(r0[b], acc0);
                accum_row(r1[b], acc1);
                accum_row(r2[b], acc2);
                accum_row(r3[b], acc3);
            }
            out[r + 0] = _mm512_reduce_add_ps(acc0);
            out[r + 1] = _mm512_reduce_add_ps(acc1);
            out[r + 2] = _mm512_reduce_add_ps(acc2);
            out[r + 3] = _mm512_reduce_add_ps(acc3);
        }
        for (; r < out_rows; ++r) {
            const RawBlockQ4_0* r0 = base + r * blocks_per_row;
            __m512 acc0 = _mm512_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float* xb = x + b * 32;
                const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs));
                const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight);
                const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight);
                __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), _mm512_loadu_ps(xb));
                t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), _mm512_loadu_ps(xb + 16), t);
                acc0 = _mm512_fmadd_ps(t, _mm512_set1_ps(f16_to_f32_f16c_512(r0[b].d_f16)), acc0);
            }
            out[r] = _mm512_reduce_add_ps(acc0);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
