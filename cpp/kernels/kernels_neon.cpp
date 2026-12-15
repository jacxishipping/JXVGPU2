#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define JXVGPU_HAS_ARM_NEON_TU 1
#else
#define JXVGPU_HAS_ARM_NEON_TU 0
#endif

namespace {

#if JXVGPU_HAS_ARM_NEON_TU

inline float32x4_t expq_f32(float32x4_t x) noexcept {
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    const float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmaq_f32(x, vnegq_f32(fx), vdupq_n_f32(0.693145751953125f));
    r = vfmaq_f32(r, vnegq_f32(fx), vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t n = vcvtnq_s32_f32(fx);
    const int32x4_t e = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

inline float32x4_t tanhq_f32(float32x4_t x) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t e = expq_f32(vaddq_f32(x, x));
    return vsubq_f32(one, vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(one, e)));
}
inline float f16_bits_to_f32_neon(uint16_t half) noexcept {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((half >> 10) & 0x1fu);
    const uint32_t mant = static_cast<uint32_t>(half & 0x03ffu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

#pragma pack(push, 1)
struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
};

struct RawBlockQ4_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qs[16];
};

struct RawBlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d_f16;
};
static_assert(sizeof(RawBlockQ6K) == 210, "Q6_K block must be 210 bytes");

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
#pragma pack(pop)

#endif

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] + b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_neon(const float* a, const float* b, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        }
        for (; i < len; ++i) out[i] = a[i] * b[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)a; (void)b; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_neon(const float* a, const float* b, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (a == nullptr || b == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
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

jxvgpu_status_t jxvgpu_kernel_relu_f32_neon(const float* input, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmaxq_f32(vld1q_f32(input + i), zero));
        }
        for (; i < len; ++i) out[i] = input[i] > 0.0f ? input[i] : 0.0f;
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_neon_rows(
    const float* a, const float* b, float* c_rows,
    size_t m, size_t k, size_t n, size_t row_start, size_t row_end
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) return JXVGPU_STATUS_OK;
    if (a == nullptr || b == nullptr || c_rows == nullptr || row_end > m) return JXVGPU_STATUS_INVALID_ARG;
    try {
        constexpr size_t KC = 128;
        constexpr size_t NR = 8;
        alignas(64) float packed_b[KC * NR];
        std::memset(c_rows, 0, (row_end - row_start) * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += KC) {
            const size_t k_len = std::min(KC, k - kk);
            for (size_t jj = 0; jj < n; jj += NR) {
                const size_t j_len = std::min(NR, n - jj);
                const bool full_nr = (j_len == NR);
                for (size_t p = 0; p < k_len; ++p) {
                    const float* b_src = &b[(kk + p) * n + jj];
                    float* b_dst = &packed_b[p * NR];
                    if (full_nr) {
                        vst1q_f32(b_dst, vld1q_f32(b_src));
                        vst1q_f32(b_dst + 4, vld1q_f32(b_src + 4));
                    } else {
                        std::memcpy(b_dst, b_src, j_len * sizeof(float));
                        std::memset(b_dst + j_len, 0, (NR - j_len) * sizeof(float));
                    }
                }
                for (size_t i = row_start; i < row_end; ++i) {
                    const float* a_row = &a[i * k + kk];
                    float32x4_t c0 = vdupq_n_f32(0.0f);
                    float32x4_t c1 = vdupq_n_f32(0.0f);
                    for (size_t p = 0; p < k_len; ++p) {
                        const float* pb = &packed_b[p * NR];
                        const float32x4_t va = vdupq_n_f32(a_row[p]);
                        c0 = vfmaq_f32(c0, va, vld1q_f32(pb));
                        c1 = vfmaq_f32(c1, va, vld1q_f32(pb + 4));
                    }
                    float* cdst = &c_rows[(i - row_start) * n + jj];
                    if (full_nr) {
                        vst1q_f32(cdst, vaddq_f32(vld1q_f32(cdst), c0));
                        vst1q_f32(cdst + 4, vaddq_f32(vld1q_f32(cdst + 4), c1));
                    } else {
                        alignas(16) float tmp[NR];
                        vst1q_f32(tmp, c0);
                        vst1q_f32(tmp + 4, c1);
                        for (size_t j = 0; j < j_len; ++j) cdst[j] += tmp[j];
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

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_neon(const float* input, size_t len, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (len == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    if (input == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end8 = len & ~static_cast<size_t>(7);
        for (; i < end8; i += 8) {
            acc0 = vaddq_f32(acc0, vld1q_f32(input + i));
            acc1 = vaddq_f32(acc1, vld1q_f32(input + i + 4));
        }
        double total = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
        for (; i < len; ++i) total += static_cast<double>(input[i]);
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

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_neon(
    const float* input, const float* weight, float* out, size_t len, float eps
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || weight == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t sq = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            const float32x4_t v = vld1q_f32(input + i);
            sq = vfmaq_f32(sq, v, v);
        }
        double sum_sq = static_cast<double>(vaddvq_f32(sq));
        for (; i < len; ++i) sum_sq += static_cast<double>(input[i]) * static_cast<double>(input[i]);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        const float32x4_t vinv = vdupq_n_f32(inv_rms);
        i = 0;
        for (; i < end4; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(input + i), vinv), vld1q_f32(weight + i)));
        }
        for (; i < len; ++i) out[i] = input[i] * inv_rms * weight[i];
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)weight; (void)out; (void)len; (void)eps;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_neon(
    const float* input,
    const float* weight,
    const float* bias,
    float* out,
    size_t len,
    float eps
) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || weight == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t sum = vdupq_n_f32(0.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) sum = vaddq_f32(sum, vld1q_f32(input + i));
        double total = static_cast<double>(vaddvq_f32(sum));
        for (; i < len; ++i) total += static_cast<double>(input[i]);
        const float mean = static_cast<float>(total / static_cast<double>(len));
        const float32x4_t meanv = vdupq_n_f32(mean);

        float32x4_t var = vdupq_n_f32(0.0f);
        i = 0;
        for (; i < end4; i += 4) {
            const float32x4_t d = vsubq_f32(vld1q_f32(input + i), meanv);
            var = vfmaq_f32(var, d, d);
        }
        double var_sum = static_cast<double>(vaddvq_f32(var));
        for (; i < len; ++i) {
            const double d = static_cast<double>(input[i]) - static_cast<double>(mean);
            var_sum += d * d;
        }
        const float inv_std =
            1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(len)) + eps);
        const float32x4_t invv = vdupq_n_f32(inv_std);

        i = 0;
        if (bias != nullptr) {
            for (; i < end4; i += 4) {
                const float32x4_t norm =
                    vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(input + i), meanv), invv), vld1q_f32(weight + i));
                vst1q_f32(out + i, vaddq_f32(norm, vld1q_f32(bias + i)));
            }
            for (; i < len; ++i) out[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
        } else {
            for (; i < end4; i += 4) {
                vst1q_f32(out + i,
                    vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(input + i), meanv), invv), vld1q_f32(weight + i)));
            }
            for (; i < len; ++i) out[i] = (input[i] - mean) * inv_std * weight[i];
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

jxvgpu_status_t jxvgpu_kernel_softmax_f32_neon(const float* input, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        float32x4_t maxv4 = vdupq_n_f32(-INFINITY);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) maxv4 = vmaxq_f32(maxv4, vld1q_f32(input + i));
        float max_val = vmaxvq_f32(maxv4);
        for (; i < len; ++i) max_val = std::max(max_val, input[i]);
        const float32x4_t maxv = vdupq_n_f32(max_val);
        float32x4_t sumv = vdupq_n_f32(0.0f);
        i = 0;
        for (; i < end4; i += 4) {
            const float32x4_t e = expq_f32(vsubq_f32(vld1q_f32(input + i), maxv));
            vst1q_f32(out + i, e);
            sumv = vaddq_f32(sumv, e);
        }
        double total = static_cast<double>(vaddvq_f32(sumv));
        for (; i < len; ++i) {
            const float e = std::exp(input[i] - max_val);
            out[i] = e;
            total += static_cast<double>(e);
        }
        const float inv_sum = static_cast<float>(1.0 / total);
        const float32x4_t invv = vdupq_n_f32(inv_sum);
        i = 0;
        for (; i < end4; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), invv));
        for (; i < len; ++i) out[i] *= inv_sum;
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)input; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_gelu_f32_neon(const float* input, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (input == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t kSqrt2OverPi = vdupq_n_f32(0.7978845608028654f);
        const float32x4_t kCoeff = vdupq_n_f32(0.044715f);
        const float32x4_t half = vdupq_n_f32(0.5f);
        const float32x4_t one = vdupq_n_f32(1.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            const float32x4_t x = vld1q_f32(input + i);
            const float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
            const float32x4_t inner = vmulq_f32(kSqrt2OverPi, vfmaq_f32(x, kCoeff, x3));
            const float32x4_t y = vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, tanhq_f32(inner)));
            vst1q_f32(out + i, y);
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
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_neon(const void* q8_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q8_0_f32_neon(q8_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q8_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_neon(const void* q4_blocks, const float* x, size_t num_blocks, float* out_sum) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_sum == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (num_blocks == 0) { *out_sum = 0.0f; return JXVGPU_STATUS_OK; }
    return jxvgpu_kernel_matvec_q4_0_f32_neon(q4_blocks, x, out_sum, 1, num_blocks);
#else
    (void)q4_blocks; (void)x; (void)num_blocks; (void)out_sum;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_neon(const float* w, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const size_t end4 = in_cols & ~static_cast<size_t>(3);
        for (size_t r = 0; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            float32x4_t acc = vdupq_n_f32(0.0f);
            size_t c = 0;
            for (; c < end4; c += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + c), vld1q_f32(x + c));
            float s = vaddvq_f32(acc);
            for (; c < in_cols; ++c) s += wr[c] * x[c];
            out[r] = s;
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

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_neon(const uint16_t* w_f16, const float* x, float* out, size_t out_rows, size_t in_cols) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_f16 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        // Four output rows per activation load: the LM head is the largest single tensor, and
        // x is shared by every row, so loading it once per group removes most of its traffic.
        size_t r = 0;
        const size_t end8 = in_cols & ~static_cast<size_t>(7);
        for (; r + 4 <= out_rows; r += 4) {
            const uint16_t* rows[4] = {w_f16 + (r + 0) * in_cols, w_f16 + (r + 1) * in_cols,
                                      w_f16 + (r + 2) * in_cols, w_f16 + (r + 3) * in_cols};
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                 vdupq_n_f32(0.0f)};
            size_t c = 0;
            for (; c < end8; c += 8) {
                const float32x4_t x0 = vld1q_f32(x + c);
                const float32x4_t x1 = vld1q_f32(x + c + 4);
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    acc[i] = vfmaq_f32(acc[i], vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(rows[i] + c))), x0);
                    acc[i] = vfmaq_f32(acc[i], vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(rows[i] + c + 4))), x1);
                }
            }
            for (int i = 0; i < 4; ++i) {
                float s = vaddvq_f32(acc[i]);
                for (size_t c2 = c; c2 < in_cols; ++c2) s += f16_bits_to_f32_neon(rows[i][c2]) * x[c2];
                out[r + i] = s;
            }
        }
        for (; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            size_t c = 0;
            for (; c < end8; c += 4) {
                acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + c))), vld1q_f32(x + c));
            }
            float s = vaddvq_f32(acc0);
            for (; c < in_cols; ++c) s += f16_bits_to_f32_neon(wr[c]) * x[c];
            out[r] = s;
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

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_neon(const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ8_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                for (size_t g = 0; g < 32; g += 8) {
                    const int8x8_t q8 = vld1_s8(row[b].qs + g);
                    const int16x8_t q16 = vmovl_s8(q8);
                    const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                    const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                    b_acc = vfmaq_f32(b_acc, f0, vld1q_f32(xb + g));
                    b_acc = vfmaq_f32(b_acc, f1, vld1q_f32(xb + g + 4));
                }
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_neon(const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        const int8x16_t eight = vdupq_n_s8(8);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_0* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float32x4_t vd = vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16));
                const float* xb = x + b * 32;
                const uint8x16_t packed = vld1q_u8(row[b].qs);
                const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
                const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
                const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
                const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
                const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24));
                b_acc = vfmaq_f32(b_acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28));
                acc = vfmaq_f32(acc, b_acc, vd);
            }
            out[r] = vaddvq_f32(acc);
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

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_neon(const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ4_1* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const uint8x16_t packed = vld1q_u8(row[b].qs);
                const uint8x16_t lo = vandq_u8(packed, mask_lo);
                const uint8x16_t hi = vshrq_n_u8(packed, 4);
                const float* xb = x + b * 32;
                float32x4_t b_acc = vdupq_n_f32(0.0f);
                float32x4_t xsum = vdupq_n_f32(0.0f);
                for (int g = 0; g < 2; ++g) {
                    const uint8x16_t w = g == 0 ? lo : hi;
                    const uint16x8_t wl = vmovl_u8(vget_low_u8(w));
                    const uint16x8_t wh = vmovl_u8(vget_high_u8(w));
                    const float* xp = xb + g * 16;
                    const float32x4_t x0 = vld1q_f32(xp);
                    const float32x4_t x1 = vld1q_f32(xp + 4);
                    const float32x4_t x2 = vld1q_f32(xp + 8);
                    const float32x4_t x3 = vld1q_f32(xp + 12);
                    xsum = vaddq_f32(xsum, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
                    b_acc = vfmaq_f32(b_acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(wl))), x0);
                    b_acc = vfmaq_f32(b_acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(wl))), x1);
                    b_acc = vfmaq_f32(b_acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(wh))), x2);
                    b_acc = vfmaq_f32(b_acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(wh))), x3);
                }
                acc = vfmaq_f32(acc, b_acc, vdupq_n_f32(f16_bits_to_f32_neon(row[b].d_f16)));
                acc = vfmaq_f32(acc, xsum, vdupq_n_f32(f16_bits_to_f32_neon(row[b].m_f16)));
            }
            out[r] = vaddvq_f32(acc);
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


#if JXVGPU_HAS_ARM_NEON_TU
// Q6_K unpacking: 6-bit value = low nibble of ql | ((2 bits of qh) << 4), biased by -32.
inline int8x16_t q6_unpack(uint8x16_t ql, uint8x16_t qh, int qh_shift, bool high_nibble) noexcept {
    const uint8x16_t nib = high_nibble ? vshrq_n_u8(ql, 4) : vandq_u8(ql, vdupq_n_u8(0x0f));
    // Variable shift: `vshrq_n_u8` only accepts a compile-time immediate.
    const uint8x16_t shifted = vshlq_u8(qh, vdupq_n_s8(static_cast<int8_t>(-qh_shift)));
    const uint8x16_t hi = vandq_u8(shifted, vdupq_n_u8(3));
    return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(nib, vshlq_n_u8(hi, 4))), vdupq_n_s8(32));
}

inline void q6_fma(float32x4_t& acc, int8x16_t q, const float* xp, float scale) noexcept {
    const int16x8_t lo = vmovl_s8(vget_low_s8(q));
    const int16x8_t hi = vmovl_s8(vget_high_s8(q));
    const float32x4_t s = vdupq_n_f32(scale);
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vmulq_f32(s, vld1q_f32(xp)));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vmulq_f32(s, vld1q_f32(xp + 4)));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vmulq_f32(s, vld1q_f32(xp + 8)));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vmulq_f32(s, vld1q_f32(xp + 12)));
}
#endif // JXVGPU_HAS_ARM_NEON_TU

jxvgpu_status_t jxvgpu_kernel_matvec_q6_k_f32_neon(const void* w_q6, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q6 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const auto* base = static_cast<const RawBlockQ6K*>(w_q6);
        for (size_t r = 0; r < out_rows; ++r) {
            const RawBlockQ6K* row = base + r * blocks_per_row;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const uint8_t* ql = row[b].ql;
                const uint8_t* qh = row[b].qh;
                const int8_t* sc = row[b].scales;
                const float d = f16_bits_to_f32_neon(row[b].d_f16);
                const float* xb = x + b * 256;
                for (int half = 0; half < 2; ++half) {
                    const int y = half * 128;
                    const int qlo = half * 64;
                    const int qho = half * 32;
                    const int sco = half * 8;
                    for (int g = 0; g < 2; ++g) {
                        const int l = g * 16;
                        const uint8x16_t ql0 = vld1q_u8(ql + qlo + l);
                        const uint8x16_t ql1 = vld1q_u8(ql + qlo + l + 32);
                        const uint8x16_t qh0 = vld1q_u8(qh + qho + l);
                        q6_fma(acc, q6_unpack(ql0, qh0, 0, false), xb + y + l,
                               d * static_cast<float>(sc[sco + g]));
                        q6_fma(acc, q6_unpack(ql1, qh0, 2, false), xb + y + l + 32,
                               d * static_cast<float>(sc[sco + g + 2]));
                        q6_fma(acc, q6_unpack(ql0, qh0, 4, true), xb + y + l + 64,
                               d * static_cast<float>(sc[sco + g + 4]));
                        q6_fma(acc, q6_unpack(ql1, qh0, 6, true), xb + y + l + 96,
                               d * static_cast<float>(sc[sco + g + 6]));
                    }
                }
            }
            out[r] = vaddvq_f32(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)w_q6; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}


jxvgpu_status_t jxvgpu_kernel_silu_mul_f32_neon(const float* gate, const float* up, float* out, size_t len) {
#if JXVGPU_HAS_ARM_NEON_TU
    if (len == 0) return JXVGPU_STATUS_OK;
    if (gate == nullptr || up == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    try {
        const float32x4_t one = vdupq_n_f32(1.0f);
        size_t i = 0;
        const size_t end4 = len & ~static_cast<size_t>(3);
        for (; i < end4; i += 4) {
            const float32x4_t g = vld1q_f32(gate + i);
            const float32x4_t s = vdivq_f32(g, vaddq_f32(one, expq_f32(vnegq_f32(g))));
            vst1q_f32(out + i, vmulq_f32(s, vld1q_f32(up + i)));
        }
        for (; i < len; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
#else
    (void)gate; (void)up; (void)out; (void)len;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
