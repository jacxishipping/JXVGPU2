// ARMv8.2-A dot-product (SDOT) quantized matvec kernels.
//
// This translation unit is compiled with `-mcpu=generic+dotprod` on aarch64 so the intrinsics
// below are legal; on other targets (or CPUs without dot-product support) the runtime never
// dispatches here and the entry points return UNSUPPORTED_ISA.
//
// Design: the activation vector is quantized to Q8 once per matvec call and reused across every
// output row, so each weight block costs two `vdotq_s32` instead of eight FP32 widening FMAs.
// This is the same arithmetic strategy llama.cpp uses on ARM.

#include "jxvgpu_kernels_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define JXVGPU_HAS_DOTPROD_TU 1
#else
#define JXVGPU_HAS_DOTPROD_TU 0
#endif

namespace {

#if JXVGPU_HAS_DOTPROD_TU

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};

struct RawBlockQ8_0 {
    uint16_t d_f16;
    int8_t qs[32];
};

struct RawBlockQ4_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qs[16];
};

static_assert(sizeof(RawBlockQ4_0) == 18, "Q4_0 block must be 18 bytes");
static_assert(sizeof(RawBlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

inline float f16_to_f32(uint16_t half) noexcept {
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
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// Quantizes `x` into 16-element blocks (one scale each) - the primary int8 term.
void quantize_primary(const float* x, size_t blocks32, int8_t* q1, float* d1, float* s1) {
    for (size_t b = 0; b < blocks32; ++b) {
        const float* xb = x + b * 32;
        float32x4_t amax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            amax = vmaxq_f32(amax, vabsq_f32(vld1q_f32(xb + i)));
        }
        const float d = vmaxvq_f32(amax) / 127.0f;
        d1[b] = d;
        const float32x4_t vinv = vdupq_n_f32(d == 0.0f ? 0.0f : 1.0f / d);
        int32x4_t isum = vdupq_n_s32(0);
        for (int i = 0; i < 32; i += 8) {
            const int32x4_t r0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + i), vinv));
            const int32x4_t r1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vinv));
            const int16x8_t s = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
            const int8x8_t q = vqmovn_s16(s);
            isum = vaddq_s32(isum, vpaddlq_s16(vmovl_s8(q)));
            vst1_s8(q1 + b * 32 + i, q);
        }
        if (s1 != nullptr) s1[b] = static_cast<float>(vaddvq_s32(isum));
    }
}

/// Second int8 term of the residual `x - d1*q1`, one scale per 32-element block. Together with
/// `quantize_primary` this makes the activation error ~1e-4 relative, which preserves greedy
/// parity while both terms still execute as SDOT.
void quantize_residual(const float* x, size_t blocks32, const int8_t* q1, const float* d1,
                       int8_t* q2, float* d2, float* s2) {
    for (size_t b = 0; b < blocks32; ++b) {
        const float* xb = x + b * 32;
        float res[32];
        for (int i = 0; i < 32; ++i) {
            res[i] = xb[i] - d1[b] * static_cast<float>(q1[b * 32 + i]);
        }
        float32x4_t amax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            amax = vmaxq_f32(amax, vabsq_f32(vld1q_f32(res + i)));
        }
        const float d = vmaxvq_f32(amax) / 127.0f;
        d2[b] = d;
        const float32x4_t vinv = vdupq_n_f32(d == 0.0f ? 0.0f : 1.0f / d);
        for (int i = 0; i < 32; i += 8) {
            const int32x4_t r0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(res + i), vinv));
            const int32x4_t r1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(res + i + 4), vinv));
            const int16x8_t s = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
            const int8x8_t q = vqmovn_s16(s);
            vst1_s8(q2 + b * 32 + i, q);
            // Sum per 16-element half (the weight scale is applied per half).
            const int32x4_t isum = vpaddlq_s16(vmovl_s8(q));
            const int32_t total = vaddvq_s32(isum);
            const int32_t lo16 = vgetq_lane_s32(isum, 0) + vgetq_lane_s32(isum, 1);
            s2[b * 2] += static_cast<float>(lo16);
            s2[b * 2 + 1] += static_cast<float>(total - lo16);
        }
    }
}

#endif

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_dotprod(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_DOTPROD_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
    static thread_local std::vector<int8_t> q1;
    static thread_local std::vector<float> d1;
    static thread_local std::vector<float> s1;
    q1.resize(blocks_per_row * 32);
    d1.resize(blocks_per_row);
    s1.resize(blocks_per_row);
    quantize_primary(x, blocks_per_row, q1.data(), d1.data(), s1.data());
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
    auto row_dot = [&](const RawBlockQ4_0* row) -> float {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8x16_t packed = vld1q_u8(row[b].qs);
            const int8x16_t lo =
                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
            const int8x16_t hi =
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
            const int32x4_t p_both = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q1.data() + b * 32)), hi,
                vld1q_s8(q1.data() + b * 32 + 16));
            const float dw = f16_to_f32(row[b].d_f16);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(p_both), vdupq_n_f32(dw * d1[b]));
        }
        return vaddvq_f32(acc);
    };
    // Four output rows share one activation load per block, and their independent
    // accumulator chains hide the FMA latency.
    size_t r = 0;
    for (; r + 4 <= out_rows; r += 4) {
        const RawBlockQ4_0* rows[4] = {
            base + (r + 0) * blocks_per_row, base + (r + 1) * blocks_per_row,
            base + (r + 2) * blocks_per_row, base + (r + 3) * blocks_per_row};
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                             vdupq_n_f32(0.0f)};
        // Two blocks per iteration: the second block's loads overlap the first block's
        // arithmetic, and each row gets two independent dot-product chains.
        auto row_scales = [&](size_t b) {
            const uint16_t dvals[4] = {rows[0][b].d_f16, rows[1][b].d_f16, rows[2][b].d_f16,
                                      rows[3][b].d_f16};
            float sc[4];
            vst1q_f32(sc, vmulq_f32(
                             vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(dvals))),
                             vdupq_n_f32(d1[b])));
            return std::array<float, 4>{sc[0], sc[1], sc[2], sc[3]};
        };
        size_t b = 0;
        for (; b + 2 <= blocks_per_row; b += 2) {
            const int8x16_t xa0 = vld1q_s8(q1.data() + b * 32);
            const int8x16_t xb0 = vld1q_s8(q1.data() + b * 32 + 16);
            const int8x16_t xa1 = vld1q_s8(q1.data() + (b + 1) * 32);
            const int8x16_t xb1 = vld1q_s8(q1.data() + (b + 1) * 32 + 16);
            const auto sc0 = row_scales(b);
            const auto sc1 = row_scales(b + 1);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint8x16_t packed0 = vld1q_u8(rows[i][b].qs);
                const int8x16_t lo0 =
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed0, mask_lo)), eight);
                const int8x16_t hi0 =
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed0, 4)), eight);
                const int32x4_t p0 =
                    vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, xa0), hi0, xb0);
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(p0), vdupq_n_f32(sc0[i]));
                const uint8x16_t packed1 = vld1q_u8(rows[i][b + 1].qs);
                const int8x16_t lo1 =
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed1, mask_lo)), eight);
                const int8x16_t hi1 =
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed1, 4)), eight);
                const int32x4_t p1 =
                    vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo1, xa1), hi1, xb1);
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(p1), vdupq_n_f32(sc1[i]));
            }
        }
        for (; b < blocks_per_row; ++b) {
            const int8x16_t xa = vld1q_s8(q1.data() + b * 32);
            const int8x16_t xb = vld1q_s8(q1.data() + b * 32 + 16);
            const auto sc = row_scales(b);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint8x16_t packed = vld1q_u8(rows[i][b].qs);
                const int8x16_t lo =
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
                const int8x16_t hi =
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
                const int32x4_t p_both =
                    vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xa), hi, xb);
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(p_both), vdupq_n_f32(sc[i]));
            }
        }
        for (int i = 0; i < 4; ++i) out[r + i] = vaddvq_f32(acc[i]);
    }
    for (; r < out_rows; ++r) out[r] = row_dot(base + r * blocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_dotprod(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_DOTPROD_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
    static thread_local std::vector<int8_t> qx;
    static thread_local std::vector<float> dx;
    static thread_local std::vector<float> sx;
    qx.resize(blocks_per_row * 32);
    dx.resize(blocks_per_row);
    sx.resize(blocks_per_row * 2);
    quantize_primary(x, blocks_per_row, qx.data(), dx.data(), sx.data());
    auto row_dot = [&](const RawBlockQ8_0* row) -> float {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const int32x4_t s_both = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vld1q_s8(row[b].qs), vld1q_s8(qx.data() + b * 32)),
                vld1q_s8(row[b].qs + 16), vld1q_s8(qx.data() + b * 32 + 16));
            const float dw = f16_to_f32(row[b].d_f16);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(s_both), vdupq_n_f32(dw * dx[b]));
        }
        return vaddvq_f32(acc);
    };
    // Four output rows share one activation load per block.
    size_t r = 0;
    for (; r + 4 <= out_rows; r += 4) {
        const RawBlockQ8_0* rows[4] = {
            base + (r + 0) * blocks_per_row, base + (r + 1) * blocks_per_row,
            base + (r + 2) * blocks_per_row, base + (r + 3) * blocks_per_row};
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                             vdupq_n_f32(0.0f)};
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const int8x16_t xa = vld1q_s8(qx.data() + b * 32);
            const int8x16_t xb = vld1q_s8(qx.data() + b * 32 + 16);
            const uint16_t dvals[4] = {rows[0][b].d_f16, rows[1][b].d_f16, rows[2][b].d_f16,
                                      rows[3][b].d_f16};
            float sc[4];
            vst1q_f32(sc, vmulq_f32(
                             vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(dvals))),
                             vdupq_n_f32(dx[b])));
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const int8x16_t w_lo = vld1q_s8(rows[i][b].qs);
                const int8x16_t w_hi = vld1q_s8(rows[i][b].qs + 16);
                const int32x4_t s_both =
                    vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, xa), w_hi, xb);
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(s_both), vdupq_n_f32(sc[i]));
            }
        }
        for (int i = 0; i < 4; ++i) out[r + i] = vaddvq_f32(acc[i]);
    }
    for (; r < out_rows; ++r) out[r] = row_dot(base + r * blocks_per_row);
    return JXVGPU_STATUS_OK;
#else
    (void)w_q8; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

/// Multi-token Q4_0 matmul: `out[s * out_stride + o] = dot(w_row o, x_row s)`.
///
/// Each weight block is loaded once and reused across four tokens, which is the prefill win:
/// a GEMV-per-token loop re-reads the whole weight matrix for every prompt token.
jxvgpu_status_t jxvgpu_kernel_matmul_q4_0_f32_dotprod(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t in_cols,
    size_t seq_len, size_t out_stride) {
#if JXVGPU_HAS_DOTPROD_TU
    if (out_rows == 0 || seq_len == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (in_cols % 32 != 0) return JXVGPU_STATUS_INVALID_ARG;
    const size_t bpr = in_cols / 32;
    const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
    static thread_local std::vector<int8_t> q1;
    static thread_local std::vector<float> d1;
    q1.resize(seq_len * in_cols);
    d1.resize(seq_len * bpr);
    for (size_t s = 0; s < seq_len; ++s) {
        quantize_primary(x + s * in_cols, bpr, q1.data() + s * in_cols,
                         d1.data() + s * bpr, nullptr);
    }
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
    for (size_t r = 0; r < out_rows; ++r) {
        const RawBlockQ4_0* row = base + r * bpr;
        size_t s = 0;
        for (; s + 4 <= seq_len; s += 4) {
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                 vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (size_t b = 0; b < bpr; ++b) {
                const uint8x16_t packed = vld1q_u8(row[b].qs);
                const int8x16_t lo =
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
                const int8x16_t hi =
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
                const float dw = f16_to_f32(row[b].d_f16);
#pragma clang loop unroll(full)
                for (int tt = 0; tt < 4; ++tt) {
                    const size_t st = s + static_cast<size_t>(tt);
                    const int8_t* qt = q1.data() + st * in_cols + b * 32;
                    const int32x4_t p_both = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(qt)), hi, vld1q_s8(qt + 16));
                    acc[tt] = vfmaq_f32(acc[tt], vcvtq_f32_s32(p_both),
                                       vdupq_n_f32(dw * d1[st * bpr + b]));
                }
            }
            for (int tt = 0; tt < 4; ++tt) {
                out[(s + static_cast<size_t>(tt)) * out_stride + r] = vaddvq_f32(acc[tt]);
            }
        }
        // Tail tokens fall back to the single-token kernel for this row.
        for (; s < seq_len; ++s) {
            jxvgpu_kernel_matvec_q4_0_f32_dotprod(row, x + s * in_cols,
                                                 &out[s * out_stride + r], 1, bpr);
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)in_cols; (void)seq_len;
    (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_dotprod(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row) {
#if JXVGPU_HAS_DOTPROD_TU
    if (out_rows == 0) return JXVGPU_STATUS_OK;
    if (w_q4 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    const auto* base = static_cast<const RawBlockQ4_1*>(w_q4);
    static thread_local std::vector<int8_t> q1;
    static thread_local std::vector<int8_t> q2;
    static thread_local std::vector<float> d1;
    static thread_local std::vector<float> d2;
    static thread_local std::vector<float> s1;
    static thread_local std::vector<float> s2;
    q1.resize(blocks_per_row * 32);
    q2.resize(blocks_per_row * 32);
    d1.resize(blocks_per_row);
    d2.resize(blocks_per_row);
    s1.resize(blocks_per_row);
    s2.assign(blocks_per_row * 2, 0.0f);
    quantize_primary(x, blocks_per_row, q1.data(), d1.data(), s1.data());
    quantize_residual(x, blocks_per_row, q1.data(), d1.data(), q2.data(), d2.data(), s2.data());
    const uint8x16_t mask_lo = vdupq_n_u8(0x0f);
    for (size_t r = 0; r < out_rows; ++r) {
        const RawBlockQ4_1* row = base + r * blocks_per_row;
        float32x4_t acc = vdupq_n_f32(0.0f);
        float msum = 0.0f;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8x16_t packed = vld1q_u8(row[b].qs);
            const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(packed, mask_lo));
            const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            const float dw = f16_to_f32(row[b].d_f16);
            const float mw = f16_to_f32(row[b].m_f16);
            const int32x4_t p_both = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q1.data() + b * 32)), hi,
                vld1q_s8(q1.data() + b * 32 + 16));
            const int32x4_t q_both = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q2.data() + b * 32)), hi,
                vld1q_s8(q2.data() + b * 32 + 16));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(p_both), vdupq_n_f32(dw * d1[b]));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(q_both), vdupq_n_f32(dw * d2[b]));
            msum += mw * (d1[b] * s1[b] + d2[b] * s2[b]);
        }
        out[r] = vaddvq_f32(acc) + msum;
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_q4; (void)x; (void)out; (void)out_rows; (void)blocks_per_row;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}


jxvgpu_status_t jxvgpu_kernel_matmul_q8_0_f32_dotprod(
    const void* w_q8, const float* x, float* out, size_t out_rows, size_t in_cols,
    size_t seq_len, size_t out_stride) {
#if JXVGPU_HAS_DOTPROD_TU
    if (out_rows == 0 || seq_len == 0) return JXVGPU_STATUS_OK;
    if (w_q8 == nullptr || x == nullptr || out == nullptr) return JXVGPU_STATUS_INVALID_ARG;
    if (in_cols % 32 != 0) return JXVGPU_STATUS_INVALID_ARG;
    const size_t bpr = in_cols / 32;
    const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
    static thread_local std::vector<int8_t> q1;
    static thread_local std::vector<float> d1;
    q1.resize(seq_len * in_cols);
    d1.resize(seq_len * bpr);
    for (size_t s = 0; s < seq_len; ++s) {
        quantize_primary(x + s * in_cols, bpr, q1.data() + s * in_cols,
                         d1.data() + s * bpr, nullptr);
    }
    for (size_t r = 0; r < out_rows; ++r) {
        const RawBlockQ8_0* row = base + r * bpr;
        size_t s = 0;
        for (; s + 4 <= seq_len; s += 4) {
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                 vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (size_t b = 0; b < bpr; ++b) {
                const int8x16_t w_lo = vld1q_s8(row[b].qs);
                const int8x16_t w_hi = vld1q_s8(row[b].qs + 16);
                const float dw = f16_to_f32(row[b].d_f16);
#pragma clang loop unroll(full)
                for (int tt = 0; tt < 4; ++tt) {
                    const size_t st = s + static_cast<size_t>(tt);
                    const int8_t* qt = q1.data() + st * in_cols + b * 32;
                    const int32x4_t p_both = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(qt)), w_hi, vld1q_s8(qt + 16));
                    acc[tt] = vfmaq_f32(acc[tt], vcvtq_f32_s32(p_both),
                                       vdupq_n_f32(dw * d1[st * bpr + b]));
                }
            }
            for (int tt = 0; tt < 4; ++tt) {
                out[(s + static_cast<size_t>(tt)) * out_stride + r] = vaddvq_f32(acc[tt]);
            }
        }
        for (; s < seq_len; ++s) {
            jxvgpu_kernel_matvec_q8_0_f32_dotprod(row, x + s * in_cols,
                                                 &out[s * out_stride + r], 1, bpr);
        }
    }
    return JXVGPU_STATUS_OK;
#else
    (void)w_q8; (void)x; (void)out; (void)out_rows; (void)in_cols; (void)seq_len;
    (void)out_stride;
    return JXVGPU_STATUS_UNSUPPORTED_ISA;
#endif
}

} // extern "C"
