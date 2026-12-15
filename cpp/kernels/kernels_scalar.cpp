#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

inline float f16_bits_to_f32(uint16_t half) noexcept {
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

struct RawBlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
#pragma pack(pop)

inline float dot_q8_row_scalar(const RawBlockQ8_0* blocks, const float* x, size_t num_blocks) noexcept {
    double total = 0.0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float d = f16_bits_to_f32(blocks[b].d_f16);
        const float* xb = x + b * 32;
        float block_acc = 0.0f;
        for (size_t i = 0; i < 32; ++i) {
            block_acc += static_cast<float>(blocks[b].qs[i]) * xb[i];
        }
        total += static_cast<double>(block_acc) * static_cast<double>(d);
    }
    return static_cast<float>(total);
}

inline float dot_q4_row_scalar(const RawBlockQ4_0* blocks, const float* x, size_t num_blocks) noexcept {
    double total = 0.0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float d = f16_bits_to_f32(blocks[b].d_f16);
        const float* xb = x + b * 32;
        float block_acc = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t byte = blocks[b].qs[i];
            const int32_t q0 = static_cast<int32_t>(byte & 0x0fu) - 8;
            const int32_t q1 = static_cast<int32_t>((byte >> 4) & 0x0fu) - 8;
            block_acc += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
        }
        total += static_cast<double>(block_acc) * static_cast<double>(d);
    }
    return static_cast<float>(total);
}

struct RawBlockQ4_1 {
    uint16_t d_f16;
    uint16_t m_f16;
    uint8_t qs[16];
};
static_assert(sizeof(RawBlockQ4_1) == 20, "Q4_1 block must be 20 bytes");

inline float dot_q4_1_row_scalar(const RawBlockQ4_1* blocks, const float* x, size_t num_blocks) noexcept {
    double total = 0.0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float d = f16_bits_to_f32(blocks[b].d_f16);
        const float m = f16_bits_to_f32(blocks[b].m_f16);
        const float* xb = x + b * 32;
        float qx = 0.0f;
        float sx = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t byte = blocks[b].qs[i];
            const float q0 = static_cast<float>(byte & 0x0fu);
            const float q1 = static_cast<float>((byte >> 4) & 0x0fu);
            qx += q0 * xb[i] + q1 * xb[i + 16];
            sx += xb[i] + xb[i + 16];
        }
        total += static_cast<double>(d) * static_cast<double>(qx) +
                 static_cast<double>(m) * static_cast<double>(sx);
    }
    return static_cast<float>(total);
}

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_kernel_vec_mul_f32_scalar(
    const float* a,
    const float* b,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        for (size_t i = 0; i < len; ++i) {
            out[i] = a[i] * b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_relu_f32_scalar(
    const float* input,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        for (size_t i = 0; i < len; ++i) {
            const float v = input[i];
            out[i] = v > 0.0f ? v : 0.0f;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matmul_f32_scalar_rows(
    const float* a,
    const float* b,
    float* c_rows,
    size_t m,
    size_t k,
    size_t n,
    size_t row_start,
    size_t row_end
) {
    if (m == 0 || k == 0 || n == 0 || row_start >= row_end) {
        return JXVGPU_STATUS_OK;
    }
    if (a == nullptr || b == nullptr || c_rows == nullptr || row_end > m) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        constexpr size_t TILE_K = 64;
        constexpr size_t TILE_N = 64;
        const size_t local_rows = row_end - row_start;

        std::memset(c_rows, 0, local_rows * n * sizeof(float));

        for (size_t kk = 0; kk < k; kk += TILE_K) {
            const size_t k_lim = std::min(kk + TILE_K, k);
            for (size_t jj = 0; jj < n; jj += TILE_N) {
                const size_t j_lim = std::min(jj + TILE_N, n);
                for (size_t i = row_start; i < row_end; ++i) {
                    float* c_row = &c_rows[(i - row_start) * n];
                    const float* a_row = &a[i * k];
                    for (size_t p = kk; p < k_lim; ++p) {
                        const float a_ip = a_row[p];
                        const float* b_row = &b[p * n];
                        for (size_t j = jj; j < j_lim; ++j) {
                            c_row[j] += a_ip * b_row[j];
                        }
                    }
                }
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_reduce_sum_f32_scalar(
    const float* input,
    size_t len,
    float* out_sum
) {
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
        double acc = 0.0;
        for (size_t i = 0; i < len; ++i) {
            acc += static_cast<double>(input[i]);
        }
        *out_sum = static_cast<float>(acc);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_rms_norm_f32_scalar(
    const float* input,
    const float* weight,
    float* out,
    size_t len,
    float eps
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || weight == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        double sum_sq = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double v = static_cast<double>(input[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(len)) + eps);
        for (size_t i = 0; i < len; ++i) {
            out[i] = input[i] * inv_rms * weight[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_layer_norm_f32_scalar(
    const float* input,
    const float* weight,
    const float* bias,
    float* out,
    size_t len,
    float eps
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || weight == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        double sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            sum += static_cast<double>(input[i]);
        }
        const float mean = static_cast<float>(sum / static_cast<double>(len));
        double var_sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double d = static_cast<double>(input[i]) - static_cast<double>(mean);
            var_sum += d * d;
        }
        const float inv_std =
            1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(len)) + eps);
        if (bias != nullptr) {
            for (size_t i = 0; i < len; ++i) {
                out[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
            }
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = (input[i] - mean) * inv_std * weight[i];
            }
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_softmax_f32_scalar(
    const float* input,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        float max_val = input[0];
        for (size_t i = 1; i < len; ++i) {
            max_val = std::max(max_val, input[i]);
        }
        double sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const float e = std::exp(input[i] - max_val);
            out[i] = e;
            sum += static_cast<double>(e);
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (size_t i = 0; i < len; ++i) {
            out[i] *= inv_sum;
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_gelu_f32_scalar(
    const float* input,
    float* out,
    size_t len
) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (input == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        for (size_t i = 0; i < len; ++i) {
            const float x = input[i];
            const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
            out[i] = 0.5f * x * (1.0f + std::tanh(inner));
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}
jxvgpu_status_t jxvgpu_kernel_dot_q8_0_f32_scalar(
    const void* q8_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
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
    try {
        *out_sum = dot_q8_row_scalar(static_cast<const RawBlockQ8_0*>(q8_blocks), x, num_blocks);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_dot_q4_0_f32_scalar(
    const void* q4_blocks,
    const float* x,
    size_t num_blocks,
    float* out_sum
) {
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
    try {
        *out_sum = dot_q4_row_scalar(static_cast<const RawBlockQ4_0*>(q4_blocks), x, num_blocks);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_f32_scalar(
    const float* w,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const float* wr = w + r * in_cols;
            double acc = 0.0;
            for (size_t c = 0; c < in_cols; ++c) {
                acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_f16_f32_scalar(
    const uint16_t* w_f16,
    const float* x,
    float* out,
    size_t out_rows,
    size_t in_cols
) {
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_f16 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        for (size_t r = 0; r < out_rows; ++r) {
            const uint16_t* wr = w_f16 + r * in_cols;
            double acc = 0.0;
            for (size_t c = 0; c < in_cols; ++c) {
                acc += static_cast<double>(f16_bits_to_f32(wr[c])) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(acc);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q8_0_f32_scalar(
    const void* w_q8,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q8 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ8_0*>(w_q8);
        for (size_t r = 0; r < out_rows; ++r) {
            out[r] = dot_q8_row_scalar(base + r * blocks_per_row, x, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_scalar(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q4 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_0*>(w_q4);
        for (size_t r = 0; r < out_rows; ++r) {
            out[r] = dot_q4_row_scalar(base + r * blocks_per_row, x, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_matvec_q4_1_f32_scalar(
    const void* w_q4,
    const float* x,
    float* out,
    size_t out_rows,
    size_t blocks_per_row
) {
    if (out_rows == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (w_q4 == nullptr || x == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    try {
        const auto* base = static_cast<const RawBlockQ4_1*>(w_q4);
        for (size_t r = 0; r < out_rows; ++r) {
            out[r] = dot_q4_1_row_scalar(base + r * blocks_per_row, x, blocks_per_row);
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}


jxvgpu_status_t jxvgpu_kernel_silu_mul_f32_scalar(
    const float* gate, const float* up, float* out, size_t len) {
    if (len == 0) {
        return JXVGPU_STATUS_OK;
    }
    if (gate == nullptr || up == nullptr || out == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }
    for (size_t i = 0; i < len; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
    return JXVGPU_STATUS_OK;
}

} // extern "C"
