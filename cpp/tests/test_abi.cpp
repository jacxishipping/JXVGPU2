#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}


#if defined(__aarch64__)
bool all_close(const std::vector<float>& lhs, const std::vector<float>& rhs, float tolerance) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (!(std::fabs(lhs[i] - rhs[i]) <= tolerance)) {
            return false;
        }
    }
    return true;
}
#endif


} // namespace

int main() {
    if (jxvgpu_get_abi_info(nullptr) != JXVGPU_STATUS_INVALID_ARG) {
        return fail("jxvgpu_get_abi_info(nullptr) should return INVALID_ARG");
    }

    jxvgpu_abi_info_t info{};
    if (jxvgpu_get_abi_info(&info) != JXVGPU_STATUS_OK) {
        return fail("jxvgpu_get_abi_info(&info) failed");
    }
    if (info.abi_major != JXVGPU_ABI_MAJOR || info.abi_minor != JXVGPU_ABI_MINOR) {
        return fail("ABI version mismatch");
    }
    if (info.pointer_size_bytes != sizeof(void*)) {
        return fail("Pointer size mismatch");
    }
    if (info.compiler_id == nullptr || std::strlen(info.compiler_id) == 0) {
        return fail("Empty compiler_id");
    }

#if defined(__x86_64__) || defined(_M_X64)
    constexpr size_t N = 259; // non-multiple of 8/16 to test scalar tails
    std::vector<float> a(N), b(N), out_ref(N, 0.0f), out_simd(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(i) * 0.5f - 30.0f;
        b[i] = static_cast<float>(N - i) * 0.25f;
    }

    if (jxvgpu_kernel_vec_add_f32_scalar(a.data(), b.data(), out_ref.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add scalar failed");
    }
    if (jxvgpu_kernel_vec_add_f32_avx2(a.data(), b.data(), out_simd.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add avx2 failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(out_ref[i] - out_simd[i]) > 1e-6f) {
            return fail("vec_add avx2 mismatch vs scalar");
        }
    }

    // Matmul verification (scalar vs avx2)
    constexpr size_t M = 17, K = 23, COL = 19;
    std::vector<float> ma(M * K, 1.5f), mb(K * COL, 2.0f), mc_ref(M * COL, 0.0f), mc_avx2(M * COL, 0.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar failed");
    }
    if (jxvgpu_kernel_matmul_f32_avx2_rows(ma.data(), mb.data(), mc_avx2.data(), M, K, COL, 0, M) != JXVGPU_STATUS_OK) {
        return fail("matmul avx2 failed");
    }
    for (size_t i = 0; i < M * COL; ++i) {
        if (std::fabs(mc_ref[i] - mc_avx2[i]) > 1e-4f || std::fabs(mc_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
            return fail("matmul numerical mismatch");
        }
    }

    // Sub-slice row-partitioned MatMul test (JXV-C01 regression: tightly bounded c_rows with row_start > 0)
    constexpr size_t ROW_START = 5;
    constexpr size_t ROW_END = 13;
    std::vector<float> sub_ref((ROW_END - ROW_START) * COL, -1.0f);
    std::vector<float> sub_avx2((ROW_END - ROW_START) * COL, -1.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(
            ma.data(), mb.data(), sub_ref.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
        return fail("matmul scalar sub-slice failed");
    }
    if (jxvgpu_kernel_matmul_f32_avx2_rows(
            ma.data(), mb.data(), sub_avx2.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK) {
        return fail("matmul avx2 sub-slice failed");
    }
    for (size_t i = 0; i < (ROW_END - ROW_START) * COL; ++i) {
        if (std::fabs(sub_ref[i] - sub_avx2[i]) > 1e-4f || std::fabs(sub_ref[i] - (1.5f * 2.0f * K)) > 1e-4f) {
            return fail("matmul sub-slice numerical mismatch");
        }
    }

    // Reduce sum & RMSNorm verification (scalar vs avx2)
    float sum_ref = 0.0f, sum_avx2 = 0.0f;
    if (jxvgpu_kernel_reduce_sum_f32_scalar(a.data(), N, &sum_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_reduce_sum_f32_avx2(a.data(), N, &sum_avx2) != JXVGPU_STATUS_OK ||
        std::fabs(sum_ref - sum_avx2) > 1e-2f) {
        return fail("reduce_sum avx2 mismatch vs scalar");
    }

    std::vector<float> norm_w(N, 1.25f), norm_ref(N, 0.0f), norm_avx2(N, 0.0f);
    if (jxvgpu_kernel_rms_norm_f32_scalar(a.data(), norm_w.data(), norm_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_rms_norm_f32_avx2(a.data(), norm_w.data(), norm_avx2.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
        return fail("rms_norm failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(norm_ref[i] - norm_avx2[i]) > 1e-5f) {
            return fail("rms_norm avx2 mismatch vs scalar");
        }
    }

    // LayerNorm, Softmax & GELU verification (scalar vs avx2)
    std::vector<float> ln_bias(N), ln_ref(N, 0.0f), ln_avx2(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        ln_bias[i] = static_cast<float>(i % 5) * 0.02f - 0.04f;
    }
    if (jxvgpu_kernel_layer_norm_f32_scalar(a.data(), norm_w.data(), ln_bias.data(), ln_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_layer_norm_f32_avx2(a.data(), norm_w.data(), ln_bias.data(), ln_avx2.data(), N, 1e-5f) != JXVGPU_STATUS_OK) {
        return fail("layer_norm failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(ln_ref[i] - ln_avx2[i]) > 2e-4f) {
            return fail("layer_norm avx2 mismatch vs scalar");
        }
    }

    std::vector<float> sm_ref(N, 0.0f), sm_avx2(N, 0.0f);
    if (jxvgpu_kernel_softmax_f32_scalar(a.data(), sm_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_softmax_f32_avx2(a.data(), sm_avx2.data(), N) != JXVGPU_STATUS_OK) {
        return fail("softmax failed");
    }
    double sm_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(sm_ref[i] - sm_avx2[i]) > 2e-6f) {
            return fail("softmax avx2 mismatch vs scalar");
        }
        sm_sum += static_cast<double>(sm_avx2[i]);
    }
    if (std::fabs(sm_sum - 1.0) > 1e-5) {
        return fail("softmax avx2 does not sum to 1");
    }

    std::vector<float> gelu_ref(N, 0.0f), gelu_avx2(N, 0.0f);
    if (jxvgpu_kernel_gelu_f32_scalar(a.data(), gelu_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_gelu_f32_avx2(a.data(), gelu_avx2.data(), N) != JXVGPU_STATUS_OK) {
        return fail("gelu failed");
    }
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(gelu_ref[i] - gelu_avx2[i]) > 2e-5f) {
            return fail("gelu avx2 mismatch vs scalar");
        }
    }
    // F16 multi-row GEMV verification (scalar vs avx2 F16C)
    constexpr size_t R = 11, C = 37;
    std::vector<uint16_t> w16(R * C, 0x3C00u); // f16(1.0)
    std::vector<float> xv(C, 0.5f), mv_ref(R, 0.0f), mv_avx2(R, 0.0f);
    if (jxvgpu_kernel_matvec_f16_f32_scalar(w16.data(), xv.data(), mv_ref.data(), R, C) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_f16_f32_avx2(w16.data(), xv.data(), mv_avx2.data(), R, C) != JXVGPU_STATUS_OK) {
        return fail("matvec_f16 failed");
    }
    for (size_t r = 0; r < R; ++r) {
        if (std::fabs(mv_ref[r] - mv_avx2[r]) > 1e-4f || std::fabs(mv_ref[r] - (0.5f * C)) > 1e-4f) {
            return fail("matvec_f16 numerical mismatch");
        }
    }

#elif defined(__aarch64__)
    constexpr size_t N = 259; // non-multiple of 4 to exercise scalar tails
    std::vector<float> a(N), b(N), ref(N, 0.0f), simd(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(i) * 0.5f - 30.0f;
        b[i] = static_cast<float>(N - i) * 0.25f;
    }

    if (jxvgpu_kernel_vec_add_f32_scalar(a.data(), b.data(), ref.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add scalar failed");
    }
    if (jxvgpu_kernel_vec_add_f32_neon(a.data(), b.data(), simd.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_add neon failed");
    }
    if (!all_close(ref, simd, 1e-6f)) {
        return fail("vec_add neon mismatch vs scalar");
    }

    std::fill(ref.begin(), ref.end(), 0.0f);
    std::fill(simd.begin(), simd.end(), 0.0f);
    if (jxvgpu_kernel_vec_mul_f32_scalar(a.data(), b.data(), ref.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_mul scalar failed");
    }
    if (jxvgpu_kernel_vec_mul_f32_neon(a.data(), b.data(), simd.data(), N) != JXVGPU_STATUS_OK) {
        return fail("vec_mul neon failed");
    }
    if (!all_close(ref, simd, 1e-6f)) {
        return fail("vec_mul neon mismatch vs scalar");
    }

    float dot_ref = 0.0f, dot_neon = 0.0f;
    if (jxvgpu_kernel_dot_f32_scalar(a.data(), b.data(), N, &dot_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_dot_f32_neon(a.data(), b.data(), N, &dot_neon) != JXVGPU_STATUS_OK ||
        std::fabs(dot_ref - dot_neon) > 1e-2f) {
        return fail("dot neon mismatch vs scalar");
    }

    constexpr float RELU_SENTINEL = -12345.0f;
    std::fill(ref.begin(), ref.end(), RELU_SENTINEL);
    std::fill(simd.begin(), simd.end(), RELU_SENTINEL);
    if (jxvgpu_kernel_relu_f32_scalar(a.data(), ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_relu_f32_neon(a.data(), simd.data(), N) != JXVGPU_STATUS_OK ||
        !all_close(ref, simd, 0.0f)) {
        return fail("relu neon mismatch vs scalar");
    }

    float reduce_ref = 0.0f, reduce_neon = 0.0f;
    if (jxvgpu_kernel_reduce_sum_f32_scalar(a.data(), N, &reduce_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_reduce_sum_f32_neon(a.data(), N, &reduce_neon) != JXVGPU_STATUS_OK ||
        std::fabs(reduce_ref - reduce_neon) > 1e-2f) {
        return fail("reduce_sum neon mismatch vs scalar");
    }

    constexpr size_t M = 17, K = 23, COL = 19;
    std::vector<float> ma(M * K, 1.5f), mb(K * COL, 2.0f);
    std::vector<float> mc_ref(M * COL, 0.0f), mc_neon(M * COL, 0.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(ma.data(), mb.data(), mc_ref.data(), M, K, COL, 0, M) !=
        JXVGPU_STATUS_OK) {
        return fail("matmul scalar failed");
    }
    if (jxvgpu_kernel_matmul_f32_neon_rows(ma.data(), mb.data(), mc_neon.data(), M, K, COL, 0, M) !=
        JXVGPU_STATUS_OK) {
        return fail("matmul neon failed");
    }
    if (!all_close(mc_ref, mc_neon, 1e-4f)) {
        return fail("matmul neon mismatch vs scalar");
    }
    for (float value : mc_ref) {
        if (std::fabs(value - (1.5f * 2.0f * static_cast<float>(K))) > 1e-4f) {
            return fail("matmul scalar reference is incorrect");
        }
    }

    constexpr size_t ROW_START = 5, ROW_END = 13;
    std::vector<float> sub_ref((ROW_END - ROW_START) * COL, -1.0f);
    std::vector<float> sub_neon((ROW_END - ROW_START) * COL, -1.0f);
    if (jxvgpu_kernel_matmul_f32_scalar_rows(
            ma.data(), mb.data(), sub_ref.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matmul_f32_neon_rows(
            ma.data(), mb.data(), sub_neon.data(), M, K, COL, ROW_START, ROW_END) != JXVGPU_STATUS_OK ||
        !all_close(sub_ref, sub_neon, 1e-4f)) {
        return fail("matmul neon sub-slice mismatch vs scalar");
    }

    std::vector<float> norm_w(N, 1.25f), norm_ref(N, 0.0f), norm_neon(N, 0.0f);
    if (jxvgpu_kernel_rms_norm_f32_scalar(a.data(), norm_w.data(), norm_ref.data(), N, 1e-5f) !=
            JXVGPU_STATUS_OK ||
        jxvgpu_kernel_rms_norm_f32_neon(a.data(), norm_w.data(), norm_neon.data(), N, 1e-5f) !=
            JXVGPU_STATUS_OK ||
        !all_close(norm_ref, norm_neon, 1e-5f)) {
        return fail("rms_norm neon mismatch vs scalar");
    }

    std::vector<float> ln_bias(N), ln_ref(N, 0.0f), ln_neon(N, 0.0f), ln_ref_no_bias(N, 0.0f),
        ln_neon_no_bias(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        ln_bias[i] = static_cast<float>(i % 5) * 0.02f - 0.04f;
    }
    if (jxvgpu_kernel_layer_norm_f32_scalar(
            a.data(), norm_w.data(), ln_bias.data(), ln_ref.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_layer_norm_f32_neon(
            a.data(), norm_w.data(), ln_bias.data(), ln_neon.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        !all_close(ln_ref, ln_neon, 2e-4f)) {
        return fail("layer_norm neon mismatch vs scalar");
    }
    if (jxvgpu_kernel_layer_norm_f32_scalar(
            a.data(), norm_w.data(), nullptr, ln_ref_no_bias.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_layer_norm_f32_neon(
            a.data(), norm_w.data(), nullptr, ln_neon_no_bias.data(), N, 1e-5f) != JXVGPU_STATUS_OK ||
        !all_close(ln_ref_no_bias, ln_neon_no_bias, 2e-4f)) {
        return fail("layer_norm neon without bias mismatch vs scalar");
    }

    std::vector<float> sm_ref(N, 0.0f), sm_neon(N, 0.0f);
    if (jxvgpu_kernel_softmax_f32_scalar(a.data(), sm_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_softmax_f32_neon(a.data(), sm_neon.data(), N) != JXVGPU_STATUS_OK ||
        !all_close(sm_ref, sm_neon, 2e-6f)) {
        return fail("softmax neon mismatch vs scalar");
    }
    double sm_sum = 0.0;
    for (float value : sm_neon) {
        sm_sum += static_cast<double>(value);
    }
    if (std::fabs(sm_sum - 1.0) > 1e-5) {
        return fail("softmax neon does not sum to 1");
    }

    std::vector<float> gelu_ref(N, 0.0f), gelu_neon(N, 0.0f);
    if (jxvgpu_kernel_gelu_f32_scalar(a.data(), gelu_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_gelu_f32_neon(a.data(), gelu_neon.data(), N) != JXVGPU_STATUS_OK ||
        !all_close(gelu_ref, gelu_neon, 2e-5f)) {
        return fail("gelu neon mismatch vs scalar");
    }

    constexpr size_t NUM_BLOCKS = 8;
    struct Q8Block {
        uint16_t d_f16;
        int8_t qs[32];
    };
    struct Q4Block {
        uint16_t d_f16;
        uint8_t qs[16];
    };
    static_assert(sizeof(Q8Block) == 34, "Q8_0 block layout must match the ABI");
    static_assert(sizeof(Q4Block) == 18, "Q4_0 block layout must match the ABI");

    std::vector<float> qx(NUM_BLOCKS * 32);
    for (size_t i = 0; i < qx.size(); ++i) {
        qx[i] = (static_cast<float>(i % 29) - 14.0f) * 0.1f;
    }
    std::vector<Q8Block> q8(NUM_BLOCKS);
    std::vector<Q4Block> q4(NUM_BLOCKS);
    for (size_t block = 0; block < NUM_BLOCKS; ++block) {
        q8[block].d_f16 = 0x3400u; // f16(0.25)
        q4[block].d_f16 = 0x3800u; // f16(0.5)
        for (size_t i = 0; i < 32; ++i) {
            q8[block].qs[i] = static_cast<int8_t>(static_cast<int>((block * 7 + i) % 100) - 50);
        }
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((block + i) % 15);
            const uint8_t hi = static_cast<uint8_t>((block * 3 + i + 5) % 15);
            q4[block].qs[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    float q8_ref = 0.0f, q8_neon = 0.0f, q4_ref = 0.0f, q4_neon = 0.0f;
    if (jxvgpu_kernel_dot_q8_0_f32_scalar(q8.data(), qx.data(), NUM_BLOCKS, &q8_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_dot_q8_0_f32_neon(q8.data(), qx.data(), NUM_BLOCKS, &q8_neon) != JXVGPU_STATUS_OK ||
        std::fabs(q8_ref - q8_neon) > 1e-2f) {
        return fail("dot_q8_0 neon mismatch vs scalar");
    }
    if (jxvgpu_kernel_dot_q4_0_f32_scalar(q4.data(), qx.data(), NUM_BLOCKS, &q4_ref) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_dot_q4_0_f32_neon(q4.data(), qx.data(), NUM_BLOCKS, &q4_neon) != JXVGPU_STATUS_OK ||
        std::fabs(q4_ref - q4_neon) > 1e-2f) {
        return fail("dot_q4_0 neon mismatch vs scalar");
    }

    constexpr size_t R = 11, C = 37;
    std::vector<float> mw(R * C), mx(C), mv_ref(R, 0.0f), mv_neon(R, 0.0f);
    for (size_t i = 0; i < mw.size(); ++i) {
        mw[i] = (static_cast<float>(i % 17) - 8.0f) * 0.125f;
    }
    for (size_t i = 0; i < mx.size(); ++i) {
        mx[i] = (static_cast<float>(i % 11) - 5.0f) * 0.2f;
    }
    if (jxvgpu_kernel_matvec_f32_scalar(mw.data(), mx.data(), mv_ref.data(), R, C) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_f32_neon(mw.data(), mx.data(), mv_neon.data(), R, C) != JXVGPU_STATUS_OK ||
        !all_close(mv_ref, mv_neon, 1e-3f)) {
        return fail("matvec_f32 neon mismatch vs scalar");
    }

    std::vector<uint16_t> w16(R * C, 0x3C00u); // f16(1.0)
    std::vector<float> xv(C, 0.5f), mv16_ref(R, 0.0f), mv16_neon(R, 0.0f);
    if (jxvgpu_kernel_matvec_f16_f32_scalar(w16.data(), xv.data(), mv16_ref.data(), R, C) !=
            JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_f16_f32_neon(w16.data(), xv.data(), mv16_neon.data(), R, C) !=
            JXVGPU_STATUS_OK ||
        !all_close(mv16_ref, mv16_neon, 1e-4f)) {
        return fail("matvec_f16 neon mismatch vs scalar");
    }

    constexpr size_t MV_ROWS = 4, BLOCKS_PER_ROW = 3;
    std::vector<Q8Block> mq8(MV_ROWS * BLOCKS_PER_ROW);
    std::vector<Q4Block> mq4(MV_ROWS * BLOCKS_PER_ROW);
    for (size_t block = 0; block < mq8.size(); ++block) {
        mq8[block].d_f16 = 0x3400u;
        mq4[block].d_f16 = 0x3800u;
        for (size_t i = 0; i < 32; ++i) {
            mq8[block].qs[i] = static_cast<int8_t>(static_cast<int>((block * 5 + i) % 80) - 40);
        }
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((block + i) % 15);
            const uint8_t hi = static_cast<uint8_t>((block * 2 + i + 3) % 15);
            mq4[block].qs[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::vector<float> mqx(BLOCKS_PER_ROW * 32);
    for (size_t i = 0; i < mqx.size(); ++i) {
        mqx[i] = (static_cast<float>(i % 13) - 6.0f) * 0.15f;
    }
    std::vector<float> mq8_ref(MV_ROWS, 0.0f), mq8_neon(MV_ROWS, 0.0f);
    std::vector<float> mq4_ref(MV_ROWS, 0.0f), mq4_neon(MV_ROWS, 0.0f);
    if (jxvgpu_kernel_matvec_q8_0_f32_scalar(
            mq8.data(), mqx.data(), mq8_ref.data(), MV_ROWS, BLOCKS_PER_ROW) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_q8_0_f32_neon(
            mq8.data(), mqx.data(), mq8_neon.data(), MV_ROWS, BLOCKS_PER_ROW) != JXVGPU_STATUS_OK ||
        !all_close(mq8_ref, mq8_neon, 1e-2f)) {
        return fail("matvec_q8_0 neon mismatch vs scalar");
    }
    if (jxvgpu_kernel_matvec_q4_0_f32_scalar(
            mq4.data(), mqx.data(), mq4_ref.data(), MV_ROWS, BLOCKS_PER_ROW) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_q4_0_f32_neon(
            mq4.data(), mqx.data(), mq4_neon.data(), MV_ROWS, BLOCKS_PER_ROW) != JXVGPU_STATUS_OK ||
        !all_close(mq4_ref, mq4_neon, 1e-2f)) {
        return fail("matvec_q4_0 neon mismatch vs scalar");
    }

    // Q4_1: unsigned nibbles plus an f16 minimum offset (w = d*q + m).
    struct Q41Block {
        uint16_t d_f16;
        uint16_t m_f16;
        uint8_t qs[16];
    };
    static_assert(sizeof(Q41Block) == 20, "Q4_1 block layout must match the ABI");
    std::vector<Q41Block> mq41(MV_ROWS * BLOCKS_PER_ROW);
    for (size_t block = 0; block < mq41.size(); ++block) {
        mq41[block].d_f16 = 0x3800u; // f16(0.5)
        mq41[block].m_f16 = 0xB000u; // f16(-0.5)
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((block + i) % 15);
            const uint8_t hi = static_cast<uint8_t>((block * 3 + i + 1) % 15);
            mq41[block].qs[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::vector<float> mq41_ref(MV_ROWS, 0.0f), mq41_neon(MV_ROWS, 0.0f);
    if (jxvgpu_kernel_matvec_q4_1_f32_scalar(
            mq41.data(), mqx.data(), mq41_ref.data(), MV_ROWS, BLOCKS_PER_ROW) !=
            JXVGPU_STATUS_OK ||
        jxvgpu_kernel_matvec_q4_1_f32_neon(
            mq41.data(), mqx.data(), mq41_neon.data(), MV_ROWS, BLOCKS_PER_ROW) !=
            JXVGPU_STATUS_OK ||
        !all_close(mq41_ref, mq41_neon, 1e-3f)) {
        return fail("matvec_q4_1 neon mismatch vs scalar");
    }

    // SwiGLU activation.
    std::vector<float> silu_gate(N), silu_up(N), silu_ref(N, 0.0f), silu_neon(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        silu_gate[i] = (static_cast<float>(i % 21) - 10.0f) * 0.3f;
        silu_up[i] = (static_cast<float>(i % 7) - 3.0f) * 0.4f;
    }
    if (jxvgpu_kernel_silu_mul_f32_scalar(
            silu_gate.data(), silu_up.data(), silu_ref.data(), N) != JXVGPU_STATUS_OK ||
        jxvgpu_kernel_silu_mul_f32_neon(
            silu_gate.data(), silu_up.data(), silu_neon.data(), N) != JXVGPU_STATUS_OK ||
        !all_close(silu_ref, silu_neon, 1e-5f)) {
        return fail("silu_mul neon mismatch vs scalar");
    }

#endif
    std::printf(
        "PASS: jxvgpu_abi_tests (ABI %u.%u.%u, compiler=%s, std=%s, profile=%s)\n",
        info.abi_major,
        info.abi_minor,
        info.abi_patch,
        info.compiler_id,
        info.cxx_standard,
        info.build_profile
    );
    return 0;
}
