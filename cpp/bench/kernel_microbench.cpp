// Standalone matvec microbenchmark (no Rust, no model).
//
// Times the Q4_0 SDOT matvec against a pure-streaming reference kernel so a low kernel
// number can be attributed to instruction count or to the access pattern's bandwidth ceiling.
//
// Build (aarch64, from the repo root):
//   cxx-gnu -std=c++20 -O3 -mcpu=generic+dotprod -I cpp/include \
//     cpp/bench/kernel_microbench.cpp cpp/kernels/kernels_dotprod.cpp -o /tmp/kernel_microbench -lpthread
// Run: /tmp/kernel_microbench [rows] [in_cols] [threads]

#include "jxvgpu_kernels_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_dotprod(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
jxvgpu_status_t jxvgpu_kernel_matvec_q4_0_f32_scalar(
    const void* w_q4, const float* x, float* out, size_t out_rows, size_t blocks_per_row);
}

namespace {

struct BlockQ4_0 {
    uint16_t d_f16;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block must be 18 bytes");

uint16_t f32_to_f16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                                ((mant + 0x1000u) >> 13));
}

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// One thread's slice of the streaming reference: touch every weight byte.
float stream_rows(const uint8_t* base, size_t rows, size_t row_bytes) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(base);
    const size_t words = rows * row_bytes / 4;
    uint32_t acc = 0;
    for (size_t i = 0; i < words; ++i) {
        acc += p[i];
    }
    return static_cast<float>(acc);
}

double best_of(int iters, const std::function<void()>& fn) {
    double best = 1e18;
    for (int i = 0; i < iters; ++i) {
        const double t0 = now_s();
        fn();
        best = std::min(best, now_s() - t0);
    }
    return best;
}

void run_threads(size_t threads, size_t rows, const std::function<void(size_t, size_t)>& fn) {
    std::vector<std::thread> workers;
    const size_t chunk = (rows + threads - 1) / threads;
    for (size_t t = 0; t < threads; ++t) {
        const size_t start = std::min(rows, t * chunk);
        const size_t end = std::min(rows, start + chunk);
        if (start < end) workers.emplace_back(fn, start, end);
    }
    for (auto& w : workers) w.join();
}

} // namespace

int main(int argc, char** argv) {
    const size_t rows = argc > 1 ? static_cast<size_t>(std::atoi(argv[1])) : 3072;
    const size_t in_cols = argc > 2 ? static_cast<size_t>(std::atoi(argv[2])) : 3072;
    const size_t max_threads = argc > 3 ? static_cast<size_t>(std::atoi(argv[3])) : 16;
    const size_t blocks = in_cols / 32;

    std::vector<uint8_t> weights(rows * blocks * sizeof(BlockQ4_0));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            BlockQ4_0 blk{};
            blk.d_f16 = f32_to_f16(0.02f);
            for (int i = 0; i < 16; ++i) {
                blk.qs[i] = static_cast<uint8_t>((r * 7 + b * 13 + i) % 256);
            }
            std::memcpy(weights.data() + (r * blocks + b) * sizeof(BlockQ4_0), &blk,
                        sizeof(blk));
        }
    }
    std::vector<float> x(in_cols);
    for (size_t i = 0; i < in_cols; ++i) {
        x[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.37) * 1.5);
    }
    std::vector<float> out(rows, 0.0f);

    // Parity: the SDOT kernel must agree with the scalar reference row by row.
    {
        std::vector<float> ref(rows, 0.0f);
        jxvgpu_kernel_matvec_q4_0_f32_scalar(weights.data(), x.data(), ref.data(), rows, blocks);
        jxvgpu_kernel_matvec_q4_0_f32_dotprod(weights.data(), x.data(), out.data(), rows, blocks);
        double worst = 0.0;
        for (size_t r = 0; r < rows; ++r) {
            const double denom = std::max(1.0, static_cast<double>(std::abs(ref[r])));
            worst = std::max(worst, std::abs(static_cast<double>(ref[r]) - out[r]) / denom);
        }
        std::printf("parity vs FP32 scalar (includes int8 quant error): %.3e\n", worst);
    }

    const double macs = static_cast<double>(rows) * static_cast<double>(in_cols);
    const double weight_bytes = static_cast<double>(weights.size());
    std::printf("shape: %zu x %zu (%.1f MiB weights)\n", rows, in_cols,
                weight_bytes / (1024.0 * 1024.0));
    std::printf("%7s %12s %12s %12s %12s %12s %12s\n", "threads", "kernel ms", "GFLOP/s",
                "kernel GB/s", "stream GB/s", "interleaved", "single-row");

    for (size_t th = 1; th <= max_threads; th *= 2) {
        const double kt = best_of(5, [&] {
            run_threads(th, rows, [&](size_t s, size_t e) {
                jxvgpu_kernel_matvec_q4_0_f32_dotprod(
                    weights.data() + s * blocks * sizeof(BlockQ4_0), x.data(), out.data() + s,
                    e - s, blocks);
            });
        });
        float sink = 0.0f;
        const double st = best_of(5, [&] {
            std::vector<float> partial(th, 0.0f);
            std::vector<std::thread> workers;
            const size_t chunk = (rows + th - 1) / th;
            for (size_t t = 0; t < th; ++t) {
                const size_t s = std::min(rows, t * chunk);
                const size_t e = std::min(rows, s + chunk);
                if (s < e) {
                    workers.emplace_back([&, s, e, t] {
                        partial[t] = stream_rows(weights.data() + s * blocks * sizeof(BlockQ4_0),
                                                 e - s, blocks * sizeof(BlockQ4_0));
                    });
                }
            }
            for (auto& w : workers) w.join();
            for (float v : partial) sink += v;
        });
        // Same kernel, but four-row groups are dealt round-robin across threads instead of
        // contiguous ranges, so concurrent workers touch rows spread over the whole matrix.
        const double it = best_of(5, [&] {
            std::vector<std::thread> workers;
            for (size_t t = 0; t < th; ++t) {
                workers.emplace_back([&, t] {
                    for (size_t g = t; g * 4 + 4 <= rows; g += th) {
                        jxvgpu_kernel_matvec_q4_0_f32_dotprod(
                            weights.data() + g * 4 * blocks * sizeof(BlockQ4_0), x.data(),
                            out.data() + g * 4, 4, blocks);
                    }
                });
            }
            for (auto& w : workers) w.join();
        });
        // Same kernel invoked one row at a time: isolates the value of four-row blocking
        // (fewer weight streams per worker, but no x reuse and no ILP across rows).
        const double st1 = best_of(5, [&] {
            run_threads(th, rows, [&](size_t s, size_t e) {
                for (size_t r = s; r < e; ++r) {
                    jxvgpu_kernel_matvec_q4_0_f32_dotprod(
                        weights.data() + r * blocks * sizeof(BlockQ4_0), x.data(),
                        out.data() + r, 1, blocks);
                }
            });
        });
        std::printf("%7zu %12.3f %12.2f %12.2f %12.2f %12.2f %12.2f\n", th, kt * 1e3,
                    2.0 * macs / kt / 1e9, weight_bytes / kt / 1e9, weight_bytes / st / 1e9,
                    weight_bytes / it / 1e9, weight_bytes / st1 / 1e9);
        if (sink == 12345.0f) std::printf(" ");
    }
    return 0;
}
