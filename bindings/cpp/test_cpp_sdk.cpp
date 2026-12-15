#include "jxvgpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    const auto ver = jxvgpu_sdk_version();
    if (ver.major != 0 || ver.minor != 1) {
        std::fprintf(stderr, "FAIL: unexpected SDK version %u.%u.%u\n", ver.major, ver.minor, ver.patch);
        return 1;
    }

    const std::string host_json = jxvgpu::Device::discover_host_json();
    if (host_json.find("System RAM (Host)") == std::string::npos) {
        std::fprintf(stderr, "FAIL: host JSON missing honest System RAM backing\n");
        return 1;
    }

    auto device = jxvgpu::Device::create_cpu(4, 64ULL * 1024ULL * 1024ULL);
    const auto info = device.info();
    if (info.is_physical_gpu != 0 || info.cuda_compatible != 0 || info.max_threads != 4) {
        std::fprintf(stderr, "FAIL: unexpected device info\n");
        return 1;
    }

    constexpr size_t N = 128;
    auto a = device.allocate(N * sizeof(float));
    auto b = device.allocate(N * sizeof(float));
    auto out = device.allocate(N * sizeof(float));

    std::vector<float> va(N), vb(N);
    for (size_t i = 0; i < N; ++i) {
        va[i] = static_cast<float>(i);
        vb[i] = static_cast<float>(i * 2);
    }
    a.write_f32(va);
    b.write_f32(vb);

    auto queue = device.create_command_queue();
    queue.vec_add_f32(a, b, out, N);
    queue.synchronize();

    const auto res = out.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(res[i] - static_cast<float>(i * 3)) > 1e-5f) {
            std::fprintf(stderr, "FAIL: vec_add mismatch at %zu\n", i);
            return 1;
        }
    }

    auto neg = device.allocate(N * sizeof(float));
    auto prod = device.allocate(N * sizeof(float));
    auto act = device.allocate(N * sizeof(float));
    std::vector<float> vneg(N);
    for (size_t i = 0; i < N; ++i) {
        vneg[i] = static_cast<float>(i) - 64.0f;
    }
    neg.write_f32(vneg);
    queue.vec_mul_f32(neg, b, prod, N);
    // The queue executes tasks concurrently; dependent kernels need a barrier.
    queue.synchronize();
    queue.relu_f32(prod, act, N);
    queue.synchronize();

    const auto act_res = act.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        const float expected = std::max(vneg[i] * vb[i], 0.0f);
        if (std::fabs(act_res[i] - expected) > 1e-5f) {
            std::fprintf(stderr, "FAIL: vec_mul/relu mismatch at %zu\n", i);
            return 1;
        }
    }
    auto scalar = device.allocate(sizeof(float));
    auto sm = device.allocate(N * sizeof(float));
    auto gelu = device.allocate(N * sizeof(float));
    auto ln = device.allocate(N * sizeof(float));
    auto rms = device.allocate(N * sizeof(float));
    auto weight = device.allocate(N * sizeof(float));
    auto bias = device.allocate(N * sizeof(float));
    weight.write_f32(std::vector<float>(N, 1.0f));
    bias.write_f32(std::vector<float>(N, 0.0f));

    queue.dot_f32(a, b, scalar, N);
    queue.softmax_f32(a, sm, N);
    queue.gelu_f32(a, gelu, N);
    queue.layer_norm_f32(a, weight, bias, ln, N);
    queue.rms_norm_f32(a, weight, rms, N);
    queue.synchronize();

    double expected_dot = 0.0;
    for (size_t i = 0; i < N; ++i) {
        expected_dot += static_cast<double>(va[i]) * static_cast<double>(vb[i]);
    }
    const float dot = scalar.read_f32(1)[0];
    if (std::fabs(static_cast<double>(dot) - expected_dot) > 1e-3 * std::fabs(expected_dot)) {
        std::fprintf(stderr, "FAIL: dot mismatch got %.6f want %.6f\n", dot, expected_dot);
        return 1;
    }

    const auto softmax = sm.read_f32(N);
    double softmax_sum = 0.0;
    for (float v : softmax) {
        if (v <= 0.0f) {
            std::fprintf(stderr, "FAIL: softmax produced non-positive value\n");
            return 1;
        }
        softmax_sum += v;
    }
    if (std::fabs(softmax_sum - 1.0) > 1e-4) {
        std::fprintf(stderr, "FAIL: softmax sum %.6f\n", softmax_sum);
        return 1;
    }

    const auto gelu_res = gelu.read_f32(N);
    constexpr float sqrt_2_over_pi = 0.7978845608f;
    for (size_t i = 0; i < N; ++i) {
        const float x = va[i];
        const float inner = sqrt_2_over_pi * (x + 0.044715f * x * x * x);
        const float expected = 0.5f * x * (1.0f + std::tanh(inner));
        if (std::fabs(gelu_res[i] - expected) > 1e-4f * (1.0f + std::fabs(expected))) {
            std::fprintf(stderr, "FAIL: gelu mismatch at %zu\n", i);
            return 1;
        }
    }

    double mean = 0.0;
    for (float v : va) {
        mean += v;
    }
    mean /= static_cast<double>(N);
    double var = 0.0;
    for (float v : va) {
        const double d = static_cast<double>(v) - mean;
        var += d * d;
    }
    var /= static_cast<double>(N);
    const double inv_std = 1.0 / std::sqrt(var + 1e-5);
    const auto ln_res = ln.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        const double expected = (static_cast<double>(va[i]) - mean) * inv_std;
        if (std::fabs(static_cast<double>(ln_res[i]) - expected) > 1e-4) {
            std::fprintf(stderr, "FAIL: layer_norm mismatch at %zu\n", i);
            return 1;
        }
    }

    double mean_sq = 0.0;
    for (float v : va) {
        mean_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    mean_sq /= static_cast<double>(N);
    const double inv_rms = 1.0 / std::sqrt(mean_sq + 1e-5);
    const auto rms_res = rms.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        const double expected = static_cast<double>(va[i]) * inv_rms;
        if (std::fabs(static_cast<double>(rms_res[i]) - expected) > 1e-4) {
            std::fprintf(stderr, "FAIL: rms_norm mismatch at %zu\n", i);
            return 1;
        }
    }

    // Tensor object handles
    auto ta = device.create_tensor_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto tb = device.create_tensor_f32({2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
    if (ta.numel() != 4 || ta.shape() != std::vector<size_t>({2, 2})) {
        std::fprintf(stderr, "FAIL: tensor shape/numel\n");
        return 1;
    }
    if (std::fabs(ta.sum_all() - 10.0f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: tensor sum_all\n");
        return 1;
    }
    auto tprod = ta.matmul(tb);
    const auto tprod_res = tprod.read_f32();
    const std::vector<float> tprod_expected = {19.0f, 22.0f, 43.0f, 50.0f};
    for (size_t i = 0; i < tprod_expected.size(); ++i) {
        if (std::fabs(tprod_res[i] - tprod_expected[i]) > 1e-4f) {
            std::fprintf(stderr, "FAIL: tensor matmul at %zu\n", i);
            return 1;
        }
    }
    auto tsm = ta.softmax_last_dim();
    const auto tsm_res = tsm.read_f32();
    if (std::fabs(tsm_res[0] + tsm_res[1] - 1.0f) > 1e-5f ||
        std::fabs(tsm_res[2] + tsm_res[3] - 1.0f) > 1e-5f) {
        std::fprintf(stderr, "FAIL: tensor softmax rows\n");
        return 1;
    }

    // Inference error path: a missing model must throw with a diagnostic message.
    bool infer_threw = false;
    try {
        (void)jxvgpu::infer_gguf("/nonexistent/model.gguf", "hi", 1);
    } catch (const std::runtime_error&) {
        infer_threw = true;
    }
    if (!infer_threw) {
        std::fprintf(stderr, "FAIL: infer_gguf on a missing model must throw\n");
        return 1;
    }

    std::printf("PASS: cpp_sdk_tests (C++20 RAII SDK over jxvgpu_api C ABI v%u.%u.%u)\n", ver.major, ver.minor, ver.patch);
    return 0;
}
