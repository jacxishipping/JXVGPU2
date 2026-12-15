#include "jxvgpu_kernels_abi.h"

#include <cstddef>
#include <cstdint>

namespace {

const char* detect_compiler_id() noexcept {
#if defined(__clang__)
    return "clang";
#elif defined(_MSC_VER)
    return "msvc";
#elif defined(__GNUC__)
    return "gcc";
#else
    return "unknown";
#endif
}

const char* detect_build_profile() noexcept {
#if defined(NDEBUG)
    return "release";
#else
    return "debug";
#endif
}

const char* detect_cxx_standard() noexcept {
#if defined(_MSVC_LANG)
    constexpr long lang = _MSVC_LANG;
#else
    constexpr long lang = __cplusplus;
#endif
    if (lang >= 202302L) {
        return "C++23";
    }
    if (lang >= 202002L) {
        return "C++20";
    }
    return "pre-C++20";
}

} // namespace

extern "C" {

jxvgpu_status_t jxvgpu_get_abi_info(jxvgpu_abi_info_t* out_info) {
    if (out_info == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        out_info->abi_major = JXVGPU_ABI_MAJOR;
        out_info->abi_minor = JXVGPU_ABI_MINOR;
        out_info->abi_patch = JXVGPU_ABI_PATCH;
        out_info->pointer_size_bytes = static_cast<uint32_t>(sizeof(void*));
        out_info->recommended_alignment_bytes = JXVGPU_RECOMMENDED_ALIGNMENT_BYTES;
        out_info->compiler_id = detect_compiler_id();
        out_info->build_profile = detect_build_profile();
        out_info->cxx_standard = detect_cxx_standard();
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_scalar(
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
            out[i] = a[i] + b[i];
        }
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

jxvgpu_status_t jxvgpu_kernel_dot_f32_scalar(
    const float* a,
    const float* b,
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
    if (a == nullptr || b == nullptr) {
        return JXVGPU_STATUS_INVALID_ARG;
    }

    try {
        double acc = 0.0;
        for (size_t i = 0; i < len; ++i) {
            acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        *out_sum = static_cast<float>(acc);
        return JXVGPU_STATUS_OK;
    } catch (...) {
        return JXVGPU_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
