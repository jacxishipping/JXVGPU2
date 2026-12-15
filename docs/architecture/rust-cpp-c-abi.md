# Rust <-> C++20 C ABI Specification (`jxvgpu_kernels_abi.h`)

## 1. Purpose

Defines the stable, portable C11 ABI boundary between the Rust runtime (`jxvgpu-core` / `jxvgpu-kernels`) and the C++20 native compute kernel library (`jxvgpu_kernels`).

## 2. ABI Stability & Versioning

- Every build embeds `JXVGPU_ABI_MAJOR`, `JXVGPU_ABI_MINOR`, and `JXVGPU_ABI_PATCH`.
- At runtime initialization, `jxvgpu-runtime` calls `jxvgpu_abi_version()` and refuses to initialize if `major` differs or `minor` is lower than required.
- All exported structs are `#[repr(C)]` POD types with explicit fixed-width fields and documented padding.

## 3. Error Handling Contract

C++ exceptions MUST NEVER unwind across `extern "C"`. Every fallible function catches all exceptions at the boundary and returns a `jxvgpu_status_t` (`int32_t`):

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `JXVGPU_STATUS_OK` | Operation succeeded |
| `1` | `JXVGPU_STATUS_INVALID_ARG` | Null pointer, zero stride, or invalid parameter |
| `2` | `JXVGPU_STATUS_UNSUPPORTED_ISA` | Requested ISA tier not supported on current CPU |
| `3` | `JXVGPU_STATUS_MISALIGNED` | Buffer violates required alignment for strict kernel |
| `4` | `JXVGPU_STATUS_OVERFLOW` | Dimension or byte-length integer overflow |
| `5` | `JXVGPU_STATUS_INTERNAL_ERROR` | Unexpected internal failure caught at boundary |

## 4. Memory Ownership & Thread Safety

- **Caller-Owned Buffers**: Rust allocates and frees all device/host buffers. C++ kernels operate strictly on raw pointers + element counts + strides passed by value.
- **No Hidden Global Mutable State**: Kernels are pure reentrant functions operating on caller-provided buffers (safe to invoke concurrently from multiple Rust scheduler worker threads).
- **Aliasing**: Input buffers (`const float*`) and output buffers (`float*`) are non-overlapping unless explicitly documented as in-place safe.

## 5. Phase 1 ABI Surface

```c
typedef int32_t jxvgpu_status_t;

typedef struct jxvgpu_abi_info_t {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t abi_patch;
    uint32_t pointer_size_bytes;
    uint32_t recommended_alignment_bytes;
    const char* compiler_id;
    const char* build_profile;
} jxvgpu_abi_info_t;

void jxvgpu_get_abi_info(jxvgpu_abi_info_t* out_info);

jxvgpu_status_t jxvgpu_kernel_vec_add_f32_scalar(
    const float* a,
    const float* b,
    float* out,
    size_t len
);
```

Future phases extend this header additively (Phase 2: buffer fill/copy & basic matrix ops; Phase 3: ISA-dispatched AVX2/AVX-512/NEON kernels; Phase 4–5: tensor & quantized matmul kernels).
