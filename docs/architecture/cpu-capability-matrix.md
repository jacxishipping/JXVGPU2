# CPU ISA Capability Matrix & Runtime Dispatch Strategy

## 1. Supported & Planned Instruction Set Matrix

| ISA Tier | Architecture | Vector Width | Key Operations | Runtime Detection Method | Status |
| --- | --- | --- | --- | --- | --- |
| `Scalar` | All | 32-bit / 64-bit | Universal deterministic fallback | Always available | Phase 1 (active) |
| `SSE2` | `x86_64` | 128-bit (4×f32) | Baseline x86_64 vector ops | `is_x86_feature_detected!("sse2")` | Detected Phase 1 / Kernels Phase 3 |
| `SSE4.2` | `x86_64` | 128-bit | Vector blend, CRC32, integer ops | `is_x86_feature_detected!("sse4.2")` | Detected Phase 1 / Kernels Phase 3 |
| `AVX` | `x86_64` | 256-bit (8×f32) | 8-wide FP32 arithmetic | `is_x86_feature_detected!("avx")` | Detected Phase 1 / Kernels Phase 3 |
| `AVX2` | `x86_64` | 256-bit | 8-wide FP32 + 256-bit integer (INT8/INT4) | `is_x86_feature_detected!("avx2")` | Detected Phase 1 / Kernels Phase 3 |
| `FMA` | `x86_64` | 256-bit | Single-rounding `a * b + c` (critical for GEMM) | `is_x86_feature_detected!("fma")` | Detected Phase 1 / Kernels Phase 3 |
| `AVX-512F` | `x86_64` | 512-bit (16×f32) | 16-wide FP32 + masked tails | `is_x86_feature_detected!("avx512f")` | Detected Phase 1 / Kernels Phase 3 |
| `AVX-512BW/DQ/VL` | `x86_64` | 512/256/128-bit | Byte/word quantization + vector length extensions | `is_x86_feature_detected!("avx512bw")` etc. | Detected Phase 1 / Kernels Phase 3 |
| `AVX-512 VNNI` | `x86_64` | 512-bit | Accelerated INT8 dot products (`vpdpbusd`) | `is_x86_feature_detected!("avx512vnni")` | Detected Phase 1 / Kernels Phase 5 |
| `F16C` | `x86_64` | 128/256-bit | Hardware FP16 <-> FP32 conversion | `is_x86_feature_detected!("f16c")` | Detected Phase 1 / Kernels Phase 4 |
| `NEON` | `aarch64` | 128-bit (4×f32) | Baseline ARM64 SIMD + FMA | `is_aarch64_feature_detected!("neon")` | Detected Phase 1 / Kernels Phase 3 |
| `SVE` | `aarch64` | Scalable (128–2048-bit) | Predicated scalable vectors | `is_aarch64_feature_detected!("sve")` | Detected Phase 1 / Kernels Phase 3+ |

## 2. Dispatch Safety Invariants

1. **OS State Verification**: On `x86_64`, CPUID alone is insufficient — the operating system must also enable XSAVE/XGETBV state for YMM (`AVX`) and ZMM (`AVX-512`) registers. Rust's `is_x86_feature_detected!` checks both `CPUID` and `XGETBV`.
2. **Translation Unit Isolation**: C++20 SIMD kernels are compiled in separate `.cpp` files per ISA tier (`kernels_scalar.cpp`, `kernels_avx2.cpp`, `kernels_avx512.cpp`, `kernels_neon.cpp`) so compiler auto-vectorization cannot accidentally leak AVX2/AVX-512 instructions into the portable dispatch entry points.
3. **Frequency Downclocking Awareness**: On certain Intel server CPUs (e.g., Skylake-SP / Cascade Lake-SP such as Xeon Platinum 8259CL), heavy 512-bit AVX-512 instructions can reduce turbo frequency for mixed workloads. Phase 3 dispatch selection MUST benchmark AVX-512 vs AVX2+FMA per operation and workload size rather than assuming wider vectors are always faster.
4. **Explicit Backend Reporting**: Every kernel execution record and device capability report exposes the exact selected ISA backend (e.g. `Avx2Fma`, `Avx512F`, `Scalar`). Silent fallback is prohibited.
