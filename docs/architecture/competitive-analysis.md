# Competitive Technology & Math Library Evaluation

## 1. Purpose

Per Section 4 & Section 13 of the engineering specification, JX-VGPU must evaluate established high-performance CPU compute implementations before writing custom replacements, and benchmark against them under identical hardware and workload conditions.

## 2. Linear Algebra & Tensor Backends

| Library | Strengths | Trade-offs / Constraints | Role in JX-VGPU |
| --- | --- | --- | --- |
| **OpenBLAS** | Mature, battle-tested DGEMM/SGEMM across x86_64 and ARM64 | External native build complexity on Windows MSVC; internal threading can conflict with external pools | Phase 3/4 benchmark baseline & optional feature-gated BLAS backend (`blas-openblas`) |
| **BLIS** | Clean micro-kernel architecture (GotoBLAS2 lineage), fine-grained thread control | Smaller Windows MSVC ecosystem than Linux | Reference architecture for cache-blocked GEMM micro-kernels + benchmark baseline |
| **oneDNN** | JIT-compiled x86_64/aarch64 kernels (AVX2, AVX-512, AMX, BF16, INT8) for deep learning ops | Large C++ dependency footprint; Intel-centric tuning | Phase 4/5 benchmark baseline & optional feature-gated backend (`backend-onednn`) |
| **Eigen** | Header-only C++ expression templates, portable SIMD | Harder to control thread scheduling cleanly at runtime level; slower than tuned BLAS on large GEMM | Reference for numerical correctness verification |
| **Custom C++20 SIMD Kernels** | Zero hidden thread pools, exact control over virtual device quotas, cancellation, custom quantized layouts (`INT4`/`INT8`), clean C ABI | Requires careful micro-kernel tuning and rigorous benchmarking | Default portable backend + quantized/fused AI kernels |

## 3. AI Inference & Model Formats

| Project | Strengths | Role in JX-VGPU |
| --- | --- | --- |
| **llama.cpp / GGML** | De facto standard GGUF format, highly optimized quantized CPU GEMV/GEMM (`Q4_0`, `Q4_K_M`, `Q8_0`), minimal dependencies | Study quantization block layouts and GGUF spec; mandatory head-to-head Phase 5 benchmark target using identical model, quantization, threads, and context length |

## 4. GPU Compatibility & Software Rendering Research (Phase 8 Only)

| Project | Category | Notes |
| --- | --- | --- |
| **PoCL** | OpenCL CPU runtime | Relevant for Phase 8 OpenCL interoperability research |
| **Mesa llvmpipe** | Software graphics rasterizer | Separate domain (graphics rendering, not compute runtime) |
| **LLVM / SPIR-V** | Compiler IR / kernel translation | Relevant for Phase 8 SPIR-V compute translation research |

## 5. Decision Summary

1. **Phase 1–3**: Build clean, zero-external-runtime-dependency Rust + C++20 custom kernels with full control over quotas, cancellation, and ISA dispatch.
2. **Phase 3–5**: Gate optional third-party math backends (e.g., OpenBLAS/oneDNN) behind Cargo features while benchmarking our native kernels directly against OpenBLAS and `llama.cpp`. Any custom kernel kept as default must justify itself with reproducible benchmarks or superior resource/cancellation semantics.
