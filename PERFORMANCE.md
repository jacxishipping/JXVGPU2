# JX-VGPU Performance Baseline & Benchmarking Plan

## 1. Honesty & Reproducibility Policy

- **Never fabricate or extrapolate performance figures.**
- Every published benchmark result MUST record:
  1. CPU model, physical/logical core count, detected SIMD ISA set, cache hierarchy, and RAM capacity.
  2. OS version, kernel version, compiler versions (`rustc`, MSVC/Clang/GCC), and build profile (`release` portable vs native).
  3. Thread count, data type, exact workload dimensions, warm-up iterations, and measurement iterations.
  4. Absolute latency / throughput (e.g., GFLOP/s, GB/s, tokens/sec) AND relative speedup against baselines.
  5. Numerical accuracy (max absolute error / relative L2 error vs FP64 or FP32 scalar reference).
- A CPU virtual compute implementation is NOT considered successful merely because it beats an unoptimized single-threaded scalar loop.

## 2. Reference Host Hardware (Initial Development Baseline)

Measured directly on the current development host during Phase 0:
- **CPU**: Intel(R) Xeon(R) Platinum 8259CL @ 2.50GHz (4 physical cores, 8 logical processors)
- **RAM**: ~31.54 GiB total visible host RAM
- **OS**: Microsoft Windows Server 2025 Datacenter (`10.0.26100`, `x86_64`)
- **Toolchains**: `rustc 1.100.1 (x86_64-pc-windows-msvc)`, MSVC `14.52.37025`

*(Exact runtime-detected SIMD flags, cache sizes, and NUMA topology are reported live by `jxvgpu doctor`.)*

## 3. Planned Benchmark Suite Matrix

| Benchmark Category | Workload Sizes | Primary Metrics | Reference Baselines | Target Phase |
| --- | --- | --- | --- | --- |
| Vector Add / Mul / Dot (FP32) | 1K, 64K, 1M, 16M elems | GB/s, latency (us) | Scalar 1T, SIMD 1T, Parallel SIMD | Phases 2–3 |
| Dense GEMM (FP32) | 128³, 512³, 1024³, 2048³, 4096×1024×4096 | GFLOP/s, efficiency vs peak | Naive 1T, Blocked MT, OpenBLAS / BLIS / oneDNN | Phases 3–4 |
| Quantized GEMV / GEMM (`Q8_0`, `Q4_0`) | LLM decode (`M=1`) & prefill (`M=128..512`) | GFLOP/s, effective GB/s | Reference dequant+FP32, `llama.cpp` | Phase 5 |
| Reduction / Softmax / RMSNorm / GELU | 1K, 32K, 128K | GB/s, max abs error | Scalar FP64 reference | Phases 3–4 |
| Memory Allocator & Pool | 4KB, 1MB, 64MB alloc/free cycles | ns/op, fragmentation ratio | System `malloc`/aligned alloc | Phase 2 |
| Scheduler Overhead | 1..100K micro-tasks | dispatch latency (ns), scaling | Direct call, Rayon baseline | Phase 2 |
| End-to-End LLM Inference | Identical GGUF model, quant, ctx | prompt tok/s, gen tok/s, RSS | `llama.cpp` on identical host | Phase 5 |

## 4. Dispatch Threshold Calibration Rules

Multithreading adds wakeup and synchronization overhead. Before setting any parallel dispatch threshold `T_mt`, benchmarks MUST measure crossover points across small/medium/large inputs on target hardware so small kernels execute single-threaded with zero thread-pool penalty.

## 5. Measured Phase 3 Baseline Results (2026-12-13)

- **Host:** `Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz` (4 physical / 8 logical cores, SMT enabled, L1d=32 KiB, L2=1024 KiB, L3=36608 KiB)
- **OS & Toolchain:** Windows Server 2025 Datacenter (`x86_64`), `rustc 1.100.1`, MSVC `19.52.37029.0`, `--release` profile (`ABI 0.2.0`)
- **Command:** `cargo run --release -p jxvgpu-cli -- benchmark` and `cargo run --release -p jxvgpu-cli -- benchmark matmul --dim 512`

| Workload | Dimensions | Backend | Threads | Mean Latency (us) | Throughput | Speedup vs Scalar 1T | Max Abs Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | Scalar (1T Reference) | 1 | 547.2 | 22.99 GB/s | 1.00x | `0.00e0` |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | AVX-512 (1T SIMD) | 1 | 587.0 | 21.44 GB/s | 0.93x (DRAM BW bound) | `0.00e0` |
| `vector_add_f32` | `N=1,048,576` (12 MiB) | AVX-512 (8T Parallel) | 8 | 266.8 | **47.16 GB/s** | **2.05x** | `0.00e0` |
| `matmul_f32` | `256×256×256` | Scalar Tiled (1T Reference) | 1 | 3529.9 | 9.51 GFLOP/s | 1.00x | `0.00e0` |
| `matmul_f32` | `256×256×256` | AVX2+FMA Tiled (1T) | 1 | 3004.1 | 11.17 GFLOP/s | 1.18x | `2.38e-6` |
| `matmul_f32` | `256×256×256` | AVX-512F Tiled (1T) | 1 | 2886.2 | 11.63 GFLOP/s | 1.22x | `2.38e-6` |
| `matmul_f32` | `256×256×256` | AVX-512 Tiled (8T Parallel) | 8 | 865.6 | **38.76 GFLOP/s** | **4.08x** | `2.38e-6` |
| `matmul_f32` | `512×512×512` | Scalar Tiled (1T Reference) | 1 | 33266.9 | 8.07 GFLOP/s | 1.00x | `0.00e0` |
| `matmul_f32` | `512×512×512` | AVX2+FMA Tiled (1T) | 1 | 15772.6 | 17.02 GFLOP/s | 2.11x | `4.77e-6` |
| `matmul_f32` | `512×512×512` | AVX-512F Tiled (1T) | 1 | 12429.1 | 21.60 GFLOP/s | 2.68x | `4.77e-6` |
| `matmul_f32` | `512×512×512` | AVX-512 Tiled (8T Parallel) | 8 | 2887.6 | **92.96 GFLOP/s** | **11.52x** | `4.77e-6` |
| `tensor_pipeline` | `[2, 128, 256]` (Batched MatMul + Broadcast Bias + RMSNorm) | Scalar Tensor (1T Reference) | 1 | 7265.7 | 4.62 GFLOP/s | 1.00x | `0.00e0` |
| `tensor_pipeline` | `[2, 128, 256]` (Batched MatMul + Broadcast Bias + RMSNorm) | AVX-512 Tensor (8T Parallel) | 8 | 3267.9 | **10.27 GFLOP/s** | **2.22x** | `9.54e-7` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | FP32 Scalar (1T Reference) | 1 | 44428.2 | 540.20 tok/s | 1.00x | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | FP32 AVX-512 (8T) | 8 | 17416.1 | **1378.03 tok/s** | **2.55x** | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | Q8_0 AVX-512 (8T) | 8 | 21642.0 | **1108.95 tok/s** | **2.05x** | `0.00e0` |
| `llm_infer` | `L=2, H=256, P=16, G=8` (SwiGLU + RoPE + GQA + KV Cache) | Q4_0 AVX-512 (8T) | 8 | 21397.0 | **1121.65 tok/s** | **2.08x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | FP32 Scalar (1T Reference) | 1 | 613143.1 | 39.14 tok/s | 1.00x | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | FP32 AVX-512 (8T) | 8 | 47848.5 | **501.58 tok/s** | **12.81x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | Q8_0 AVX-512 (8T) | 8 | 43536.9 | **551.26 tok/s** | **14.08x** | `0.00e0` |
| `llm_infer` | `L=2, H=1024, P=16, G=8` (C++20 SIMD Q8_0/Q4_0, ABI 0.3.0) | Q4_0 AVX-512 (8T) | 8 | 42480.2 | **564.97 tok/s** | **14.43x** | `0.00e0` |

## 6. Real Pretrained GGUF LLM Parity & Benchmark vs `llama.cpp` (Phase R2 Baseline, 2026-12-14)

- **Models (Real Pretrained Weights, Zero Synthetic Weights):**
  - `ggml-org/models/tinyllamas/stories15M-q4_0.gguf` (`19.08 MB`, LLaMA 6L, H=288, 6Q/6KV heads, vocab=32,000, `Q4_0` linear weights + `F16` embeddings/LM head)
  - `ggml-org/models/tinyllamas/stories15M-q8_0.gguf` (`26.67 MB`, LLaMA 6L, H=288, 6Q/6KV heads, vocab=32,000, `Q8_0` linear weights + `F16` embeddings/LM head)
- **Identical Conditions:** Prompt `"Once upon a time"` (5 tokens including BOS), `--max-tokens 48`, `--temperature 0.0` (greedy), `4` threads, `ctx=256`, `mmap` backing, Intel Xeon Platinum 8259CL @ 2.50GHz (4P/8L cores, AVX-512F), Windows Server 2025 x64.
- **Reference Engine:** Official `llama.cpp` release `b13269` (`llama-completion.exe`, `win-cpu-x64`).

| Model | Engine | Threads | Greedy Token Parity vs `llama.cpp` | Load Time | Prefill (tok/s) | Decode (tok/s) | Ratio vs `llama.cpp` Decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stories15M-q4_0.gguf` | `llama.cpp b13269` | 4 | Baseline (48/48 tokens) | — | 2140.4 | **739.3** | 1.00x |
| `stories15M-q4_0.gguf` | `JX-VGPU` (Phase R2, pre-R3 opt) | 4 | **48/48 exact match (100%)** | 18.0 ms | 452.2 | **247.4** | 0.33x |
| `stories15M-q8_0.gguf` | `llama.cpp b13269` | 4 | Baseline (48/48 tokens) | — | 439.0 | **668.9** | 1.00x |
| `stories15M-q8_0.gguf` | `JX-VGPU` (Phase R2, pre-R3 opt) | 4 | **48/48 exact match (100%)** | 21.9 ms | 399.6 | **246.9** | 0.37x |

**Observed Bottlenecks for Phase R3 Optimization:**
1. `lm_head` (`32000 x 288`, `F16`) executes via a scalar Rust `f16_to_f32` loop instead of a C++20 AVX2/AVX-512 F16C vectorized `matvec_f16_f32` kernel.
2. Quantized `Q4_0`/`Q8_0` linear layers currently make 1 FFI call per output row and decode `f16` scales in scalar bit-ops rather than multi-row C++20 F16C GEMV kernels.
3. Dense FP32 GEMM uses row-streaming tiling instead of register-blocked, B-packed micro-kernels.

## 7. Measured Phase R3 SIMD Normalization & Activation Results (2026-12-15)

- **Host:** `Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz` (4 physical / 8 logical cores, AVX-512F)
- **Build:** `--release`, ABI `0.5.0`, Windows Server 2025 x64
- **Command:** `cargo run --release -p jxvgpu-cli -- benchmark norm --elements 262144`
- **Method:** `N=262,144` f32 elements, 3 warm-up iterations, 15 measured iterations, 1 thread, Scalar 1T reference vs best detected SIMD (AVX-512F).

| Workload | Backend | Mean Latency (us) | Throughput (Melem/s) | Speedup vs Scalar 1T | Max Abs Error |
| --- | --- | --- | --- | --- | --- |
| `layer_norm_f32` | Scalar (1T Reference) | 979.7 | 267.57 | 1.00x | `0.00e0` |
| `layer_norm_f32` | AVX-512 (1T SIMD) | 320.8 | 817.09 | **3.05x** | `1.91e-6` |
| `rms_norm_f32` | Scalar (1T Reference) | 583.6 | 449.21 | 1.00x | `0.00e0` |
| `rms_norm_f32` | AVX-512 (1T SIMD) | 152.5 | 1719.43 | **3.83x** | `8.34e-7` |
| `softmax_f32` | Scalar (1T Reference) | 2683.9 | 97.67 | 1.00x | `0.00e0` |
| `softmax_f32` | AVX-512 (1T SIMD) | 289.8 | 904.42 | **9.26x** | `1.73e-11` |
| `gelu_f32` | Scalar (1T Reference) | 5383.9 | 48.69 | 1.00x | `0.00e0` |
| `gelu_f32` | AVX-512 (1T SIMD) | 368.4 | 711.48 | **14.61x** | `8.94e-8` |

### Parallel Row-Batched Results (`N=1,048,576`, 8 threads)

- **Command:** `cargo run --release -p jxvgpu-cli -- benchmark norm --elements 1048576`
- **Method:** Row length `1024`; 3 warm-up / 15 measured iterations; 8-thread `ParallelExecutor`; Scalar 1T reference vs AVX-512F 1T vs AVX-512F 8T Parallel Rows.
- **Threshold:** `ROW_MT_THRESHOLD_ELEMENTS = 1,048,576`. Below it, these kernels stay single-threaded: at `N=262,144` the parallel path measured neutral-to-slower on this host because thread wake-up dominated. At `N=2,097,152` parallel rows measured `17.77x` (LayerNorm), `10.39x` (RMSNorm), `33.56x` (Softmax), and `39.40x` (GELU) vs Scalar 1T.

| Workload | Backend | Mean Latency (us) | Throughput (Melem/s) | Speedup vs Scalar 1T | Speedup vs 1T SIMD | Max Abs Error |
| --- | --- | --- | --- | --- | --- | --- |
| `layer_norm_f32` | Scalar (1T Reference) | 3862.5 | 271.47 | 1.00x | — | `0.00e0` |
| `layer_norm_f32` | AVX-512 (1T SIMD) | 1223.1 | 857.29 | 3.16x | 1.00x | `1.01e-5` |
| `layer_norm_f32` | AVX-512 (8T Parallel Rows) | 235.0 | 4462.91 | **13.65x** | **5.21x** | `3.58e-7` |
| `rms_norm_f32` | Scalar (1T Reference) | 2011.1 | 521.39 | 1.00x | — | `0.00e0` |
| `rms_norm_f32` | AVX-512 (1T SIMD) | 785.3 | 1335.33 | 2.56x | 1.00x | `4.89e-6` |
| `rms_norm_f32` | AVX-512 (8T Parallel Rows) | 249.1 | 4210.25 | **6.46x** | **3.15x** | `3.58e-7` |
| `softmax_f32` | Scalar (1T Reference) | 7757.9 | 135.16 | 1.00x | — | `0.00e0` |
| `softmax_f32` | AVX-512 (1T SIMD) | 835.5 | 1255.07 | 9.29x | 1.00x | `3.93e-11` |
| `softmax_f32` | AVX-512 (8T Parallel Rows) | 276.2 | 3796.99 | **29.22x** | **3.03x** | `4.66e-10` |
| `gelu_f32` | Scalar (1T Reference) | 12391.7 | 84.62 | 1.00x | — | `0.00e0` |
| `gelu_f32` | AVX-512 (1T SIMD) | 887.9 | 1181.01 | 13.96x | 1.00x | `8.94e-8` |
| `gelu_f32` | AVX-512 (8T Parallel Rows) | 371.6 | 2821.94 | **34.61x** | **2.39x** | `8.94e-8` |
### GQA Attention SIMD & Parallel Results (2026-12-15)

- **Command:** `cargo test --release -p jxvgpu-ai bench_gqa_simd_parallel -- --ignored --nocapture`
- **Workload:** prefill `q_seq=64`, `start_pos=64` (`kv=128`), `num_q_heads=8`, `num_kv_heads=2`, `head_dim=64`; 2 warm-up / 20 measured iterations (scalar reference: 5 iterations).
- **Method:** scalar dot-product reference vs `dispatch_dot` scoring + dispatcher softmax (1T) vs AVX-512F 8T parallel heads.

| Backend | Mean Latency (us) | Speedup vs Scalar |
| --- | --- | --- |
| Scalar reference | 6697.5 | 1.00x |
| AVX-512 (1T SIMD) | 2722.1 | 2.46x |
| AVX-512 (8T Parallel Heads) | 802.1 | **8.35x** |