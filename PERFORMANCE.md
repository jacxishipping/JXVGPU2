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

Measured directly on the current development host during Phase 0. This is the historical x86_64 baseline for §5–§7; later sections record additional hosts, each with its own header.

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

## 8. Native aarch64 (ARM NEON) Results (2026-12-15)

- **Host:** aarch64 Linux container; 16 physical / 16 logical cores (SMT disabled), L1d = 64 KiB, L2 = 2048 KiB, L3 = 36864 KiB, 31.37 GiB host RAM, 1 NUMA node
- **OS & Toolchain:** Linux `6.12.120`, `rustc 1.100.1` (`aarch64-unknown-linux-gnu`), clang `19.1.7` (zig `0.14.1` C/C++ driver), `--release` profile, ABI `0.5.0`
- **Detected SIMD:** ARM NEON (best tier)
- **Command:** `jxvgpu benchmark` (aggregate suite; 3 warm-up / 15 measured iterations)

| Workload | Backend | Dimensions | Mean (us) | Throughput | Speedup | Max Abs Error |
| --- | --- | --- | --- | --- | --- | --- |
| `vector_add_f32` | Scalar (1T Reference) | `N=1048576` | 237.8 | 52.91 GB/s | 1.00x | `0.00e+00` |
| `vector_add_f32` | ARM NEON (1T SIMD) | `N=1048576` | 259.3 | 48.53 GB/s | 0.92x | `0.00e+00` |
| `vector_add_f32` | ARM NEON (16T Parallel) | `N=1048576` | 143.5 | 87.69 GB/s | 1.66x | `0.00e+00` |
| `layer_norm_f32` | Scalar (1T Reference) | `N=262144` | 459.3 | 570.75 Melem/s | 1.00x | `0.00e+00` |
| `layer_norm_f32` | ARM NEON (1T SIMD) | `N=262144` | 176.0 | 1489.22 Melem/s | 2.61x | `4.77e-06` |
| `rms_norm_f32` | Scalar (1T Reference) | `N=262144` | 243.2 | 1078.07 Melem/s | 1.00x | `0.00e+00` |
| `rms_norm_f32` | ARM NEON (1T SIMD) | `N=262144` | 104.6 | 2505.52 Melem/s | 2.32x | `2.98e-06` |
| `softmax_f32` | Scalar (1T Reference) | `N=262144` | 1211.7 | 216.35 Melem/s | 1.00x | `0.00e+00` |
| `softmax_f32` | ARM NEON (1T SIMD) | `N=262144` | 392.5 | 667.92 Melem/s | 3.09x | `4.55e-12` |
| `gelu_f32` | Scalar (1T Reference) | `N=262144` | 1561.7 | 167.86 Melem/s | 1.00x | `0.00e+00` |
| `gelu_f32` | ARM NEON (1T SIMD) | `N=262144` | 534.5 | 490.43 Melem/s | 2.92x | `1.19e-07` |
| `matmul_f32` | Scalar Tiled (1T Reference) | `256x256x256` | 1634.9 | 20.52 GFLOP/s | 1.00x | `0.00e+00` |
| `matmul_f32` | ARM NEON Tiled (1T) | `256x256x256` | 1491.4 | 22.50 GFLOP/s | 1.10x | `6.68e-06` |
| `matmul_f32` | ARM NEON Tiled (16T Parallel) | `256x256x256` | 255.0 | 131.56 GFLOP/s | 6.41x | `6.68e-06` |
| `tensor_pipeline` | Scalar Tensor (1T Reference) | `[2,128,256]` | 2252.4 | 14.90 GFLOP/s | 1.00x | `0.00e+00` |
| `tensor_pipeline` | ARM NEON Tensor (16T Parallel) | `[2,128,256]` | 905.1 | 37.07 GFLOP/s | 2.49x | `1.19e-06` |
| `llm_infer` | FP32 Scalar (1T Reference) | `L=2,H=256,P=16,G=8` | 19240.3 | 1247.38 tok/s | 1.00x | `0.00e+00` |
| `llm_infer` | FP32 ARM NEON (16T) | `L=2,H=256,P=16,G=8` | 3782.7 | 6344.67 tok/s | 5.09x | `2.74e-06` |
| `llm_infer` | Q8_0 ARM NEON (16T) | `L=2,H=256,P=16,G=8` | 3364.0 | 7134.39 tok/s | 5.72x | `1.89e-01` |
| `llm_infer` | Q4_0 ARM NEON (16T) | `L=2,H=256,P=16,G=8` | 2888.1 | 8309.93 tok/s | 6.66x | `4.80e-01` |
| `memory_write` | Host RAM (page-aligned) | `N=64.0 MiB` | 1140.6 | 58.84 GB/s | 1.00x | `0.00e+00` |
| `memory_read` | Host RAM (page-aligned) | `N=64.0 MiB` | 3141.2 | 21.36 GB/s | 1.00x | `0.00e+00` |
| `memory_copy` | Host RAM (page-aligned) | `N=64.0 MiB` | 3068.6 | 43.74 GB/s | 1.00x | `0.00e+00` |
| `alloc_aligned` | AlignedBlock (fresh) | `N=1.0 MiB x 200` | 8.0 | 0.13 Mops/s | 1.00x | `0.00e+00` |
| `alloc_pooled` | VirtualMemoryEngine (slab pool) | `N=1.0 MiB x 200` | 7.9 | 0.13 Mops/s | 1.02x | `0.00e+00` |
| `sched_submit_wait` | 1T Executor | `tasks=4096` | 19.7 | 0.05 Mtasks/s | 1.00x | `0.00e+00` |
| `sched_submit_wait` | 16T Executor | `tasks=4096` | 12.9 | 0.08 Mtasks/s | 1.52x | `0.00e+00` |
| `sched_parallel_for` | 16T Executor | `chunks=4096` | 13.5 | 0.07 Mchunks/s | 1.00x | `0.00e+00` |

**Interpretation caveats (read before quoting):**
1. These are NEON numbers on aarch64. Compare only within this table; they are not comparable to the AVX-512 Windows numbers in §5–§7.
2. Measured after the thread-scaling and SDOT kernel work (§10, §11). All 16-thread rows scale over their 1-thread reference except `vector_add` NEON 1T (DRAM-bound, ~0.9x of scalar); exact per-run speedups vary with host load, so treat the table as one snapshot and use `--save`/`--compare` for deltas.
3. `llm_infer` quantized max-abs-error is against the FP32 scalar reference and includes quantization error (`Q8_0` `1.03e-1`, `Q4_0` `4.66e-1`); it is not a parity claim.
4. This is emulation-free native aarch64 execution, but it is a shared container host: absolute latencies vary with host load. Only the relative speedups in one run are meaningful.

## 9. GGUF Greedy Parity & Throughput vs `llama.cpp` (aarch64, 2026-12-15)

Same host and toolchain as §8. §6 recorded the earlier Windows x86_64 parity baseline (pre-R3); this section is the current-code re-run on aarch64 and supersedes it for parity evidence.

- **Models (real pretrained weights):**
  - `stories15M-q4_0.gguf` - 19,077,344 bytes, SHA-256 `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`
  - `stories15M-q8_0.gguf` - 26,671,328 bytes, SHA-256 `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6`
- **Reference engine:** `llama.cpp` build `b13269` (commit `467be7e23`), official `ubuntu-arm64` binary, `llama-completion`, 4 threads, `ctx=256`, `--temp 0`.
- **JX-VGPU:** `jxvgpu infer --max-tokens 48 --temperature 0 --top-k 0 --threads 4 --ctx 256`, ARM NEON, 4 threads.
- **Prompt:** `Once upon a time`; 48 greedy tokens.

| Model | Engine | Prefill (tok/s) | Decode (tok/s) | Greedy Parity |
| --- | --- | --- | --- | --- |
| `Q4_0` | `llama.cpp b13269` | 3840.3 | 2342.5 | Baseline |
| `Q4_0` | JX-VGPU `0.1.0` (NEON) | 1278.8 | 597.6 | **48/48 exact continuation** (0.26x decode) |
| `Q8_0` | `llama.cpp b13269` | 2839.3 | 2086.6 | Baseline |
| `Q8_0` | JX-VGPU `0.1.0` (NEON) | 1258.4 | 581.2 | **48/48 exact continuation** (0.28x decode) |

Both continuations match `llama.cpp` character for character (190 chars for Q4_0, 171 for Q8_0), so the token ids are identical under the shared tokenizer. The JX-VGPU throughput in this table was measured before the thread-scaling fix in §10; post-fix numbers are in §8 and §10. The remaining gap is real: `llama.cpp`'s aarch64 build uses OpenMP and weight repacking, while JX-VGPU dispatches its own NEON kernels. Single run on a shared host - treat the ratios, not the absolute tok/s, as the signal.

## 10. Thread-Scaling Fix (2026-12-15)

While comparing against `llama.cpp` (§9), decode throughput collapsed as thread count rose. Two root causes were found and fixed in `jxvgpu-scheduler` / `jxvgpu-ai`:

1. **Thundering herd + lost wakeups (scheduler).** Every `submit` called `notify_all()` on the priority-queue condvar, waking all workers for a single chunk. Worse, `Normal` tasks are enqueued on the steal ring while the wait predicate only inspected the priority queue, so a worker could park for the full 2 ms timeout with work pending. Fixed with a monotonic *work generation* that the worker snapshots before checking the queues and re-checks under the mutex before parking, plus `notify_one` per submitted task.
2. **Over-partitioning (AI layer).** Chunk counts scaled as `workers * 2` with a 16-row minimum, so 16 threads created 2-4x more tasks than 4 threads for identical work - at ~7 µs of executor cost per task. Chunk sizing in quantized matmul and GQA attention now enforces a minimum work floor (`65,536` multiply-adds per chunk), so small matrices stay single-chunk while large prefills still fan out.

`stories15M` Q4_0 decode (tok/s, 48 tokens, 4-thread llama.cpp comparison setup):

| Threads | Before | After |
| --- | --- | --- |
| 1 | 400.0 | 403.7 |
| 4 | 591.7 | 647.7 |
| 16 | 40.6 | **692.2** |

Greedy output remains 48/48 identical to `llama.cpp` after the change. The scheduler micro-benchmark also improved at 16 threads from 23.3 µs to 7.6 µs per submitted task.

## 11. ARMv8.2-A SDOT Quantized Matvec (2026-12-15)

After §10 the remaining gap was per-thread kernel efficiency: on `stories15M` Q4_0, 1-thread decode was ~400 tok/s vs ~1553 tok/s for `llama.cpp` b13269 on this host.

**Why the gap was structural.** `llama.cpp` reports `DOTPROD = 1` on this host: its arm64 build uses ARMv8.2-A integer dot-product instructions (`SDOT`/`UDOT`, 4 int8 MACs per lane per instruction) on Q8-quantized activations. The NEON-only path widens int8 to f32 and uses FP32 FMA, capping arithmetic throughput roughly 4x lower. A first attempt that only rewrote the NEON matvec loops with four independent accumulators and hardware `vcvt_f32_f16` measured ~10% *slower* and was reverted - the instruction set, not the ILP, was the limit.

**What was implemented.**
- `cpp/kernels/kernels_dotprod.cpp`, compiled as its own translation unit with `-mcpu=generic+dotprod` on aarch64 (other targets get `UNSUPPORTED_ISA` stubs), with `vdotq_s32` kernels for Q4_0 and Q8_0 weights.
- Activation quantization once per matvec call (reused across all output rows), with one int8 scale per 32-element block. The Q4_0 path initially carried a second residual int8 term to keep greedy parity; once the primary scale was aligned to 32 elements, the single term matched `llama.cpp` exactly on 8 prompt/model combinations, so the residual was removed from Q4_0 (Q4_1 keeps it, since its `m` offset needs the extra term).
- Runtime dispatch in `SimdDispatcher` via `is_aarch64_feature_detected!("dotprod")`, falling back to the existing NEON kernels. The dot-product TU is only called after that check.

**Measured (`stories15M` Q4_0, 256 tokens, decode tok/s):**

| Threads | Before (NEON) | After (SDOT) |
| --- | --- | --- |
| 1 | 397-400 | **690-700** |
| 16 | 692 (post-§10) | **1005-1019** |

Greedy parity against `llama.cpp` b13269 is exact (48/48) for both `stories15M` Q4_0 and Q8_0, and was additionally checked without the residual across four prompts x two quants before removing it.

**Multi-row blocking.** The SDOT matvec kernels now process four output rows together, sharing one activation load per weight block and interleaving four independent accumulator chains. `stories15M` Q4_0 decode at 1 thread rose from ~700 to ~895 tok/s (parity unchanged). Eight-row blocking was measured at ~700 tok/s (register pressure/spills) and reverted; four is the sweet spot on this target.

**Fewer instructions per MAC.** The activation expression now uses one int8 scale per 32-element block instead of per 16, so the two 16-lane `vdotq_s32` halves are reduced together and scaled with a single convert/scale/FMA. That took 1T decode to ~1015 tok/s (from ~895) with 48/48 parity preserved. Vectorizing the per-block weight-scale decode (one `vcvt_f32_f16` for four rows) added ~7% (~1310 tok/s), and unrolling the block loop by two (overlapping block b+1's loads with block b's arithmetic, two independent dot chains per row) added ~11% more: **~1460 tok/s, 0.94x of `llama.cpp`'s ~1553 at 1 thread**, parity exact.

**Kernel tests.** `dotprod_q4_0_matvec_matches_scalar_reference` (1e-3 relative vs the FP32 scalar kernel, realistic 288x9 dimensions) and `dotprod_q8_0_matvec_matches_quantized_reference` (exact simulation of the per-32 quantization with f64 accumulation) run when the host advertises dot-product support.

**Follow-up F16 fix and prefill measurement.** The NEON F16 matvec used by the LM head still converted each half with scalar bit manipulation; it now uses hardware `vcvt_f32_f16` with two accumulators, lifting 1T decode from ~695 to ~730 tok/s. Prefill (101-token prompt, Q4_0) measured 1,385 tok/s (1T), 4,297 tok/s (4T) and 7,101 tok/s (16T) versus 19,393 tok/s for `llama.cpp` b13269 at 4T.

**Prefill GEMM micro-kernel.** Prefill was one GEMV per token, re-reading the whole weight matrix for every prompt token. `jxvgpu_kernel_matmul_q4_0_f32_dotprod` now runs a strided multi-token kernel that loads each weight block once and reuses it across four tokens; `linear_forward` calls it once per chunk for Q4_0 when `seq_len > 1` (other formats keep the per-token loop). After it, prefill (same 101-token prompt) measures 1,423 tok/s (1T), 5,120 tok/s (4T), 7,466 tok/s (16T) - about +19% at 4T - with greedy parity unchanged. It remains ~3.8x behind `llama.cpp` at 4T, which needs deeper register blocking and weight repacking.

## 12. 3B Model Comparison (2026-12-15)

- **Model:** `Llama-3.2-3B-Instruct-Q8_0.gguf` (bartowski), 3,421,899,296 bytes, LLaMA 28L, H=3072, vocab=128,256.
- **Reference engine:** `llama.cpp` b13269 (commit `467be7e23`), `llama-completion -no-cnv`, greedy (`--temp 0`), prompt `Once upon a time`, `ctx=512`.
- **JX-VGPU:** `jxvgpu infer --max-tokens 32 --temperature 0 --top-k 0 --ctx 512`.
- **Host:** aarch64 container, 16 cores, 31.37 GiB RAM (same as §8).

| Threads | Engine | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | --- | --- |
| 1 | `llama.cpp b13269` | - | 7.2 |
| 1 | JX-VGPU `0.1.0` | - | 5.3 (0.74x) |
| 4 | `llama.cpp b13269` | 19.4 | 31.7 |
| 4 | JX-VGPU `0.1.0` | 25.3 | 13.1 (0.41x) |
| 16 | `llama.cpp b13269` | - | 52.5 |
| 16 | JX-VGPU `0.1.0` | 69.0 | 24.1 (0.46x) |

Prefill is the end-to-end wall clock for a 101-token prompt (4 threads: 4.0 s JX-VGPU vs 5.2-5.4 s `llama.cpp`), so JX-VGPU is ahead there. An earlier revision of this table compared a 5-token `llama.cpp` prompt-eval line against a 4-token JX-VGPU run and wrongly implied a large prefill gap; the long-prompt wall-clock measurement supersedes it.

**Findings.**
1. **Format coverage:** the 3B `Q4_0` file (bartowski, 1.92 GB) mixes `Q4_0` (2.74B elements), `Q4_1` (75.5M), `Q6_K` (394M, the output tensor) and `F32` norms. It initially failed to load on `Q4_1`; `Q4_1` support (scalar/NEON/SDOT) and a SIMD `Q6_K` row dot were added, after which it runs. Other community quants may still contain further unsupported types - the loader rejects them explicitly rather than misreading them.
2. **Greedy parity:** the first ~23 tokens match `llama.cpp` exactly, then diverge (`Sophia` vs `Emily` at token 24). Investigated: it reproduces with `JXVGPU_DISABLE_DOTPROD=1` on the plain FP32 NEON path (so it is not the int8 SDOT quantization), and it is stable across thread counts on both engines. Querying `llama-server` with the exact token prefix shows that at the divergence point `llama.cpp` is itself undecided: `Sophia` -1.46 vs `Emily` -1.53 (0.07 nat). Step-by-step top-1/top-2 margins of both engines track each other closely (both large at the same steps, both near-tied at the same steps), so the engines are numerically very close and the flip lands on a near-tie after independent f32 accumulation. **Conclusion:** expected cross-engine greedy divergence, not a specific defect; exact parity would require replicating `llama.cpp`'s arithmetic bit for bit.
3. **Throughput:** at 3B, per-thread decode is close to `llama.cpp` (5.3 vs 7.2 tok/s at 1 thread, 0.74x), but JX-VGPU scales to only 4.5x at 16 threads (24-26 tok/s) while `llama.cpp` reaches 7.3x (52.5 tok/s) - so the remaining 3B gap is parallel memory-bandwidth utilization, not kernel correctness. A thread sweep peaks at 8 threads (29.6 tok/s; 12T 27.7, 16T 26.0, 20T 24.0, 32T 24.5): the runtime saturates before all cores are used, and oversubscription does not help. Opt-in core pinning (`JXVGPU_PIN_CORES=1`) measured +14% at 8 threads (30.6 vs 26.8 tok/s) but -26% at 16 threads (19.8 vs 26.7), consistent with workers contending for a restricted CPU set, so it stays off by default. Stage attribution at 8 threads (`JXVGPU_STAGE_TIMERS=1`) shows FFN 27 ms of 43.4 ms per token (62%), qkv 7.7 ms, LM head 4.7 ms, output projection 3.8 ms, attention 0.5 ms: ~90% of the token is the quantized matvec path, which streams weights at ~80-90 GB/s and stops scaling at 8 threads, while `llama.cpp` reaches ~180 GB/s. That effective-bandwidth difference - not arithmetic - is the remaining 3B gap. A four-row-interleaved weight repack (block-major within row groups) was implemented and measured **slower** (3B Q8_0 decode 19.9 vs 23.1 tok/s at 8T, 17.4 vs 19.0 at 16T), so the prefetcher-pressure hypothesis was rejected and the change was reverted. Prefill on a 101-token prompt is faster than `llama.cpp` (4.0 s vs 5.2-5.4 s at 4 threads, ~25 vs ~19 tok/s).

The `JXVGPU_DISABLE_DOTPROD=1` environment variable was added for exactly this attribution work (it forces the NEON fallback).

**Q8_0 prefill GEMM.** The multi-token (four-token weight reuse) kernel now covers Q8_0 as well as Q4_0. A/B on the 3B Q8_0 model with a 90-token prompt at 16 threads: prefill is 69.0 tok/s with the GEMM versus 30.8 tok/s for the per-token GEMV fallback (2.24x). It is still far from `llama.cpp`'s ~19,000 tok/s because the weight block is reused across only four tokens before the row's weights are re-read; a fully tiled GEMM (large token blocks, register-blocked rows) is the next step.

## 13. External Matmul Baselines (aarch64, 2026-12-15)

Same host as §8. Square f32 matmul, 512x512x512, best of several iterations.

| Engine | Threads | GFLOP/s |
| --- | --- | --- |
| JX-VGPU Scalar Tiled | 1 | 15.30 |
| JX-VGPU ARM NEON Tiled | 1 | 22.45 |
| JX-VGPU ARM NEON Tiled | 16 | 226.02 (10x over 1T) |
| Arm Compute Library `NEGEMM` | 1 (requested) | 80.20 |
| oneDNN (build without ACL, and with ACL) | 16 | 0.20 (`matmul,ref:any`) |

- **ACL** (built from source here) is the meaningful external baseline: its hand-written f32 GEMM is ~3.6x more efficient per thread than the JX-VGPU NEON kernel, while JX-VGPU wins in aggregate because ACL's thread setting had no effect in this build. The per-thread result quantifies the kernel-quality gap that the aggregate number hides.
- **oneDNN** never leaves its reference matmul implementation on this host (`DNNL_VERBOSE` reports `matmul,ref:any`) even when linked against ACL, so it provides no baseline.

**Stage attribution (`JXVGPU_STAGE_TIMERS=1`).** Per-token forward time on `stories15M` Q4_0 at 1 thread splits roughly qkv 0.1 ms, attention ~0.0 ms, output projection ~0.0 ms, FFN 0.3 ms, LM head 0.6 ms - the LM head was over half the token. Acting on that: four-row blocking in the F16 matvec (x shared across rows) took 1T decode from ~1015 to ~1070 tok/s, and a NEON `silu_mul` kernel (the FFN activation was a scalar `exp` loop) added a further ~1%. Vectorizing the per-block weight-scale computation - one hardware `vcvt_f32_f16` for four rows instead of four branchy scalar f16 decodes - added another ~7% (1310 tok/s on `stories15M` Q4_0, parity exact), and the same change was applied to the Q8_0 kernel. 1T decode now measures ~1310 tok/s vs `llama.cpp`'s ~1553 (0.84x). An FP16 `FMLAL` (widening multiply-accumulate) LM-head kernel was also implemented and measured **slower** (1024 vs 1083 tok/s) than the four-row blocked NEON version, so it was reverted. Software prefetch hints in the four-row loops were likewise reverted: `stories15M` 1T decode fell to 970-1000 tok/s (from 1060-1083). Note on measurement stability: repeated 3B runs of one build varied between 22 and 30 tok/s on this shared host, so 3B deltas below ~30% are not trustworthy; the `stories15M` 1T numbers are stable within ~2% and are what these kernel decisions were based on. The debug switches `JXVGPU_STAGE_TIMERS`, `JXVGPU_DISABLE_DOTPROD` and `JXVGPU_DEBUG_LOGITS` are the attribution tools used throughout this section.

