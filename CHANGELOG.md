# Changelog

All notable changes to JX-VGPU will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-15

> Consolidated release-candidate entry: `0.1.0` has not been tagged. The 2026-12-14 snapshot
> and the later RC hardening (SIMD/NEON kernels, SDK surface, packaging, audit remediation)
> are recorded together under this release.

### Added
- `Q4_1` GGML tensor support (GGUF type 3, `w = d*q + m`) with scalar, NEON and SDOT matvec kernels, so community quants that mix `Q4_0`/`Q4_1`/`Q6_K` tensors load.
- The `Q6_K` row dot now dispatches its multiply-add to the SIMD f32 kernel after dequantization, and a fused NEON `Q6_K` matvec unpacks the 6-bit weights and accumulates in registers (+70% decode on a mixed-quant 3B model versus the scalar Q6_K path).
- Four-row blocking in the SDOT matvec kernels: output rows share each activation load and interleave independent accumulator chains (+28% 1-thread decode, parity unchanged).
- One activation scale per 32-element block in the SDOT path, reducing the two dot halves with a single convert/scale/FMA (+13% more 1-thread decode, parity unchanged).
- Two-block unrolling in the four-row Q4_0 SDOT kernel: block b+1's loads overlap block b's arithmetic (+11% more 1-thread decode, ~1460 tok/s = 0.94x of `llama.cpp`, parity exact).
- Four-row blocking in the F16 LM-head matvec and a NEON `silu_mul` kernel, plus `JXVGPU_STAGE_TIMERS` stage attribution (~1083 tok/s 1-thread decode on `stories15M` Q4_0, parity unchanged).
- ARMv8.2-A SDOT quantized matvec kernels (`Q4_0`, `Q8_0`) in a `+dotprod` translation unit with runtime dispatch and NEON fallback. On aarch64 `stories15M` Q4_0 decode improved from ~400 to ~1200 tok/s at 1 thread, with output still 48/48 identical to `llama.cpp`.
- Dropped the residual int8 activation term from the Q4_0 path: after the primary scale moved to 32-element blocks, single-term quantization matched `llama.cpp` exactly across 8 prompt/model combinations (+13% 1T decode, less code).
- Hardware FP16 conversion (`vcvt_f32_f16`) with two accumulators in the NEON F16 matvec used by the LM head (+5% 1-thread decode).
- Multi-token Q4_0 SDOT matmul kernel (`jxvgpu_kernel_matmul_q4_0_f32_dotprod`) that reuses each weight block across four prompt tokens; the prefill path now calls it once per chunk (+19% prefill at 4 threads, 5,120 tok/s on a 101-token prompt).
- The same multi-token prefill path for Q8_0 weights (2.24x prefill over the per-token GEMV fallback on a 3B Q8_0 model at 16 threads).
- C++20 SIMD LayerNorm, Softmax, and GELU kernels for Scalar, AVX2+FMA, AVX-512F, and ARM NEON, with Rust FFI/dispatcher wrappers and tensor/attention integration.
- `jxvgpu benchmark norm --elements N` comparing Scalar 1T vs best SIMD 1T for LayerNorm, RMSNorm, Softmax, and GELU; measured AVX-512 speedups of 3.05x, 3.83x, 9.26x, and 14.61x respectively at `N=262,144`.
- NEON backend plus SIMD/multi-row matvec, reduction, and RMSNorm kernels (ABI `0.5.0`).
- Row-batched SIMD + parallel LayerNorm/RMSNorm/Softmax/GELU with a calibrated `ROW_MT_THRESHOLD_ELEMENTS = 1,048,576`; `jxvgpu benchmark norm` reports 8T parallel-row cases above the threshold (13.65x/6.46x/29.22x/34.61x vs Scalar 1T at `N=1,048,576`).
- `PRODUCTION_READINESS.md` documenting the verified release gates, open GA gates, and risk register.
- `jxvgpu benchmark memory|alloc|scheduler` sub-benchmarks: page-aligned memory write/read/copy bandwidth, fresh-vs-pooled allocation latency, and command-queue/`parallel_for` scheduler overhead, also included in the aggregate `jxvgpu benchmark`.
- C ABI, C++ and Python SDKs now expose FP32 dot product, Softmax, GELU, LayerNorm (optional bias), and RMSNorm alongside vector add/multiply, matmul, and ReLU.
- Python SDK packaging (`bindings/python/pyproject.toml`) with a `numpy` extra; `Buffer.write_f32` accepts contiguous NumPy `float32` arrays zero-copy and `read_into_f32` downloads into lists or NumPy arrays.
- SIMD + parallel GQA attention: QK dot products dispatch through `dispatch_dot`, independent `(query position, head)` pairs fan out across the `ParallelExecutor`, and shapes are validated up front. Measured 8.35x over the scalar baseline on a 64-token prefill (`q=64, kv=128, 8/2 heads, head_dim=64`).

### Fixed
- Parallel executor thread scaling: workers now use a monotonic work generation so a wakeup cannot be lost between the queue check and parking (Normal tasks live on the steal ring, which the old predicate ignored), and each submitted task wakes one worker instead of all of them. Chunk sizing in quantized matmul and GQA attention now enforces a minimum work floor, so more threads no longer means more tiny scheduler tasks: `stories15M` Q4_0 decode at 16 threads went from 40.6 to 692.2 tok/s on aarch64 (greedy output still 48/48 identical to `llama.cpp`).
- Python SDK packaging now uses SPDX license metadata, ships a package README, and requires setuptools>=77; the sdist and wheel build without warnings and the wheel installs cleanly.
- Monitor telemetry now detects static host CPU capabilities once and refreshes only live System RAM counters per polling tick (previously it ran full CPUID/registry/topology detection every tick).
- Removed dead worker-reassignment bookkeeping from `ClusterCoordinator::distributed_matmul_f32`.
- CLI `config set` is handled by a single validated `apply_config_set` path instead of a silent no-op match arm, and `jxvgpu-cli` now has unit tests for command parsing and config persistence.

### Changed
- Tensor normalization/activation operations and GQA attention softmax now dispatch through the SIMD kernel bridge; the kernel catalog reports SIMD and parallel support for Softmax, GELU, LayerNorm, and RMSNorm.
- `CommandQueue` enqueue semantics are documented explicitly: queued commands may execute concurrently, so dependent kernels require a `synchronize` between them.

### Added — Phase 0 (Research & Architecture)
- System architecture specification (`ARCHITECTURE.md`) and ADR-001 (`docs/architecture/adr-001-workspace-and-abi.md`).
- CPU ISA capability matrix and runtime dispatch safety specification (`docs/architecture/cpu-capability-matrix.md`).
- Rust <-> C++20 C11 ABI specification (`docs/architecture/rust-cpp-c-abi.md`).
- Competitive math and AI inference library analysis (`docs/architecture/competitive-analysis.md`).
- Phased engineering roadmap (`ROADMAP.md`), security threat model (`SECURITY.md`), performance baseline plan (`PERFORMANCE.md`), and compatibility matrix (`COMPATIBILITY.md`).

### Added — Phase 1 (Native Runtime Foundation)
- Rust workspace (`jxvgpu-core`, `jxvgpu-device`, `jxvgpu-runtime`, `jxvgpu-cli`) and C++20 kernel library (`cpp/` + `CMakeLists.txt`).
- Module A (`jxvgpu-core::cpu`): live host CPU model/vendor, physical/logical core topology, SMT, runtime SIMD detection, cache hierarchy, frequency, NUMA topology, affinity, and System RAM detection on Windows and Linux.
- Safe Rust C ABI bridge (`jxvgpu-core::ffi`) with version handshake and baseline C++20 scalar kernels (`vec_add_f32_scalar`, `dot_f32_scalar`).
- Module B (`jxvgpu-device`): Virtual Device Manager (`JX-VGPU-CPU-0`), context isolation, health monitoring, and non-oversubscription CPU thread & host RAM resource quotas.
- `jxvgpu` CLI supporting `--version`, `doctor [--json]`, `device list [--json]`, `device info [id] [--json]`, and `config show`.

### Added — Phase 2 (Virtual Memory and Execution)
- Module C (`jxvgpu-memory`): 64-byte and 4096-byte aligned host RAM `AlignedBlock` allocator, segregated power-of-two `MemoryPool`, reference-counted `DeviceBuffer` (`allocate`, `free`, `copy`, `fill`, `map`, `unmap`, `synchronize`), `TensorStorage`, `MemoryTracker`, and `MemoryPolicy` with quota and pressure management.
- Module F (`jxvgpu-scheduler`): lock-free `WorkStealingRing`, 3-tier `PriorityWorkQueue` with backpressure, cooperative `CancellationToken`, execution timeouts, panic-isolated worker threads, core affinity pinning, and `CommandQueue`.

### Added — Phase 3 (CPU Acceleration & Compute Kernels)
- Module E (`jxvgpu-kernels::simd` + `cpp/kernels/`): isolated C++20 translation units for Scalar, AVX2+FMA (`/arch:AVX2` / `-mavx2 -mfma`), and AVX-512F (`/arch:AVX512` / `-mavx512f`), plus workload-size-aware `SimdDispatcher`.
- Module D (`jxvgpu-kernels::kernels`): all 14 core compute kernels (vector add, vector mul, reduction, cache-blocked SIMD matmul, transpose, dot product, softmax, ReLU, GELU, LayerNorm, RMSNorm, INT8 quantization, INT8 dequantization, tensor copy).
- CLI extensions: `jxvgpu memory status`, `jxvgpu kernel list`, `jxvgpu benchmark [vector|matmul]`.

### Added — Phase 4 (Tensor Computation Engine)
- Module G (`jxvgpu-tensor`): `Shape`, `Strides`, `TensorLayout`, `DType` (`F32`, `F16`, `BF16`, `I8`, `I4`), `TensorBackend` with explicit hardware vs software conversion reporting, zero-copy views (`transpose`, `slice_dim`, `broadcast_to`, `reshape`), NumPy-style broadcasting arithmetic, 2D & batched N-D `matmul`, axis reductions, `relu`, `gelu`, `softmax_last_dim`, `layer_norm`, and `rms_norm`.
- CLI extension: `jxvgpu benchmark tensor` and `tensor_engine` health check in `jxvgpu doctor`.

### Added — Phase 5 (AI Compute Backend)
- Module H (`jxvgpu-ai`): GGUF v2/v3 binary parser and architecture validator, `ModelMemoryManager`, GGML-compatible `Q8_0`/`Q4_0` block-quantized linear layers with intra-host parallel dispatch, Rotary Position Embeddings (RoPE), causal Grouped-Query Attention (GQA), pre-allocated virtual device `KvCache`, LLaMA-style SwiGLU `TransformerModel`, `InferenceEngine`, `ContinuousBatchScheduler`, and decoupled `JxAiBackendAdapter`.
- CLI extension: `jxvgpu benchmark ai` and `ai_inference_backend` health check in `jxvgpu doctor`.

### Added — Phase 6 (SDK, API, Monitoring & Full CLI)
- `jxvgpu-monitor`: real OS CPU utilization delta sampling (`GetSystemTimes` on Windows, `/proc/stat` on Linux), kernel/scheduler counters, `TelemetryCollector`, and terminal monitor frame formatter.
- `jxvgpu-api`: versioned public Rust SDK (`JxVgpu`, `VirtualDeviceHandle`, `VirtualCommandQueue`, `ComputeKernel`) and panic-safe C11 ABI exported as `cdylib` (`jxvgpu_api.dll` / `.so` / `.dylib`).
- External language bindings: C11 header (`bindings/c/jxvgpu.h`), C++20 RAII SDK (`bindings/cpp/jxvgpu.hpp`), and Python 3 SDK (`bindings/python/jxvgpu.py`) with live verification tests.
- CLI extensions: `jxvgpu monitor [--samples N] [--interval-ms MS] [--json]` and persistent validated `jxvgpu config set <KEY> <VALUE>`.
- Complete `API_REFERENCE.md`.

### Added — Phase 7 (Distributed CPU Computing)
- `distributed/protocol`: versioned framed wire protocol (`WireMessage`, `AllowlistedTask`, `WorkerCapabilities`, `ClusterStatusSnapshot`) with 64 MiB frame cap and zero arbitrary remote code execution.
- `distributed/transport`: `ClusterPki` X.509 CA + mutual TLS (`rustls` + `WebPkiClientVerifier`), `WorkerIdentityKey` Ed25519 registration signatures, and framed mTLS I/O.
- `distributed/worker`: sandboxed remote CPU compute worker with mTLS+Ed25519 registration, capability advertisement, heartbeats, and allowlisted kernel execution.
- `distributed/coordinator`: `ClusterCoordinator` with worker admission allowlists, audit logging, coarse-grained distributed MatMul partitioning, and automatic task reassignment when a worker disconnects mid-job.
- CLI extensions: `jxvgpu server start`, `jxvgpu server status`, `jxvgpu worker status`.

### Added — Phases 8 & 9 (Compatibility Research, Production Hardening & Release Packaging)
- Phase 8 GPU compatibility research strategy (`docs/architecture/gpu-compatibility-strategy.md`).
- High-concurrency memory pooling + parallel SIMD stress test suite (`crates/jxvgpu-runtime/tests/stress_concurrency.rs`).
- Cross-platform GitHub Actions CI (`ubuntu-latest` + `windows-latest`, including Linux C++20 ASan/UBSan) and tagged release packaging workflows (`.github/workflows/ci.yml`, `release.yml`).
- Portable release packaging scripts with SBOM (`Cargo.lock`) and SHA-256 checksum generation (`scripts/package-release.ps1`, `scripts/package-release.sh`).
- Complete documentation set: `LICENSE` (MIT/Apache-2.0), `INSTALLATION.md`, `BENCHMARKING.md`, and `TROUBLESHOOTING.md`.

### Added — C++20 SIMD Quantized Inference, Multi-Machine PKI & Signed Provenance (`ABI 0.3.0`)
- Native C++20 AVX-512F and AVX2+FMA `Q8_0` and `Q4_0` block dot-product kernels (`jxvgpu_kernel_dot_q8_0_f32_*`, `jxvgpu_kernel_dot_q4_0_f32_*`), achieving **14.43x** speedup (`564.97 tok/s` vs `39.14 tok/s` Scalar 1T) on `H=1024` LLM inference and outperforming FP32 AVX-512.
- Persisted PEM mTLS PKI (`NodeTlsCredentials::{save_pem_files, load_pem_files}`), `jxvgpu server init-pki`, `--pki-dir`, and `jxvgpu worker join` for multi-machine LAN/cloud clusters.
- Sigstore build provenance attestation (`actions/attest-build-provenance@v2`) added to `.github/workflows/release.yml` on both Linux (`runcloud-standard-4`) and Windows (`windows-latest`).
