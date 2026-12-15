# JX-VGPU — Native CPU Virtual GPU & Distributed Compute Engine

JX-VGPU is a native Rust + C++20 virtual compute runtime that exposes software-defined virtual compute devices backed by physical CPU cores and host System RAM, with runtime SIMD dispatch, parallel execution, tensor operations, CPU AI inference, and future distributed multi-node CPU clusters.

> **Engineering Honesty Notice**: JX-VGPU virtual devices execute on physical CPU cores and host System RAM. They are **not** physical GPUs, do **not** report host RAM as physical VRAM, and do **not** claim CUDA/OpenCL compatibility unless an explicitly validated compatibility layer is implemented.

## Current Status

- **Phase 0 (Research & Architecture)**: Completed (`ARCHITECTURE.md`, `ROADMAP.md`, `SECURITY.md`, `PERFORMANCE.md`, `COMPATIBILITY.md`, `docs/architecture/`).
- **Phase 1 (Native Runtime Foundation)**: Completed — Rust workspace, C++20 kernel library + C ABI, live CPU/cache/NUMA/SIMD/RAM hardware detection, Virtual Device Manager with resource governance, configuration, and `jxvgpu` CLI.
- **Phase 2 (Virtual Memory & Execution)**: Completed — Module C (`jxvgpu-memory`: aligned host RAM allocator, segregated slab pools, reference-counted `DeviceBuffer`, quotas & pressure monitoring) and Module F (`jxvgpu-scheduler`: work-stealing executor, bounded priority queues, cancellation, timeouts, `CommandQueue`).
- **Phase 3 (CPU Acceleration & Compute Kernels)**: Completed — Modules D & E (`jxvgpu-kernels` + `cpp/kernels/`: isolated C++20 Scalar, AVX2+FMA, and AVX-512 translation units, runtime `SimdDispatcher`, all 14 core compute kernels, and live `jxvgpu benchmark` suite).
- **Phase 4 (Tensor Computation Engine)**: Completed — Module G (`jxvgpu-tensor`: N-D `Tensor`, `Shape`, `Strides`, `TensorLayout`, `DType` `F32`/`F16`/`BF16`/`I8`/`I4`, zero-copy transpose/slice/broadcast views, batched matmul, reductions, activations, normalizations, and `jxvgpu benchmark tensor`).
- **Phase 5 (AI Inference Backend)**: Completed — Module H (`jxvgpu-ai`: GGUF v2/v3 parser & validator, `Q8_0`/`Q4_0` block-quantized matmul, RoPE, causal GQA, KV cache, SwiGLU transformer, continuous batching, `JxAiBackendAdapter`, and `jxvgpu benchmark ai`).
- **Phase 6 (SDK, API, Monitoring & Full CLI)**: Completed — `jxvgpu-api` (Rust SDK + `cdylib` C11 ABI), `bindings/{c,cpp,python}` (C header, C++20 RAII SDK, Python bindings), `jxvgpu-monitor` (`jxvgpu monitor`), persistent `jxvgpu config set`, and `API_REFERENCE.md`.
- **Phase 7 (Distributed CPU Computing)**: Completed — `distributed/{protocol,transport,worker,coordinator}` with genuine mutual TLS (mTLS), Ed25519 signed worker identities, strictly allowlisted remote kernels (zero RCE), coarse-grained partitioning, automatic worker disconnect failover recovery, and `jxvgpu server`/`worker` CLI commands.
- **Phase 8 (Compatibility Research)**: Completed — `docs/architecture/gpu-compatibility-strategy.md` (OpenCL ICD, SPIR-V compute, CUDA trade-offs, strict domain separation).
- **Phase 9 (Production Hardening & CI)**: Completed — concurrent memory/SIMD stress tests, cross-platform GitHub Actions CI/release workflows (`.github/workflows/`), portable release packaging + SHA-256 checksums (`scripts/`), and full operational documentation (`INSTALLATION.md`, `BENCHMARKING.md`, `TROUBLESHOOTING.md`, `LICENSE`).
- **Phase 10 (Release Candidate `v0.1.0`)**: Windows portable release bundle verified; remaining GA gates (remote Linux CI run, physical 2-host LAN test, GPG/Sigstore CI signing) explicitly tracked in `DEVELOPMENT_STATUS.md`.

See [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) for live progress, test results, and next milestones.

## Repository Layout

```text
JXGPU/
├── Cargo.toml                  # Rust workspace manifest
├── CMakeLists.txt              # Standalone C++20 kernel library & C++ test build
├── ARCHITECTURE.md             # System architecture & invariants
├── ROADMAP.md                  # Phased implementation roadmap (Phases 0–10)
├── DEVELOPMENT_STATUS.md       # Persistent session log & test/benchmark records
├── SECURITY.md                 # Security policy & threat model
├── PERFORMANCE.md              # Benchmarking methodology & baseline plan
├── COMPATIBILITY.md            # Platform & API compatibility boundaries
├── cpp/                        # C++20 native kernel library + C11 ABI
│   ├── include/                # Public C ABI headers
│   ├── kernels/                # Isolated Scalar, AVX2+FMA, and AVX-512 C++20 kernels
│   ├── src/                    # C++20 runtime & ABI handshake
│   └── tests/                  # Standalone C++ ABI & kernel tests
├── crates/
│   ├── jxvgpu-core/            # Module A (CPU detection), errors, config, C ABI bridge
│   ├── jxvgpu-device/          # Module B (Virtual Device Manager & contexts)
│   ├── jxvgpu-memory/          # Module C (Aligned host RAM buffers, slab pools, quotas)
│   ├── jxvgpu-scheduler/       # Module F (Work-stealing executor & command queues)
│   ├── jxvgpu-kernels/         # Modules D & E (SIMD dispatcher & 14 compute kernels)
│   ├── jxvgpu-tensor/          # Module G (N-D Tensor engine, views, broadcasting, dtypes)
│   ├── jxvgpu-ai/              # Module H (GGUF v2/v3, quantized LLM inference, RoPE, GQA, KV cache)
│   ├── jxvgpu-monitor/         # Live OS CPU, memory, scheduler, and kernel telemetry
│   ├── jxvgpu-runtime/         # Runtime lifecycle, benchmarks & doctor diagnostics
│   ├── jxvgpu-api/             # Versioned public Rust SDK + exported C11 ABI (`cdylib`)
│   └── jxvgpu-cli/             # `jxvgpu` command-line executable
├── bindings/
│   ├── c/                      # Public C11 ABI header (`jxvgpu.h`)
│   ├── cpp/                    # C++20 RAII SDK (`jxvgpu.hpp`) + standalone test
│   └── python/                 # Python 3 bindings (`jxvgpu.py`) + test suite
├── distributed/
│   ├── protocol/               # Versioned allowlisted task & wire protocol
│   ├── transport/              # Mutual TLS (mTLS) + Ed25519 signed worker identities
│   ├── worker/                 # Sandboxed remote CPU worker daemon
│   └── coordinator/            # Cluster coordinator, partitioning & failover recovery
└── docs/
    └── architecture/           # ADRs, ISA matrix, C ABI spec, competitive analysis
```

## Quick Start

### Prerequisites
- Rust stable toolchain (`rustc` / `cargo`)
- C++20 compiler: MSVC Build Tools (Windows) or GCC/Clang (Linux)
- Optional: CMake 3.20+ & Ninja for standalone C++ library & test builds

### Build & Test (Rust + Integrated C++20 Library)
```bash
cargo build
cargo test
```

### Run CLI Diagnostics & Benchmarks
```bash
cargo run -p jxvgpu-cli -- --version
cargo run -p jxvgpu-cli -- doctor
cargo run -p jxvgpu-cli -- device list
cargo run -p jxvgpu-cli -- device info
cargo run -p jxvgpu-cli -- memory status
cargo run -p jxvgpu-cli -- kernel list
cargo run --release -p jxvgpu-cli -- benchmark
cargo run --release -p jxvgpu-cli -- benchmark matmul --dim 512
cargo run -p jxvgpu-cli -- config show
```

### Standalone C++20 CMake Build & Test
```bash
cmake -S . -B build-cpp
cmake --build build-cpp
ctest --test-dir build-cpp --output-on-failure
```
