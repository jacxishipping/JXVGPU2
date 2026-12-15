# JX-VGPU System Architecture

**Project:** JX-VGPU — Native CPU Virtual GPU & Distributed Compute Engine  
**Status:** Phase 0 Architecture Baseline (Active Implementation: Phase 1)  
**Primary Languages:** Rust (Runtime, Memory, Device, Scheduling, APIs) + C++20 (Optimized Compute Kernels) via C ABI  
**Primary Targets:** Windows 10/11/Server (`x86_64-pc-windows-msvc`), Linux (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`), WSL2  

---

## 1. Architectural Principles & Non-Negotiable Invariants

1. **Honest Hardware Abstraction**: JX-VGPU creates *software-defined virtual compute devices* backed by physical CPU cores and host System RAM. It MUST distinguish explicitly between:
   - `PhysicalGpu` (future hardware backend)
   - `VirtualCpuCompute` (local native CPU virtual device)
   - `CpuExecutionWorker` (internal worker thread bound to physical/logical cores)
   - `DistributedRemoteWorker` (remote node over authenticated TLS transport)
2. **Never Fabricate Capabilities**:
   - Virtual device memory is always explicitly reported as `HostSystemRam`, never as physical VRAM.
   - Hardware metrics that cannot be queried from the OS/CPU (e.g., thermal sensors or cache sizes on restricted VMs) MUST be reported as `Unavailable` / `None`, never estimated or hardcoded.
   - Unsupported instructions (e.g., AVX-512 on an AVX2-only CPU) MUST NEVER be executed. All SIMD paths use runtime feature detection (`CPUID`/`XGETBV` on x86_64, `getauxval`/`HWCAP` on aarch64) with a deterministic scalar fallback.
   - CUDA/OpenCL/Vulkan compatibility MUST NOT be advertised unless a validated compatibility layer exists.
3. **Decoupled Runtime**: The runtime has zero direct dependency on JXAI, ClideOS, or BridgeAI. Integrations consume the versioned public Rust SDK, C ABI, C++ SDK, or Python bindings.
4. **Deterministic Resource Governance**: Multiple virtual devices share a host-level `ResourceGovernor` that tracks reserved CPU thread slots and virtual RAM budgets to prevent oversubscription and OOM crashes.

---

## 2. Layered System Architecture

```text
+-------------------------------------------------------------------+
|               External Applications / JXAI / CLI                  |
+-------------------------------------------------------------------+
|       JX-VGPU SDK (Rust API | C ABI | C++ SDK | Python/PyO3)      |
+-------------------------------------------------------------------+
|                        Virtual GPU API                            |
+-------------------------------------------------------------------+
|                       Runtime Manager                             |
|  +-----------------+ +-----------------+ +---------------------+  |
|  | Device Manager  | | Memory Manager  | | Resource Governor   |  |
|  | (Module B)      | | (Module C)      | | (CPU/RAM Quotas)    |  |
|  +-----------------+ +-----------------+ +---------------------+  |
|  +-----------------+ +-----------------+ +---------------------+  |
|  | Command Queue   | | Kernel Dispatch | | Workload Scheduler  |  |
|  | (Phase 2)       | | (Module D/E)    | | (Module F)          |  |
|  +-----------------+ +-----------------+ +---------------------+  |
+-------------------------------------------------------------------+
|              Higher-Level Compute Subsystems                      |
|  +---------------------------+ +-------------------------------+  |
|  | Tensor Engine (Module G)  | | AI Inference Engine (Module H)|  |
|  +---------------------------+ +-------------------------------+  |
+-------------------------------------------------------------------+
|                    CPU Compute Backend                            |
|  [Scalar]  [SSE2/4.2]  [AVX/AVX2+FMA]  [AVX-512]  [NEON/SVE]     |
|       (Rust Runtime Dispatch  <--- C ABI --->  C++20 Kernels)     |
+-------------------------------------------------------------------+
|        Hardware Discovery (Module A)  +  Host OS / CPU / RAM      |
+-------------------------------------------------------------------+

Future Extension (Phase 7):
    Distributed Coordinator ---> mTLS Transport ---> Remote CPU Workers
```

---

## 3. Workspace & Crate Dependency DAG

To enforce clean boundaries and incremental compilation, the Rust workspace is structured as an acyclic directed graph:

| Crate / Directory | Phase | Responsibility | Allowed Internal Dependencies |
| --- | --- | --- | --- |
| `cpp/` (`jxvgpu_kernels`) | 1+ | C++20 native kernel library + C ABI header (`jxvgpu_kernels_abi.h`) | None (pure C++20 / C11 ABI) |
| `crates/jxvgpu-core` | 1 | Error types, config, Module A (CPU/cache/NUMA/RAM detection), safe C ABI bridge | `cpp/` (via `build.rs`) |
| `crates/jxvgpu-device` | 1 | Module B: `DeviceManager`, `VirtualDevice`, `DeviceProfile`, `DeviceContext`, resource quotas | `jxvgpu-core` |
| `crates/jxvgpu-memory` | 2 | Module C: aligned host RAM allocator, pools, device buffers, tracking, pressure & quotas | `jxvgpu-core`, `jxvgpu-device` |
| `crates/jxvgpu-scheduler` | 2 | Module F: work-stealing executor, queues, policies, affinity, cancellation, timeouts | `jxvgpu-core`, `jxvgpu-device` |
| `crates/jxvgpu-kernels` | 2–3 | Modules D & E: runtime SIMD dispatch, scalar/SIMD/MT vector, matrix, reduction, activations | `jxvgpu-core`, `jxvgpu-memory`, `jxvgpu-scheduler` |
| `crates/jxvgpu-tensor` | 4 | Module G: `Tensor`, `Shape`, `Strides`, `DType`, broadcasting, layout, ops | `jxvgpu-core`, `jxvgpu-memory`, `jxvgpu-kernels` |
| `crates/jxvgpu-ai` | 5 | Module H: GGUF loader, transformer ops, RoPE, RMSNorm, KV cache, quantized matmul | `jxvgpu-core`, `jxvgpu-tensor`, `jxvgpu-kernels` |
| `crates/jxvgpu-runtime` | 1+ | Top-level runtime facade, lifecycle, `DoctorReport` diagnostics | Active subsystem crates |
| `crates/jxvgpu-monitor` | 6 | Real-time telemetry, counters, terminal monitor UI | `jxvgpu-core`, `jxvgpu-runtime` |
| `crates/jxvgpu-api` | 6 | Versioned public SDK, C ABI exports, C++/Python bindings | `jxvgpu-runtime`, `jxvgpu-tensor`, `jxvgpu-ai` |
| `crates/jxvgpu-cli` | 1+ | `jxvgpu` executable (`doctor`, `device`, `config`, `benchmark`, `monitor`, `server`) | `jxvgpu-runtime`, `jxvgpu-core`, `jxvgpu-device` |
| `distributed/` | 7 | Coordinator, worker daemon, mTLS transport, allowlisted task protocol | `jxvgpu-runtime` |

---

## 4. Subsystem Architecture Designs

### 4.1 Module A — CPU Hardware Detection (`jxvgpu-core::cpu`)

Detects live hardware characteristics at runtime without assumptions:
- **Architecture & OS**: `x86_64`, `aarch64`, Windows/Linux/macOS.
- **CPU Brand & Vendor**: x86_64 `CPUID` leaves `0x00000000` and `0x80000002..=0x80000004`; Linux `/proc/cpuinfo` fallback on non-x86.
- **Core Topology & SMT**:
  - Windows: `GetLogicalProcessorInformationEx(RelationProcessorCore)` to count exact physical cores, logical processors, and detect SMT/Hyper-Threading (`Flags & LTP_PC_SMT`).
  - Linux: `/sys/devices/system/cpu/cpu*/topology/{core_id,physical_package_id}` with `/proc/cpuinfo` fallback.
- **ISA / SIMD Feature Detection**:
  - x86_64: Rust `std::arch::is_x86_feature_detected!` (which validates both `CPUID` and OS `XGETBV`/OSXSAVE state so AVX/AVX-512 registers are confirmed OS-enabled).
  - aarch64: `std::arch::is_aarch64_feature_detected!` (`neon`, `fp16`, `dotprod`, `sve`).
- **Cache Hierarchy**:
  - Windows: `GetLogicalProcessorInformationEx(RelationCache)` aggregating L1i, L1d, L2, L3 sizes and line sizes.
  - Linux: `/sys/devices/system/cpu/cpu0/cache/index*`.
- **NUMA Topology**:
  - Windows: `GetNumaHighestNodeNumber`.
  - Linux: `/sys/devices/system/node/node*`.
- **System Memory**:
  - Windows: `GlobalMemoryStatusEx` (`ullTotalPhys`, `ullAvailPhys`).
  - Linux: `/proc/meminfo` (`MemTotal`, `MemAvailable`).
- **Frequency & Affinity**:
  - Best-effort OS query (`Option<u64>` MHz) and affinity API availability flag.

### 4.2 Module B — Virtual Device Manager (`jxvgpu-device`)

- Manages lifecycle of virtual devices (`JX-VGPU-CPU-0`, `JX-VGPU-CPU-1`, ...).
- Enforces **host-level resource reservations**:
  - Default maximum host RAM budget across all virtual devices is capped at `75%` of detected `available_ram` (configurable up to `85%`, never `100%`).
  - Total committed worker threads across virtual devices cannot exceed `logical_cores` unless explicit oversubscription override is opted in by configuration (and flagged in capabilities).
- Provides **isolated `DeviceContext`s** with per-context quotas and deterministic cleanup on drop.
- Tracks device state (`Uninitialized`, `Ready`, `Busy`, `Degraded`, `Destroyed`) and exposes health probes.

### 4.3 Module C — Virtual GPU Memory Engine (Planned: Phase 2)

- Aligned host RAM allocations (default 64-byte cache-line / AVX-512 alignment; optional 4096-byte page alignment for large tensors).
- Segregated size-class memory pools (small/medium slab pools + large direct aligned allocations) to reduce allocator contention and fragmentation.
- Explicit logical operations: `allocate`, `free`, `copy`, `fill`, `map`, `unmap`, `synchronize`.
- Reference-counted buffer handles (`Arc<BufferInner>`) with atomic allocation tracker, per-device quota enforcement, memory pressure levels (`Normal`, `Elevated`, `Critical`), and graceful `JxError::OutOfMemory` recovery without panicking.

### 4.4 Modules D & E — Compute Kernels & SIMD Dispatch (Planned: Phases 2–3)

- Portable binaries compiled with baseline ISA (`x86_64` SSE2, `aarch64` NEON) plus per-ISA compilation units in C++20 (`/arch:AVX2`, `/arch:AVX512` on MSVC; `-mavx2 -mfma`, `-mavx512f -mavx512dq -mavx512bw -mavx512vl` on GCC/Clang).
- Runtime dispatch table resolved once at runtime initialization (and overridable for testing/benchmarking via `IsaOverride`).
- Workload-size-aware dispatch thresholds (calibrated via Criterion & Google Benchmark):
  - Small workloads (`N < T_simd_mt`): single-threaded SIMD to avoid thread-pool wakeup latency.
  - Medium/large workloads: cache-blocked parallel SIMD (e.g., GotoBLAS-style L1/L2/L3 tiled GEMM with micro-kernels).
- Strict tail handling for non-multiple-of-vector-width lengths and unaligned inputs.

### 4.5 Module F — Parallel Execution Engine (Planned: Phase 2)

- Scoped thread pool per execution policy (`Throughput`, `Latency`, `Balanced`, `EnergyConscious`) backed by Rayon / Crossbeam work-stealing queues.
- Bounded command queues with backpressure (`QueueFull`), priority levels, cooperative cancellation tokens, and execution timeouts.
- Optional OS thread affinity pinning where supported and beneficial.

### 4.6 Modules G & H — Tensor & AI Inference Engine (Planned: Phases 4–5)

- `Tensor` with explicit `Shape`, `Strides`, `DType` (`F32`, `F16`, `BF16`, `I8`, `I4`, quantized block formats), contiguous/strided views, and NumPy-style broadcasting validation.
- AI backend focused on CPU LLM inference: GGUF parser/validator, RMSNorm, RoPE, grouped-query attention, KV cache, quantized matmul (`Q4_0`, `Q4_K`, `Q8_0` after accuracy verification), benchmarked directly against `llama.cpp`.

### 4.7 Distributed Compute Architecture (Planned: Phase 7)

- Coordinator + Worker daemon over mutual TLS (mTLS) with signed worker identities.
- Explicit serialized task graph (coarse-grained partitioned ops only; never raw pointers or fake shared memory).
- Allowlisted kernel registry only — zero arbitrary remote code execution.
- Heartbeats, health checks, lease expiration, and automatic work reassignment on worker disconnect.

---

## 5. Rust / C++20 Interoperability Contract

See [rust-cpp-c-abi.md](docs/architecture/rust-cpp-c-abi.md) for the complete C ABI specification. Key rules:
- Pure `extern "C"` boundary with fixed-width integer types (`uint32_t`, `uint64_t`, `size_t`) and `#[repr(C)]` POD structs.
- No C++ exceptions may cross the ABI boundary; every function returns `jxvgpu_status_t` (`int32_t`).
- Explicit ABI semantic versioning (`JXVGPU_ABI_MAJOR`, `JXVGPU_ABI_MINOR`, `JXVGPU_ABI_PATCH`) verified at runtime startup.
- Caller owns all memory buffers; kernels never silently allocate/leak across FFI boundaries.

---

## 6. Technical Risk Register

| Risk | Severity | Impact | Mitigation |
| --- | --- | --- | --- |
| Illegal instruction (`SIGILL` / `0xC000001D`) on older CPUs | Critical | Process crash | Separate translation units per ISA + runtime CPUID/OSXSAVE check + mandatory scalar fallback + CI test forcing scalar mode |
| Thread oversubscription (Rayon + OpenMP + OpenBLAS fighting for cores) | High | Severe throughput collapse | Single host `ResourceGovernor`, strict thread-cap enforcement, disable nested parallelism in math libraries |
| FFI UB / buffer overrun across Rust <-> C++ | Critical | Memory corruption / CVE | Validate null pointers, lengths, strides, and alignment in Rust *and* C++; run ASan/UBSan in CI |
| Poor GEMM performance vs OpenBLAS / llama.cpp | High | Fails product goals | Cache-blocked micro-kernels + optional feature-gated BLAS/oneDNN backend + mandatory comparative benchmarks |
| Host OOM from aggressive virtual VRAM allocation | High | System instability | Hard default 75% available RAM cap, explicit budget tracking, graceful `OutOfMemory` error path |
| Cross-platform compiler divergence (MSVC vs Clang vs GCC SIMD flags) | Medium | Build breakage | Unified CMake + `cc` build config with compiler-specific ISA flag matrices tested in GitHub Actions |
| Network latency dominating distributed compute | Medium | Negative speedup | Coarse-grained task partitioning only; local-vs-remote cost estimator before dispatching remotely |
