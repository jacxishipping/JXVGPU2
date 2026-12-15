# Phase 8: GPU Compatibility & Interoperability Research Strategy

## 1. Strict Domain Separation

JX-VGPU maintains an unambiguous architectural boundary between four separate engineering domains:

| Domain | Scope | Status in JX-VGPU |
| --- | --- | --- |
| **A. Native CPU Compute Backend** | Executes parallel numerical, tensor, and AI workloads on host CPU cores + System RAM via the JX-VGPU runtime. | **Implemented & Verified (Phases 1–7)** |
| **B. GPU API Compatibility Layer** | Translating third-party GPU compute APIs (OpenCL, SPIR-V compute, selected CUDA runtime subset) onto JX-VGPU queues and kernels. | **Research Only (Phase 8)** — NEVER advertised as supported until passing conformance suites |
| **C. Software Graphics Renderer** | Rasterizing Direct3D/OpenGL/Vulkan graphics pipelines on CPU (e.g., Mesa `llvmpipe`). | **Out of Scope** for JX-VGPU compute runtime |
| **D. Physical GPU Passthrough / Heterogeneous Backend** | Dispatching workloads to physical NVIDIA/AMD/Intel GPUs alongside CPU workers. | **Planned Future Backend** via `DeviceKind::PhysicalGpu` |

> **Core Invariant:** JX-VGPU never disguises a CPU virtual compute device as a physical NVIDIA/AMD GPU and never compromises core runtime stability for superficial API compatibility.

---

## 2. Candidate Compatibility Layers Evaluated

### 2.1 OpenCL CPU Interoperability (Reference: PoCL)
- **Mechanism:** Implement an OpenCL Installable Client Driver (ICD) exposing `CL_DEVICE_TYPE_CPU` backed by `jxvgpu-device`, `jxvgpu-memory`, and `jxvgpu-scheduler`.
- **Kernel Compilation:** Requires LLVM/Clang OpenCL C frontend (`libclang` / SPIR-V backend) to JIT-compile user OpenCL kernels into native x86_64/aarch64 machine code with work-item vectorization (similar to PoCL's whole-function vectorization).
- **Assessment:** **Highest feasibility** among third-party compute standards because OpenCL explicitly recognizes CPU devices (`CL_DEVICE_TYPE_CPU`) and host-backed memory semantics without misrepresenting VRAM.

#### 2.1.1 PoCL inspection (upstream `pocl/pocl`, MIT)

PoCL is a conformant OpenCL 3.0 implementation for CPU and Level Zero GPU targets. Read from the upstream tree:

- **Driver model:** a backend implements `struct pocl_device_ops` (`lib/CL/pocl_cl.h`): command `submit`/`join`/`flush`, event `notify`/`broadcast`/`wait_event`/`update_event`/`free_event_data`, memory `alloc_mem_obj`/`free`/`read`/`write`/`copy`/`map_mem`/`unmap_mem`/SVM allocation, and device init/deinit. Reference backends are `lib/CL/devices/pthread` (CPU), `basic`, `remote`, `proxy`; `almaif`, `tce` and `ttasim` are examples of custom accelerator targets.
- **Kernel compilation:** PoCL compiles OpenCL C with Clang/LLVM (it can also ingest SPIR-V). That external toolchain is the dominant integration cost - far larger than writing a driver.
- **Two ways JX-VGPU could relate to PoCL:**
  1. *ICD only:* ship unmodified PoCL so OpenCL applications run on the CPU. Cheap, but JX-VGPU adds nothing and the user never touches its queues or memory engine.
  2. *JX-VGPU as a PoCL device:* implement `pocl_device_ops` backed by `jxvgpu-scheduler`/`jxvgpu-memory`/`jxvgpu-device`, so OpenCL work-groups execute as JX tasks on virtual devices while PoCL supplies the compiler and conformance tests. This is the interesting option and keeps compatibility code out of the core runtime.
- **Effort:** medium for the driver surface, large for the LLVM-based compiler dependency, large again for conformance. **Recommendation:** research only; if pursued, prototype option 2 modeled on the `pthread` driver with a restricted OpenCL C subset, as a separate feature crate, never advertised until conformance passes.

### 2.2 SPIR-V Compute Shader Translation
- **Mechanism:** Parse binary SPIR-V compute modules (e.g., via `rspirv` / `naga`) and lower structured control flow + storage buffer bindings to LLVM IR or C++20 SIMD kernels executed over `jxvgpu-scheduler`.
- **Assessment:** Clean portable intermediate representation for Vulkan Compute / WebGPU compute shaders, avoiding vendor lock-in while keeping compilation isolated from the runtime core.

### 2.3 Selected CUDA Compatibility Research
- **Mechanism:** API interception (`libcudart` / `libcuda` shim) mapping a strict, documented subset of `cudaMalloc`, `cudaMemcpy`, `cublasSgemm`, and PTX-to-LLVM translation onto JX-VGPU.
- **Risks:** High maintenance burden, complex warp-synchronous semantics (`__shfl_sync`, shared memory bank assumptions), and misleading expectations if applications assume physical GPU throughput or VRAM.
- **Assessment:** **Defer until after OpenCL/SPIR-V**; if ever explored, restrict to explicit opt-in feature flags with clear non-NVIDIA capability reporting.

### 2.4 Software Graphics Rendering (Reference: Mesa `llvmpipe`)
- **Assessment:** Graphics rasterization (shaders, framebuffers, swapchains, windowing) is fundamentally distinct from numerical/AI compute. Applications needing software 3D graphics should use Mesa `llvmpipe` or WARP directly rather than overloading JX-VGPU.

---

## 3. Recommended Execution Priority

1. **Primary:** Mature and stabilize the native versioned **JX-VGPU SDK** (Rust, C11 ABI, C++20 RAII, Python) — already delivered in Phase 6.
2. **Secondary (Future Feature Crate `jxvgpu-compat-opencl`):** Optional OpenCL ICD adapter reporting `CL_DEVICE_TYPE_CPU`.
3. **Tertiary (Future Feature Crate `jxvgpu-compat-spirv`):** SPIR-V compute kernel translator targeting LLVM JIT.
4. **Heterogeneous Expansion:** Add optional physical GPU execution backends (`DeviceKind::PhysicalGpu`) so JX-VGPU can schedule across both CPU virtual devices and physical GPUs under one unified runtime API.
