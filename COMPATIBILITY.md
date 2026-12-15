# JX-VGPU Compatibility Matrix & Platform Boundaries

## 1. Explicit Capability Distinction

JX-VGPU strictly separates four distinct engineering domains and never conflates them:

| Domain | Description | JX-VGPU Status |
| --- | --- | --- |
| **A. Native CPU Compute Backend** | Executes parallel numerical, tensor, and AI workloads on host CPU cores + System RAM through the JX-VGPU virtual device runtime. | **Primary Core Capability (Phases 1–7)** |
| **B. GPU API Compatibility Layer** | Translating third-party GPU compute APIs (OpenCL, SPIR-V compute, selected CUDA subset) onto JX-VGPU. | **Not implemented** (Research planned for Phase 8; NEVER advertised until validated) |
| **C. Software Graphics Renderer** | Rasterizing Direct3D/OpenGL/Vulkan graphics pipelines on CPU (e.g., Mesa llvmpipe). | **Out of scope for core compute runtime** (Phase 8 research only) |
| **D. Physical GPU Passthrough** | Direct access to physical NVIDIA/AMD/Intel GPU hardware & VRAM. | **Future heterogeneous backend** (Post-core CPU engine) |

> **Important Limitation**: Creating a JX-VGPU virtual device does **not** make a physical NVIDIA or AMD GPU appear to existing CUDA/DirectX/Vulkan applications. Applications must target the JX-VGPU API (or a future explicitly validated compatibility layer).

## 2. Operating System & Architecture Support

| Platform | Architecture | Build Toolchain | Status |
| --- | --- | --- | --- |
| Windows 10 / 11 / Server | `x86_64` | Rust MSVC + MSVC C++20 / CMake | **Primary Target (Active in Phase 1)** |
| Linux (Native & WSL2) | `x86_64` | Rust GNU + GCC/Clang C++20 / CMake | **Primary Target (Supported in Phase 1 code; CI planned Phase 9)** |
| Linux | `aarch64` | Rust GNU + GCC/Clang C++20 | **Validated natively on aarch64 Linux (Phase R3, 2026-12-15) and under QEMU; physical ARM board validation pending** |
| macOS | `aarch64` / `x86_64` | Rust + Apple Clang | **Future Target** |

> **ARM64 caveat:** the `aarch64` entry was first validated by cross-compiling with `aarch64-linux-gnu-g++` and running the Rust workspace suite and the C++20 ABI/CTest suite through QEMU user-mode emulation on an x86_64 host. It has since been executed natively on an aarch64 Linux host (full workspace suite, C++ ABI, SDKs, CLI and benchmarks - see `DEVELOPMENT_STATUS.md` Session 14 and `PERFORMANCE.md` §8). NEON numerical parity and native execution are proven; NEON performance on a physical ARM board is still unmeasured, and no claim of ARM GPU-equivalent capability is made. Physical aarch64 board validation remains open (RW-01).

## 3. Data Type Hardware Honesty

- Hardware-native FP16 or BF16 acceleration is ONLY reported when the detected CPU exposes corresponding ISA instructions (`F16C`, `AVX512-FP16`, `AVX512-BF16`, ARM `FP16`/`BF16`).
- Software-emulated FP16/BF16 storage/conversion (when implemented in Phase 4) will always be clearly tagged as software-converted rather than hardware-native.
