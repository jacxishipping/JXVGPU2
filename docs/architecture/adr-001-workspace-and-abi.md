# ADR-001: Hybrid Rust Runtime + C++20 Kernel Library via C ABI

**Status:** Accepted  
**Date:** 2026-12-13  

## Context

JX-VGPU requires both:
1. Memory-safe, concurrent systems orchestration (device management, virtual memory budgets, work-stealing scheduling, CLI, APIs, and future distributed mTLS networking).
2. Deterministic, low-level SIMD compute kernels with fine-grained control over ISA-specific compiler flags (`-mavx2 -mfma`, `/arch:AVX512`, NEON intrinsics) across MSVC, Clang, and GCC.

## Decision

- Implement the runtime, hardware discovery, device manager, memory manager, scheduler, tensor metadata, monitoring, CLI, and distributed networking in **Rust** (workspace under `crates/`).
- Implement performance-critical numerical compute kernels in **C++20** (`cpp/`) behind a versioned **C11 ABI** (`cpp/include/jxvgpu_kernels_abi.h`).
- Support two synchronized build paths:
  1. `cargo build` / `cargo test` compiles `cpp/` automatically via `crates/jxvgpu-core/build.rs` (using the `cc` crate) for frictionless developer workflow.
  2. Top-level `CMakeLists.txt` builds `jxvgpu_kernels` and C++ unit tests (`cpp/tests/`) directly with MSVC/Clang/GCC and sanitizers (ASan/UBSan).

## Consequences

- **Positive**: Safe Rust ownership guards all lifecycle, quotas, and API edges; C++20 unlocks mature cross-compiler SIMD intrinsics and standalone C++ benchmarking/sanitizer runs.
- **Negative**: Every FFI function must be explicitly audited for null pointers, bounds, overflow, and zero exception unwinding.
- **Mitigation**: All `unsafe` FFI calls are encapsulated inside a single audited module (`jxvgpu-core::ffi`) with precondition checks on both sides of the boundary.
