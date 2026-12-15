# JX-VGPU Security Policy & Threat Model

## 1. Security Architecture Principles

1. **Memory-Safe Core**: All orchestration, device management, configuration parsing, scheduling, and network control logic is written in safe Rust.
2. **Minimal, Audited `unsafe` Surface**: `unsafe` is strictly isolated to:
   - OS hardware introspection FFI calls (`jxvgpu-core::cpu`).
   - C ABI kernel invocations (`jxvgpu-core::ffi` and `jxvgpu-kernels`).
   - Aligned host memory allocation (`jxvgpu-memory` in Phase 2).
3. **Defense-in-Depth at the C++ Boundary**:
   - Rust validates slice bounds, alignment, and non-overflowing tensor dimensions before calling C++.
   - C++ re-validates null pointers, lengths, and overflow before touching memory, and catches all exceptions so UB cannot unwind across `extern "C"`.

## 2. Threat Model

| Threat Category | Attack / Failure Vector | Mitigation |
| --- | --- | --- |
| **Memory Corruption (FFI)** | Out-of-bounds read/write or null dereference in C++ kernels | Dual Rust+C++ validation, explicit byte-length checks, ASan/UBSan test matrix in CI |
| **Integer Overflow** | Malicious tensor shape (`dim0 * dim1 * dtype_size`) wraps `usize` causing undersized allocation | Mandatory `checked_mul` / `checked_add` for all shape, stride, and buffer size arithmetic |
| **Host Resource Exhaustion (DoS)** | Virtual devices reserving 100% of host RAM or spawning unbounded worker threads | Hard host-level RAM cap (default 75% available RAM, max 85%), bounded queues with backpressure, thread budget governor |
| **Illegal Instruction Crash** | Executing AVX2/AVX-512 on unsupported CPU or OS without XSAVE | Runtime CPUID + XGETBV detection, isolated ISA translation units, guaranteed scalar fallback |
| **Distributed RCE (Phase 7)** | Malicious coordinator or worker executing arbitrary code over the network | No arbitrary code execution; allowlisted built-in kernel IDs only; strict schema deserialization |
| **Distributed MITM / Impersonation (Phase 7)** | Unauthorized node joining cluster or eavesdropping on tensor payloads | Mandatory TLS 1.3 + mutual TLS (mTLS) with signed worker identities, authorization policies, and audit logs |
| **Supply Chain Compromise** | Compromised crates or C++ dependencies | Minimal dependency tree, `Cargo.lock` committed, `cargo audit` & license scanning in CI, SBOM + signed release artifacts |

## 3. Secure Defaults

- Virtual memory budget defaults to a conservative fraction of *available* host RAM, never total physical RAM.
- Thread oversubscription is disabled by default.
- Distributed networking (Phase 7) binds to loopback (`127.0.0.1`) by default and requires explicit mTLS credentials for remote binding.

## 4. Reporting Vulnerabilities

Please report suspected security vulnerabilities privately to the repository maintainers before public disclosure, including reproduction steps, affected version/commit, and host architecture details.
