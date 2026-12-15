# Production Readiness

**Product:** JX-VGPU - Native CPU Virtual GPU & Distributed Compute Engine
**Version assessed:** `0.1.0` (release candidate)
**Last assessed:** 2026-12-15
**Verdict:** **Release candidate - not yet GA.** All automated correctness gates pass on the reference Windows x86_64 host and on aarch64 Linux; the open items below require external hardware, external toolchains, signing keys, or additional SDK work.

This document records what has actually been verified, what has not, and what must be true before a `v1.0.0` declaration. It deliberately distinguishes live evidence from plans.

## 1. Readiness Matrix

| Area | Status | Evidence / Notes |
| --- | --- | --- |
| Rust workspace build | Ready | 15 crates build on Windows x86_64 and on aarch64 Linux (`rustc 1.100.1`); Linux CI recorded green in `DEVELOPMENT_STATUS.md`. |
| Automated tests | Ready | `cargo test --workspace`: 32 suites, 60 passed, 1 ignored, 0 failed on aarch64 Linux (Session 14); all unit, integration, stress, and doctests pass. |
| Strict lints | Ready | `cargo clippy --workspace --all-targets -- -D warnings`: 0 warnings; `cargo fmt --all -- --check` clean. |
| C++20 kernels / ABI handshake | Ready on x86_64 and aarch64 | Scalar, AVX2+FMA, AVX-512 and NEON TUs compile through Cargo and pass numerical parity tests; ABI version handshake is enforced at startup. |
| SIMD dispatch safety | Ready | Runtime detection (`is_x86_feature_detected!` / `is_aarch64_feature_detected!`); AVX2 kernels only selected when FMA is present, NEON only when detected, otherwise Scalar. |
| ARM NEON | Validated on aarch64 Linux | NEON parity passes under QEMU (Session 13) and the full suite passes natively on aarch64 Linux (Session 14 and `REMAINING_WORK.md` RW-05); aarch64 NEON benchmark numbers are in `PERFORMANCE.md` §8. A physical ARM board is still outstanding. |
| Standalone CMake C++ test | Ready on x86_64 | `ctest --test-dir build-cpp-verify`: 1/1 passed with MSVC 19.52, CMake 4.5.1, and Ninja 1.13.2 (2026-12-15). |
| AI inference | Ready (functionally) | GGUF v2/v3 loader, tokenizer, sampler, GQA, KV cache, and transformer tests pass; 48/48 greedy parity vs `llama.cpp b13269` was recorded on real `stories15M` Q4_0/Q8_0 models. |
| AI parity re-run | Ready | Re-run on aarch64 Linux (2026-12-15) against `llama.cpp b13269`: 48/48 exact greedy tokens on real `stories15M` Q4_0 and Q8_0; details in `PERFORMANCE.md` §9. |
| Performance | Ready with caveats | `PERFORMANCE.md` records reproducible before/after numbers; `jxvgpu benchmark memory|alloc|scheduler` reports live bandwidth, allocation, and scheduler overhead; aarch64 NEON numbers and the `llama.cpp` parity/throughput comparison are in §8–§9. AVX2-without-FMA remains unmeasured. |
| Security | Ready for review | Threat model in `SECURITY.md`; mTLS + Ed25519 identities; zero-RCE kernel allowlist; C ABI panic containment. External pentest not performed. |
| Cross-platform CI | Ready (recorded) | GitHub Actions Linux + Windows workflows exist and previously passed; re-run on the release commit is required. |
| Release packaging | Ready (unsigned) | Portable bundles, SBOM, and SHA-256 checksums are scripted; GPG/Sigstore signing requires release keys. |
| Distributed multi-host | **Partially validated** | mTLS, failover, and reassignment are covered by automated loopback tests; a physical 2-host LAN soak is outstanding. |
| Documentation | Ready | 12 required documents plus this readiness record, `AUDIT_REPORT.md`, ADRs, and `DEVELOPMENT_STATUS.md`. |

## 2. Verified Release Gates

These gates passed and are reproducible from the repository:

- `cargo test --workspace`
- `cargo clippy --workspace --all-targets -- -D warnings`
- Numerical parity of all 14 compute kernels against scalar references, including SIMD variants available on the host
- Malformed-GGUF regression tests (no panic/OOM)
- Concurrency and memory stress tests (zero leaked buffers, quota reclamation)
- mTLS handshake rejection of untrusted CAs and tampered worker identities
- Distributed MatMul failover when a worker disconnects
- `jxvgpu doctor` on the packaged Windows release bundle (recorded in `DEVELOPMENT_STATUS.md`)
- `jxvgpu benchmark memory|alloc|scheduler` sub-benchmarks reporting live memory bandwidth, allocation latency, and scheduler overhead
- Python SDK end-to-end test over the C ABI (vector/matmul/activation/normalization primitives)
- Standalone C++20 ABI test via CMake/CTest (1/1) and the C++20 RAII SDK test on Windows MSVC 19.52
- Python SDK sdist/wheel build warning-free, wheel install, and imported-package smoke test

## 3. Open Gates Before GA

Each open gate below is defined in full - scope, dependencies, and acceptance criteria - in REMAINING_WORK.md, which reconciles every audit residual against current HEAD.

| Gate | Why it is open | Exit criterion |
| --- | --- | --- |
| ARM NEON runtime validation | Native aarch64 Linux is validated, but no physical ARM board or NEON perf characterization on real hardware | NEON parity tests pass on a physical aarch64 board (native aarch64 Linux already passes). |
| Physical 2-host LAN soak | Requires two machines | Sustained distributed workload over real network with worker kill/failover, documented in `DEVELOPMENT_STATUS.md`. |
| Signed release provenance | Requires GPG/Sigstore keys | Release artifacts signed/attested in CI with verifiable provenance. |
| SDK breadth (`JXV-M08`, `JXV-L05`) | The Python wheel now builds and installs cleanly, but C/C++/Python still expose only vector, matmul, activation, normalization, and dot primitives; tensor-object operations and AI inference are not exposed | Bindings cover the documented SDK surface and a wheel installs cleanly. |
| NUMA-aware allocation (`JXV-M05`) | Allocation is topology-aware for sizing but not NUMA-bound | Optional NUMA-local allocation path with tests on a multi-node host. |

## 4. Risk Register

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| ARM SIMD path has a latent correctness bug | Medium | High | Run parity suite on aarch64 before advertising ARM support. |
| AVX2-without-FMA or older x86 CPUs hit an unsupported kernel | Low | High | Dispatcher falls back to Scalar; add hardware-in-the-loop coverage. |
| Real-model regression after dispatcher changes | Medium | High | Re-run `llama.cpp` greedy parity on Q4_0 and Q8_0. |
| Distributed failover misbehaves on a real network | Medium | Medium | Two-host soak test with induced disconnects. |
| Release artifacts are unsigned | High | Medium | Add signing/attestation in the release workflow. |
| Sandbox-specific test artifacts hide a clean-checkout failure | Low | Medium | Run CI on the release commit; do not rely on local `build-cpp` outputs. |
| Dependent kernels race because queued commands execute concurrently | Medium | Medium | Documented in `CommandQueue`; tests synchronize between dependent kernels. A dependency-aware queue is the long-term fix. |
| Greedy output diverges from `llama.cpp` on larger models | Medium | Medium | On the 3B Q8_0 model the first ~23 tokens match and then diverge at a point where `llama.cpp`'s own top-2 margin is 0.07 nats; it reproduces on the FP32 NEON path and margins track closely across steps. Treated as expected cross-engine f32 divergence, not a defect; exact parity would require matching `llama.cpp`'s arithmetic. |
| Common community GGUF quants contain unsupported tensor types | Medium | Low | The 3B Q4_0 file needed `Q4_1` (now supported); the loader rejects any remaining type with an explicit error rather than misreading it. Extend support or document conversion guidance as new types appear. |

## 5. GA Exit Criteria

Declare `v1.0.0` only when all of the following are true:

- [ ] The full validation suite passes on Windows x86_64 **and** Linux x86_64 from a clean checkout.
- [ ] ARM NEON parity is validated on aarch64 hardware, or ARM is explicitly marked unsupported in `COMPATIBILITY.md`.
- [x] GGUF greedy parity against `llama.cpp` is re-established on Q4_0 and Q8_0.
- [ ] A physical 2-host distributed soak test passes with failover.
- [ ] Release artifacts are signed/attested and the SBOM is published.
- [ ] Remaining Medium/Low audit items are fixed or explicitly accepted with rationale.
- [x] `PERFORMANCE.md`, `DEVELOPMENT_STATUS.md`, and `CHANGELOG.md` reflect the release commit.

## 6. Support and Rollback

- **Rollback:** Release bundles are self-contained; retain the previous portable bundle and restore it if `jxvgpu doctor` fails on upgrade.
- **Configuration:** A malformed `~/.jxvgpu/config.json` can be repaired with `jxvgpu config set` without initializing a device runtime.
- **Diagnostics:** `jxvgpu doctor --json` reports host, SIMD, memory, tensor, AI, and distributed subsystem health for support tickets.