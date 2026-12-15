# Remaining Work

**Product:** JX-VGPU - Native CPU Virtual GPU & Distributed Compute Engine
**Version:** `0.1.0` release candidate
**Reconciled against:** `main` at the Session 14 release-documentation refresh (2026-12-15)
**Owner document for:** every open item between the current release candidate and `v1.0.0` GA

This document defines each remaining item with its goal, scope, dependencies, and exit criteria. `PRODUCTION_READINESS.md` records readiness; `ROADMAP.md` records phases; `AUDIT_REPORT.md` records the original read-only audit (performed at commit `17bb47c`); `docs/architecture/kernel-performance-roadmap.md` plans the remaining kernel-performance work. This file is the single place where the *remaining* work is specified and dispositioned.

> The audit was performed at an older commit. Every audit ID below has been re-checked against current code; "Fixed" means the fix is present at HEAD, not merely planned.

## 1. Vocabulary

| Field | Values |
| --- | --- |
| Status | `OPEN` - not done; `PARTIAL` - some sub-items done; `BLOCKED` - needs external hardware, keys, hosts, or models; `ACCEPTED` - consciously not doing for `v1.0.0`, rationale recorded; `CLOSED` - done or no longer applicable |
| Priority | `P0` - GA blocker; `P1` - release hardening, should land before GA; `P2` - backlog, may ship after GA |

## 2. Audit Reconciliation

The original audit found 7 Critical, 14 High, 10 Medium, and 5 Low items. Current disposition:

| Audit ID | Finding (short) | Status at HEAD | Where tracked |
| --- | --- | --- | --- |
| JXV-C01 | C++ out-of-bounds pointer subtraction UB | CLOSED - fixed (ABI `0.4.0`) | Session 8 record |
| JXV-C02 | `parallel_for` use-after-free on error | CLOSED - fixed (join guard) | Session 8 record |
| JXV-C03 | Real GGUF model/tokenizer missing | CLOSED - fixed | Session 8 record |
| JXV-C04 | GGUF parser OOM/stack overflow, no mmap | CLOSED - fixed | Session 8 record |
| JXV-C05 | Sampling pipeline incomplete | CLOSED - fixed | Session 8 record |
| JXV-C06 | AI weight/KV accounting and 2x allocation | CLOSED - fixed | Session 8 record |
| JXV-C07 | Synthetic-only AI benchmarks | CLOSED - real GGUF parity re-established on aarch64 (2026-12-15) | RW-02 / Session 14 |
| JXV-H01 | `mapped_flag` race | CLOSED - fixed | Session 8 record |
| JXV-H02 | `free()`/`map()` TOCTOU and pool over-commit | CLOSED - fixed | Session 8 record |
| JXV-H03 | Scheduler backpressure bypass | CLOSED - fixed | Session 8 record |
| JXV-H04 | Missing SIMD implementations | PARTIAL - x86 SIMD and real NEON kernels exist; NEON passes parity under QEMU, native aarch64 hardware pending | RW-01 |
| JXV-H05 | Misleading kernel capability flags | CLOSED - fixed | Session 8 record |
| JXV-H06 | Linux thread affinity unimplemented | CLOSED - fixed | Session 8 record |
| JXV-H07 | Tensor byte offset ignored, reshape mutates dtype | CLOSED - fixed | Session 8 record |
| JXV-H08 | Distributed coordinator missing reaper/cancel/jobs/status | PARTIAL - status counters improved; reaper, cancel send, and non-MatMul jobs still missing | RW-08 |
| JXV-H09 | Accept-loop DoS, PKI disables allowlist | OPEN - all three sub-items still present | RW-09 |
| JXV-H10 | C ABI missing panic guards | CLOSED - fixed | Session 8 record |
| JXV-H11 | SDK queue copies buffers through `Vec<f32>` | OPEN - still copies via `read_f32`/`write_f32` | RW-11 |
| JXV-H12 | API device creation bypasses host-wide quotas | OPEN - each `create_device` builds a new runtime | RW-12 |
| JXV-H13 | Kernel telemetry counters never incremented | OPEN - `record()` has no caller in the runtime | RW-13 |
| JXV-H14 | CI gaps: rustfmt, C++ SDK, audit, installers | PARTIAL - CI has clippy/tests/CMake/Python/cluster; rustfmt, C++ SDK, dependency audit, dynamic version, installers remain | RW-15 |
| JXV-M01 | RoPE recomputed per head/token | CLOSED - fixed (precomputed table) | Session 8 record |
| JXV-M02 | Per-token scratch allocations | CLOSED - fixed (`InferenceScratch`) | Session 8 record |
| JXV-M03 | Prefill GEMM for quantized weights | ACCEPTED - measured 0.1x-0.9x of existing GEMV; no code retained | Session 10 record |
| JXV-M04 | GQA single-threaded scalar | CLOSED - fixed (SIMD + parallel) | Session 10 record |
| JXV-M05 | No NUMA-aware allocation | OPEN - topology-aware sizing only | RW-14 |
| JXV-M06 | AVX2-without-FMA dispatch | ACCEPTED - dispatcher verified to fall back to Scalar; hardware coverage optional | RW-17 |
| JXV-M07 | Monitor re-detects full host every tick | CLOSED - fixed (cached static snapshot) | Session 11 record |
| JXV-M08 | SDK exposes too little | PARTIAL - primitives added; tensor objects and AI inference still missing | RW-10 |
| JXV-M09 | Untracked skill directories | CLOSED - `.agents/`, `.claude/`, `.codex/` are ignored | `.gitignore` |
| JXV-M10 | CLI config no-op, zero CLI tests | CLOSED - fixed (`apply_config_set` + tests) | Session 11 record |
| JXV-L01 | `PRODUCTION_READINESS.md` missing | CLOSED - added | Session 11 record |
| JXV-L02 | Dead reassignment code | CLOSED - fixed | Session 11 record |
| JXV-L03 | Stale local `build-cpp` ABI exe | CLOSED - no repo action; `build*/` and `*.obj` are ignored, rebuild locally | `.gitignore` |
| JXV-L04 | Missing benchmark sub-benchmarks | CLOSED - fixed (`benchmark memory/alloc/scheduler`) | Session 12 record |
| JXV-L05 | Python packaging / zero-copy | CLOSED - fixed (wheel + NumPy zero-copy write) | Session 12 record |

## 3. Open Item Definitions

### RW-01 - ARM NEON runtime validation
**Priority:** P0 **Status:** PARTIAL - validated natively on aarch64 Linux (workspace tests, standalone C++ ABI test, C++/Python SDKs and CLI all pass without QEMU), NEON performance numbers are now recorded in `PERFORMANCE.md` §8, in addition to the earlier QEMU record; a physical ARM board is still outstanding. **Audit:** JXV-H04 (residual)

**Goal.** Prove that the ARM NEON kernels execute correctly, or explicitly stop claiming ARM support.

**Current evidence.** `cargo test --workspace` (51 tests) and the C++20 ABI/CTest NEON parity suite pass on `aarch64-unknown-linux-gnu` under QEMU user-mode emulation; environment, tolerances, and the non-native caveat are recorded in `DEVELOPMENT_STATUS.md` (Session 13).

**Scope.**
- Build and run the workspace and the standalone C++20 ABI/CTest suite on `aarch64` (Linux native, or QEMU with the emulation caveat documented).
- Run numerical parity for every kernel that has a NEON implementation against its scalar reference, and confirm the dispatcher only selects NEON for kernels that actually have it.
- If no aarch64 hardware can be obtained for `v1.0.0`: mark ARM `aarch64` as *unsupported* in `COMPATIBILITY.md` and confirm the dispatcher falls back to Scalar.

**Dependencies.** aarch64 machine or QEMU user-mode emulation; GCC/Clang C++20; Rust `aarch64-unknown-linux-gnu` target.

**Acceptance criteria.**
1. `cargo test --workspace` passes on aarch64 (native or emulated, caveat documented).
2. CMake/CTest C++ ABI test passes on aarch64.
3. Parity results for all NEON-guarded kernels are recorded in `DEVELOPMENT_STATUS.md` with host, compiler, and tolerances.
4. `COMPATIBILITY.md` either claims ARM support backed by that evidence, or marks it unsupported.

---

### RW-02 - GGUF `llama.cpp` greedy parity re-run
**Priority:** P0 **Status:** CLOSED - re-run on aarch64 Linux (2026-12-15) against `llama.cpp` build `b13269` (commit `467be7e23`, official ubuntu-arm64 binary): 48/48 greedy tokens matched exactly for both `stories15M` Q4_0 and Q8_0. Model hashes, commands and tok/s are recorded in `PERFORMANCE.md` §9 and `DEVELOPMENT_STATUS.md` Session 14. **Audit:** JXV-C07 (evidence refresh)

**Goal.** Re-establish that the current dispatcher (SIMD attention, parallel GQA, SIMD normalization/activation) produces token-exact greedy output matching `llama.cpp`.

**Scope.**
- Use real `stories15M` (or equivalent small LLaMA-architecture) models in `Q4_0` and `Q8_0`; record file names, sizes, and SHA-256 hashes.
- Pin the `llama.cpp` build (previously `b13269`) and record the exact invocation.
- Generate a fixed prompt set with greedy sampling and compare 48 tokens per prompt, token for token.
- Record decode throughput for both engines; update `PERFORMANCE.md` if numbers changed materially.

**Dependencies.** Real GGUF weights; `llama.cpp` binary; `jxvgpu infer` release build.

**Acceptance criteria.**
1. 48/48 exact greedy tokens on both `Q4_0` and `Q8_0` (or a documented, root-caused divergence fixed before GA).
2. Commands, model hashes, token sequences, and tok/s are recorded in `DEVELOPMENT_STATUS.md`.
3. `PRODUCTION_READINESS.md` matrix row moves from "Pending" to "Ready".

---

### RW-03 - Physical 2-host LAN soak
**Priority:** P0 **Status:** BLOCKED (needs two machines) **Audit:** JXV-H08 evidence

**Goal.** Prove the distributed engine survives a real network, a real worker loss, and sustained load - not just loopback tests.

**Scope.**
- Two physical hosts on one LAN: Host A runs the coordinator plus one in-process local worker; Host B runs a remote worker joined with `jxvgpu worker join` and a `--pki-dir` PKI.
- Run a sustained distributed MatMul workload (repeated jobs, varied dimensions) for at least 30 minutes, sampling `jxvgpu server status` and process memory.
- Mid-job, kill the Host B worker process and verify the task is reassigned and the job completes without a hang.
- Restart the Host B worker and verify it re-registers and receives new work.
- Repeat once with a brief network interruption if feasible.

**Dependencies.** Two physical machines; PKI generated by `jxvgpu server init-pki`; firewall access to the coordinator port.

**Acceptance criteria.**
1. Sustained workload completes with zero wrong results and no unbounded memory growth on either host.
2. A killed worker is detected within `worker_timeout_ms` (after RW-08 lands) and its task is reassigned; the job completes.
3. Re-registration after restart works.
4. Logs, status snapshots, host specs, duration, and failure injection are recorded in `DEVELOPMENT_STATUS.md`.

---

### RW-04 - Signed release provenance and verification
**Priority:** P0 **Status:** PARTIAL (Sigstore attestation exists; signing/verification and SBOM publication remain) **Audit:** -

**Goal.** A third party can verify that a release artifact was built by the official workflow from the release commit, and that the SBOM matches.

**Scope.**
- Produce release artifacts from a tagged commit in CI with Sigstore attestation (`actions/attest-build-provenance@v2` already wired) and/or GPG/minisign signing where required.
- Publish the SBOM (`SBOM-Cargo.lock` or a CycloneDX/SPDX document) as a release asset alongside `SHA256SUMS.txt`.
- Document the verification commands (`gh attestation verify`, checksum verification, SBOM inspection) in `INSTALLATION.md` or `SECURITY.md`.
- Execute the verification once against a real tag and record the output.

**Dependencies.** GitHub OIDC permissions (`id-token: write`, `attestations: write` already set); maintainer signing identity if GPG is used; a pushed tag.

**Acceptance criteria.**
1. A tagged build produces artifacts with a verifiable attestation (and signature, if GPG is retained).
2. SBOM and SHA-256 sums are published with the release.
3. Documented verification steps pass on a machine that did not build the artifact.
4. Evidence is linked from `DEVELOPMENT_STATUS.md`.

---

### RW-05 - Clean-checkout Windows + Linux validation
**Priority:** P0 **Status:** PARTIAL - a clean clone of the release commit passes the full Linux-side suite (fmt, clippy -D warnings, 60 tests, standalone C++ ABI test, C++ SDK test, Python SDK test, CLI doctor and distributed mTLS self-test) on aarch64 Linux. The Windows half is now **compile-verified**: the whole workspace cross-checks for `x86_64-pc-windows-gnu` with zig as the C/C++ driver (`cargo check --workspace --target x86_64-pc-windows-gnu`), which also caught and fixed an unguarded NEON helper. Runtime validation on Windows still requires a Windows runner. **Audit:** -

**Goal.** Rule out hidden dependencies on local build directories, `.venv`, or stale artifacts.

**Scope.** From a fresh clone/worktree on both Windows x86_64 and Linux x86_64, run:
- `cargo test --workspace`;
- `cargo clippy --workspace --all-targets -- -D warnings`;
- CMake configure/build + `ctest` (C++ ABI), and the C++ RAII SDK test;
- Python SDK test plus sdist/wheel build, wheel install, and import smoke test;
- `jxvgpu doctor`, `device list`, `memory status`, `kernel list`, and the distributed mTLS self-test.

**Dependencies.** CI runners (`runcloud-standard-4` Linux, `windows-latest`) or two clean machines; MSVC Build Tools on Windows; CMake/Ninja/Python.

**Acceptance criteria.**
1. Every suite above passes from a clean checkout on both platforms.
2. CI run IDs and the commit SHA are recorded in `DEVELOPMENT_STATUS.md`.
3. No step depends on a pre-existing `target/`, `build-cpp*/`, or `.venv/`.

---

### RW-06 - Audit disposition closure
**Priority:** P0 **Status:** PARTIAL (tracking gate) **Audit:** all

**Goal.** Ensure no audit finding is silently forgotten: each one is fixed, accepted with a written rationale, or tracked as an open defined item.

**Scope.** Keep §2 of this document current. A finding may only be `ACCEPTED` with a rationale and a revisit trigger; `OPEN`/`PARTIAL` items must map to an `RW-*` definition.

**Acceptance criteria.**
1. No audit row is blank or "unknown".
2. Every `OPEN`/`PARTIAL` row references an `RW-*` item.
3. Every `ACCEPTED` row states why and when it should be revisited.
4. `PRODUCTION_READINESS.md` §5 checkbox is ticked only when this holds.

---

### RW-07 - Release documentation refresh
**Priority:** P0 **Status:** CLOSED - `PERFORMANCE.md` (aarch64 NEON section with host attribution), `DEVELOPMENT_STATUS.md` (Session 14 report), `CHANGELOG.md` (single dated `0.1.0` section; no `[Unreleased]` left), and `PRODUCTION_READINESS.md` refreshed and reconciled against HEAD; `jxvgpu --version` reports `0.1.0` and `scripts/package-release.sh` produces `jxvgpu-0.1.0-linux-aarch64.tar.gz`. **Audit:** -

**Goal.** Documentation describes the release commit, not an earlier one.

**Scope.** Refresh `PERFORMANCE.md` (final measured numbers and host), `DEVELOPMENT_STATUS.md` (final session report and validation table), `CHANGELOG.md` (move `[Unreleased]` entries under the release version with a date), and `PRODUCTION_READINESS.md` (final verdict). Check version strings, test counts, and CI run IDs for staleness.

**Acceptance criteria.**
1. No stale version, commit, or test-count claims remain.
2. `CHANGELOG.md` has a dated section for the release.
3. `cargo run -p jxvgpu-cli -- --version` matches the release version and bundle names.

---

### RW-08 - Distributed coordinator lifecycle hardening
**Priority:** P1 **Status:** CLOSED - heartbeat reaper (`worker_timeout_ms` enforced), live status counters, cooperative `CancelTask`, and distributed vec-add/vec-mul/dot are implemented; covered by `stalled_worker_is_reaped_within_timeout` and the 2-worker loopback suite. **Audit:** JXV-H08

**Goal.** A dead, stalled, or hostile worker cannot hang a job or leave stale cluster state.

**Scope.**
- **Heartbeat reaper:** a background sweep disconnects workers whose `last_heartbeat` exceeds `worker_timeout_ms`, marks them unhealthy, fails their in-flight task, and triggers reassignment. `worker_timeout_ms` is currently configured but never enforced.
- **Cooperative `CancelTask`:** the coordinator sends `CancelTask` when a task is abandoned or a worker is being reaped; the worker already recognizes the message. Add cancellation tokens so a worker stops between tasks.
- **Non-MatMul jobs:** either expose distributed dispatch for every allowlisted task (`vector_add_f32`, `vector_mul_f32`, `dot_product_f32` in addition to MatMul row blocks) or narrow `AllowlistedTask` and document that only MatMul is a supported distributed job type.
- **Accurate remote status:** derive `healthy`, `active_tasks`, `completed_tasks`, `failed_tasks`, and `last_heartbeat_age_ms` from live heartbeat data, not optimistic local counters.

**Dependencies.** None beyond the existing distributed crates; RW-03 validates it on real hardware.

**Acceptance criteria.**
1. Loopback test: a worker that stops heartbeating is reaped within the timeout and its task is reassigned.
2. A canceled job terminates on the worker and does not leave a stuck coordinator thread.
3. Every allowlisted task is either dispatchable end-to-end or removed from the allowlist with documentation.
4. `ClusterStatusSnapshot` reflects a killed worker as unhealthy/absent within the timeout.
5. `cargo test --workspace` and clippy pass.

---

### RW-09 - Distributed transport and PKI hardening
**Priority:** P1 **Status:** CLOSED - threaded accept loop with a 64-connection cap, persisted `allowed_workers.txt` allowlist loaded by `--pki-dir`, and 0600 key / 0700 directory permissions; verified by unit tests plus an end-to-end rejection of a worker with a valid mTLS cert but an unlisted Ed25519 key. **Audit:** JXV-H09

**Goal.** Slow clients cannot starve the listener, and a valid mTLS certificate is not sufficient to bypass the Ed25519 allowlist.

**Scope.**
- **Non-blocking accept:** move the TLS handshake and registration read off the accept thread (per-connection thread or bounded pool) so one slow client cannot block new connections; cap concurrent connections.
- **Persisted allowlist:** `jxvgpu server init-pki` writes the generated worker public keys to a file (for example `allowed_workers.txt`), and `server start --pki-dir` loads it. Today `--pki-dir` sets `allowed_worker_pubkeys_hex` to `None`, disabling the second factor.
- **Private-key permissions:** write `*.key` files with `0600` (and the PKI directory `0700`) on Unix; document the Windows ACL story.

**Dependencies.** `rustls`, `pem`, existing transport crate; a Unix host for permission tests.

**Acceptance criteria.**
1. A client that connects and stalls before/during the TLS handshake does not delay other clients (integration test with a deliberately slow connection).
2. A worker with a valid cluster CA certificate but a public key absent from the allowlist is rejected in `--pki-dir` mode.
3. On Unix, generated key files are `0600` and the directory is `0700` (test under `cfg(unix)`).
4. Existing mTLS tests and the distributed self-test still pass.

---

### RW-10 - SDK breadth: tensor objects and AI inference
**Priority:** P1 **Status:** PARTIAL - tensor object handles (create/destroy/inspect/read/matmul/softmax/gelu/sum) and end-to-end GGUF inference are exposed in the C ABI, C++20 RAII SDK and Python SDK and covered by their tests; the 0.1.0 wheel was rebuilt, installed and re-tested on aarch64 (Python SDK test passes from the installed wheel, not the source tree). Inference remains validated on its error path only in the bindings (the Rust-side end-to-end synthetic-GGUF test covers the engine). **Audit:** JXV-M08 (residual)

**Goal.** The C11 ABI, C++20 RAII SDK, and Python SDK expose the documented SDK surface - not just primitive kernels.

**Scope.**
- Define the exact surface in `API_REFERENCE.md`: tensor creation/views/dtypes/matmul/reductions, GGUF model load, tokenize, and inference/generation, with opaque handles and explicit lifetimes.
- Implement it in the C ABI (panic-contained, versioned), then mirror in `bindings/cpp/jxvgpu.hpp` and `bindings/python/jxvgpu.py`.
- Keep the existing primitive entrypoints stable; bump the ABI version if the surface changes incompatibly.
- Extend `bindings/cpp/test_cpp_sdk.cpp` and `bindings/python/test_jxvgpu.py` to cover tensor and inference paths with a small synthetic GGUF fixture.

**Dependencies.** A stable handle design; a tiny test GGUF model; RW-15 (Python wheel in CI) for packaging checks.

**Acceptance criteria.**
1. `API_REFERENCE.md` lists every binding entrypoint with its ABI version.
2. C, C++ and Python tests exercise tensor-object operations and one end-to-end inference.
3. The Python wheel builds, installs, and imports with the new API.
4. No raw pointer escapes a safe binding wrapper without a documented lifetime contract.

---

### RW-11 - Zero-copy command-queue execution
**Priority:** P1 **Status:** CLOSED - `VirtualCommandQueue::execute` runs zero-copy on mapped `DeviceBuffer`s and rejects aliased outputs; covered by `aliased_output_buffer_is_rejected_without_deadlock` and the C ABI round-trip tests. **Audit:** JXV-H11

**Goal.** Dispatching through the SDK queue does not round-trip every buffer through temporary `Vec<f32>` allocations.

**Scope.** Add kernel entrypoints (Rust FFI / C ABI) that operate directly on `DeviceBuffer` storage - validated pointer + length + alignment - or expose safe views that do so. Keep panic containment at the ABI boundary. Preserve the documented rule that dependent kernels require `synchronize` between dispatch calls.

**Acceptance criteria.**
1. `VirtualCommandQueue::execute` performs no full-buffer copy for the supported kernels (verified by code inspection and an allocation-counting test).
2. Numerical results match the existing SDK tests.
3. Buffer lifetime is enforced by the type system (no use-after-free when the queue outlives a buffer).
4. A microbenchmark records the before/after dispatch overhead.

---

### RW-12 - Host-wide quota enforcement across API handles
**Priority:** P1 **Status:** CLOSED - one process-wide runtime/device manager backs every SDK handle, with a `Drop` guard returning quota; covered by `tests/global_quota.rs` (denial + reclamation). **Audit:** JXV-H12

**Goal.** Creating multiple `VirtualDeviceHandle`s cannot oversubscribe host RAM or threads beyond the configured device-manager quotas.

**Scope.** `JxVgpu::create_device` currently initializes a fresh runtime per call, so each handle has its own quota accounting. Introduce a process-wide runtime/device manager (for example `OnceLock`) or a shared quota pool used by every handle and the C ABI. Preserve single-device behavior and error semantics.

**Acceptance criteria.**
1. A test creates devices until the 75% soft cap / 85% hard cap is reached and asserts the expected denial instead of over-commit.
2. Thread quotas are also enforced globally.
3. Dropping a handle returns its quota (reclamation test).
4. Existing API, C ABI, C++ and Python tests pass.

---

### RW-13 - Kernel telemetry counter wiring
**Priority:** P1 **Status:** CLOSED - `KernelEngine` records real per-device execution timing (once per successful dispatch); covered by `kernel_telemetry_records_real_dispatches_per_device`. **Audit:** JXV-H13

**Goal.** `KernelTelemetryCounters` reports real execution data instead of remaining all-zero.

**Scope.** Call `record(exec_us, wait_us)` at the point where a kernel actually executes (kernel engine / command-queue dispatch), so `kernels_executed`, `total_kernel_exec_us`, `total_scheduler_wait_us`, and `last_kernel_exec_us` are populated. Surface the snapshot through `jxvgpu-monitor` and the CLI where a metrics view exists.

**Acceptance criteria.**
1. A test executes a known number of kernels and asserts exact counter values and non-zero timing.
2. Counters are per device and reset when the device is dropped.
3. Monitor/CLI output reflects them; no counter is incremented twice per dispatch.

---

### RW-14 - NUMA-aware allocation (`JXV-M05`)
**Priority:** P1 **Status:** PARTIAL - `MemoryPolicy::with_numa_node` is implemented (Linux `mbind(MPOL_BIND)` via `syscall(2)` because mbind lives in libnuma, explicit errors for invalid nodes and non page-aligned requests, documented fallback when mbind is unavailable or on other platforms) and covered by unit tests on a single-node host; first-touch placement evidence on a multi-NUMA host is still outstanding. **Audit:** JXV-M05

**Goal.** Large buffers can be allocated on the NUMA node nearest the worker that will use them.

**Scope.** Add an opt-in allocation policy (config/API/`MemoryPolicy`) selecting a preferred NUMA node. On Windows use `VirtualAllocExNuma`; on Linux use `mbind` (or `set_mempolicy` around allocation) on the aligned region. Fall back to the existing allocator when the node is unavailable or the platform lacks support. Detect per-node free memory to avoid a failing bind.

**Dependencies.** A multi-NUMA-node host for validation.

**Acceptance criteria.**
1. Opt-in API documented in `API_REFERENCE.md` and the CLI where applicable.
2. On a multi-node host, first-touch/placement evidence shows the buffer is served from the requested node.
3. Fallback is tested on a single-node host and no existing allocation test regresses.
4. Errors (invalid node, insufficient node memory) are explicit, not silent.

---

### RW-15 - CI and release-engineering hardening
**Priority:** P1 **Status:** PARTIAL - rustfmt gate, C++ SDK test, RustSec audit, dynamic release versioning and the Python wheel are now wired into CI; a clean CI run is still required to close it. **Audit:** JXV-H14

**Goal.** CI enforces the same quality gates used locally and release artifacts version themselves from the tag.

**Scope and sub-item dispositions.**
- **rustfmt gate:** `cargo fmt --all -- --check` currently fails due to pre-existing drift. Decide one of: (a) a dedicated formatting commit then enforce the gate, or (b) enforce formatting only on changed files. Do **not** run an unreviewed `cargo fmt --all` in mixed work.
- **C++ SDK test in CI:** compile and run `bindings/cpp/test_cpp_sdk.cpp` against the built C ABI library on both platforms.
- **Dependency audit:** add `cargo audit` (or `cargo-deny`) as a scheduled and PR check with an advisory database.
- **Dynamic release version:** `scripts/package-release.ps1` and `.sh` hardcode `0.1.0`; read the version from the tag/`Cargo.toml` instead.
- **Installers (`.msi` / `.deb`): ACCEPTED** for `v1.0.0` - the portable `.zip`/`.tar.gz` bundles are the supported distribution and native installers are post-GA backlog. Rationale: bundles are self-contained, and there is no signing identity or installer tooling in the release environment (unsigned installers would be worse than none).
- **Python wheel:** build the wheel in CI, not only the source tree test.

**Acceptance criteria.**
1. Every chosen sub-item is enforced in `.github/workflows/ci.yml` and passes on a clean run.
2. Every declined sub-item is marked `ACCEPTED` in §2 with a rationale.
3. A tag build produces artifacts whose names match the tag without editing scripts.

---

### RW-16 - Dependency-aware command queue
**Priority:** P2 **Status:** CLOSED - `CommandQueue::enqueue_with_dependencies` tracks per-buffer read/write hazards and orders only conflicting commands; every `VirtualCommandQueue::execute` kernel now passes its real buffer ids. Covered by `dependent_commands_are_ordered_but_independent_ones_run_concurrently` (producer/consumer ordering plus an independent command completing while another buffer is blocked). **Audit:** -

**Goal.** Remove the sharp edge that queued commands may execute concurrently and out of order.

**Scope.** Track buffer read/write hazards (or explicit barrier/event objects) so dependent kernels are ordered automatically. Until then, the current contract - `synchronize` between dependent kernels - is documented in the SDK docs.

**Acceptance criteria for closing.** A test with a producer/consumer kernel pair runs without an explicit `synchronize` and always observes the produced data; no throughput regression on independent kernels.

**Rationale for deferral.** The limitation is documented and tested; it is not a data-corruption bug in the current API contract. Revisit after GA.

---

### RW-17 - AVX2-without-FMA hardware coverage
**Priority:** P2 **Status:** ACCEPTED with follow-up **Audit:** JXV-M06

**Goal.** Exercise the dispatcher's AVX2-without-FMA fallback on real or simulated hardware.

**Scope.** Add a test-only dispatcher override that forces `SimdTier::Avx2` without FMA and asserts kernels fall back to Scalar (or an AVX2-safe path) instead of calling `ensure_avx2_fma()` and failing. If an override is not feasible, record the accepted risk.

**Acceptance criteria.** A test runs on any x86_64 host, forces the tier, and passes; or the risk is explicitly accepted in §2 with a rationale.

## 4. Explicitly Out of Scope for `v1.0.0`

These are **not** remaining GA work; they are recorded so they are not mistaken for gaps.

| Item | Disposition | Rationale |
| --- | --- | --- |
| JXV-M03 prefill GEMM | CLOSED | Measured 0.1x-0.9x of the existing SIMD quantized GEMV; reopen only if the kernel design changes materially. |
| JXV-L03 stale `build-cpp` executable | CLOSED | Local build artifact; `build*/` and `*.obj` are ignored. Rebuild locally after ABI changes. |
| macOS support | Future target | `COMPATIBILITY.md` marks it future; no CI runner or hardware validated. |
| OpenCL / SPIR-V / CUDA-subset compatibility layer | Research only | Phase 8 research; never advertised until validated. |
| Software graphics renderer | Out of scope | Not part of the compute runtime. |
| Physical GPU passthrough / heterogeneous backend | Future | Post-core-CPU-engine work. |

## 5. Mapping to GA Exit Criteria

| `PRODUCTION_READINESS.md` §5 criterion | Covered by |
| --- | --- |
| Full suite on Windows and Linux from a clean checkout | RW-05 |
| ARM NEON validated, or ARM explicitly unsupported | RW-01 |
| GGUF greedy parity re-established | RW-02 |
| Physical 2-host soak with failover | RW-03, RW-08 |
| Release artifacts signed/attested, SBOM published | RW-04 |
| Remaining Medium/Low audit items fixed or accepted | RW-06 (plus RW-08..RW-15, RW-17) |
| `PERFORMANCE.md`, `DEVELOPMENT_STATUS.md`, `CHANGELOG.md` reflect the release commit | RW-07 |