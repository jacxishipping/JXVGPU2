# JX-VGPU Troubleshooting Guide

## 1. Run `jxvgpu doctor` First

```bash
jxvgpu doctor
jxvgpu doctor --json
```

All active subsystems report `[PASS]`, `[WARN]`, or `[FAIL]` with exact diagnostic context.

## 2. Common Issues & Resolutions

### C++20 Compiler Not Found During `cargo build`
- **Windows:** Install Visual Studio Build Tools with the "Desktop development with C++" workload so `cl.exe` and Windows SDK headers are discoverable by `cc-rs`.
- **Linux:** Install `g++` (GCC 11+) or `clang++` (Clang 14+) via `apt install build-essential`.

### `jxvgpu` Reports `OutOfMemory` on Buffer Allocation
- Virtual device memory is intentionally capped at `75%` of *available* host System RAM by default (hard maximum `85%`) to protect the OS from OOM crashes.
- Inspect active and pooled memory with `jxvgpu memory status`.
- Adjust the fraction within safe bounds using `jxvgpu config set max_host_ram_fraction 0.80` (values `> 0.85` are rejected by design).

### `ResourceLimitExceeded`: Thread Oversubscription Rejected
- By default, total committed threads across virtual devices cannot exceed `logical_cores`.
- Either partition threads explicitly when creating multiple devices or opt in via `jxvgpu config set allow_thread_oversubscription true` (not recommended for compute-bound GEMM).

### Python SDK Cannot Find `jxvgpu_api` Shared Library
- Build the `cdylib` first: `cargo build --release -p jxvgpu-api`.
- Or specify the library path explicitly: `JXVGPU_LIB_PATH=/path/to/libjxvgpu_api.so python bindings/python/test_jxvgpu.py`.

### Distributed Worker Rejected by Coordinator
- Verify both nodes use certificates issued by the same `ClusterPki` CA (mTLS rejects untrusted CAs at the TLS handshake).
- Verify the worker's Ed25519 public key is present in `allowed_worker_pubkeys_hex` and system clocks between coordinator and worker are synchronized within 300 seconds.

### Thermal Sensor Shows `unavailable` in `jxvgpu monitor`
- JX-VGPU never fabricates hardware metrics. Virtual machines and Windows hosts without exposed thermal zone sysfs nodes intentionally report `unavailable`.
