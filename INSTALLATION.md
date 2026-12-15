# JX-VGPU Installation, Upgrade & Rollback Guide

## 1. Prerequisites

| Platform | Required Toolchains |
| --- | --- |
| **Windows 10/11/Server (`x86_64`)** | Rust `>= 1.87` (`x86_64-pc-windows-msvc`), Visual Studio Build Tools (C++20 / `cl.exe`), optional CMake 3.20+ & Ninja, optional Python 3.9+ |
| **Linux / WSL2 (`x86_64`, `aarch64`)** | Rust `>= 1.87`, GCC 11+ or Clang 14+ (C++20), `build-essential`, optional CMake 3.20+ & Ninja, optional Python 3.9+ |

> **Portability Guarantee:** Release builds compile isolated per-ISA C++20 translation units (Scalar, AVX2+FMA, AVX-512) and select instructions dynamically at runtime via `CPUID` + `XGETBV`. Binaries will not execute unsupported instructions on older CPUs.

---

### Optional local validation toolchain

The full SDK and C++ test suite uses an isolated Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy setuptools build pytest cmake ninja
```

On Linux/macOS, use `.venv/bin/python` instead. The C++ compiler is still provided by Visual Studio Build Tools on Windows or GCC/Clang on Linux; CMake and Ninja are only needed for the standalone C++ tests.

## 2. Building from Source

```bash
git clone https://github.com/jacxishipping/JXGPU.git
cd JXGPU

# Build release CLI (`jxvgpu`) and C ABI shared library (`jxvgpu_api`)
cargo build --release -p jxvgpu-cli -p jxvgpu-api

# Verify installation and hardware detection
./target/release/jxvgpu doctor
```

On Windows PowerShell:
```powershell
cargo build --release -p jxvgpu-cli -p jxvgpu-api
.\target\release\jxvgpu.exe doctor
```

---

## 3. Installing Portable Release Bundles

To build a portable versioned bundle with SHA-256 checksums:

- **Windows:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/package-release.ps1
  ```
- **Linux / WSL2:**
  ```bash
  bash scripts/package-release.sh
  ```

Verify bundle integrity before deployment:
- **Windows:** `Get-FileHash -Algorithm SHA256 build-release\jxvgpu-*` and compare against `build-release\SHA256SUMS.txt`.
- **Linux:** `sha256sum -c build-release/SHA256SUMS.txt`.

---

## 4. Using Language SDKs

- **Rust:** Add `jxvgpu-api = { path = "crates/jxvgpu-api" }` to your `Cargo.toml`.
- **C / C++20:** Include `bindings/c/jxvgpu.h` or `bindings/cpp/jxvgpu.hpp` and link against `jxvgpu_api.dll.lib` (Windows) or `libjxvgpu_api.so` (Linux).
- **Python 3:** Ensure `jxvgpu_api.{dll,so,dylib}` is built in `target/release/` (or set `JXVGPU_LIB_PATH`), add `bindings/python` to `PYTHONPATH`, and `import jxvgpu`.

---

## 5. Configuration, Upgrades & Rollback

- User configuration is persisted at `~/.jxvgpu/config.json` (`%USERPROFILE%\.jxvgpu\config.json` on Windows) and validated on every startup.
- **Upgrade:** Replace the `jxvgpu` binary and `jxvgpu_api` shared library with the newer release bundle and run `jxvgpu doctor` to verify ABI handshake (`jxvgpu_abi_version`).
- **Rollback:** Keep the previous release directory alongside the new one; restoring the prior binary and shared library requires no destructive schema migration (configuration keys are backward-compatible JSON).
