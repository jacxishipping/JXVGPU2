# Contributing to JX-VGPU

## Engineering Rules

1. **No Fabricated Capabilities or Numbers**: Never report virtual host RAM as physical VRAM, never fabricate hardware metrics or benchmark numbers, and never advertise GPU API compatibility until validated.
2. **Runtime ISA Safety**: Never emit or execute CPU instructions without runtime CPUID/HWCAP verification and a deterministic scalar fallback.
3. **FFI Hygiene**: All `extern "C"` boundaries must validate pointers, bounds, and alignment on both sides and prevent C++ exceptions from unwinding into Rust.
4. **Test & Verify Every Milestone**:
   - `cargo fmt --check`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --workspace`
   - Standalone C++20 CMake build & `ctest` (`cmake -S . -B build-cpp && cmake --build build-cpp && ctest --test-dir build-cpp --output-on-failure`)
5. **Benchmark Before Accepting Optimizations**: Any SIMD or parallel optimization must include reproducible benchmarks and numerical accuracy checks against the scalar reference.
