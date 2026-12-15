# JX-VGPU Benchmarking Guide

## 1. Reproducibility Rules

All benchmarks MUST be run in `--release` mode on an otherwise quiet host and capture:
- Host CPU model, core topology, detected SIMD ISA set, cache hierarchy, and RAM capacity (included automatically in `jxvgpu benchmark --json`).
- Compiler & ABI profile (`jxvgpu doctor` confirms `profile=release`).
- Warmup iterations, measured iterations, absolute throughput (`GB/s`, `GFLOP/s`, `tok/s`), speedup over Scalar 1T, and `max_abs_error_vs_ref`.

## 2. Running the Built-in Benchmark Suite

```bash
# Run full suite (Vector + Norm/Activation + MatMul + Tensor + AI LLM)
cargo run --release -p jxvgpu-cli -- benchmark

# Machine-readable JSON output for historical regression tracking
cargo run --release -p jxvgpu-cli -- benchmark --json > benchmark_results.json

# Targeted workloads with custom dimensions
cargo run --release -p jxvgpu-cli -- benchmark vector --elements 4194304
cargo run --release -p jxvgpu-cli -- benchmark norm --elements 262144
# Norm/activation parallel-row cases are included automatically when N >= 1,048,576
# (ROW_MT_THRESHOLD_ELEMENTS); below that they stay single-threaded by design.
cargo run --release -p jxvgpu-cli -- benchmark norm --elements 1048576
cargo run --release -p jxvgpu-cli -- benchmark matmul --dim 512
cargo run --release -p jxvgpu-cli -- benchmark tensor --batch 2 --seq 128 --hidden 256
cargo run --release -p jxvgpu-cli -- benchmark ai --layers 2 --hidden 256 --prompt-len 16 --gen-tokens 8
```

## 3. Saving and Comparing Runs

`--save` writes the full JSON report (host metadata included) and `--compare` diffs a new run
against a saved baseline, so performance claims are reproducible instead of hand-copied.
Both flags belong to `benchmark` itself, before the subcommand:

```bash
# Save a baseline from the full suite
cargo run --release -p jxvgpu-cli -- benchmark --save baseline.json

# Re-run later and print per-case latency/throughput deltas
cargo run --release -p jxvgpu-cli -- benchmark --compare baseline.json

# Machine-readable comparison (baseline, current, deltas, missing_from_current)
cargo run --release -p jxvgpu-cli -- benchmark --compare baseline.json --json

# Works with targeted workloads too
cargo run --release -p jxvgpu-cli -- benchmark --save matmul.json matmul --dim 512
cargo run --release -p jxvgpu-cli -- benchmark --compare matmul.json matmul --dim 512
```

Cases are matched by `(workload, backend_label, dimensions)`. A baseline case missing from the
current run is listed rather than silently dropped, and the comparison prints a warning when the
host (`cpu_model` / `architecture`) differs from the baseline, because then the deltas mix host
and code changes. Only compare runs from the same host and thread configuration.

## 4. External Baseline Comparisons

To compare JX-VGPU fairly against external engines (OpenBLAS, BLIS, oneDNN, `llama.cpp`):
1. Pin identical thread counts (`--max-threads` / `OPENBLAS_NUM_THREADS` / `llama-bench -t`).
2. Use identical matrix shapes / GGUF quantization (`Q8_0`, `Q4_0`) and context lengths.
3. Verify numerical agreement against the Scalar FP32/FP64 reference before accepting any speedup.

See [PERFORMANCE.md](PERFORMANCE.md) for the measured Phase 3–5 reference numbers recorded on the Xeon Platinum 8259CL host.
