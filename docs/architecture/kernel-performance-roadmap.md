# Kernel Performance Roadmap (aarch64)

Status: open work after the 2026-12-15 optimization session. Owner document for the remaining
kernel-level gap against `llama.cpp` / `ACL`. Every number below was measured on the aarch64
container host described in `PERFORMANCE.md` §8.

## 1. Where we are

| Measurement | JX-VGPU | Reference |
| --- | --- | --- |
| `stories15M` Q4_0 decode, 1T | ~1460 tok/s | `llama.cpp` ~1553 (0.94x) |
| `stories15M` Q4_0 decode, 16T | ~1040 tok/s | `llama.cpp` ~2234 |
| 3B Q8_0 decode, 1T | 5.3 tok/s | `llama.cpp` 7.2 (0.74x) |
| 3B Q8_0 decode, 8T pinned | ~30 tok/s | `llama.cpp` 52.5 @16T |
| 3B prefill, 101-token prompt, 4T | ~25 tok/s | `llama.cpp` ~19 (we lead) |
| Matmul 512³, 1T | 22.5 GFLOP/s | ACL `NEGEMM` 80.2 |
| Matmul 512³, 16T | 167-226 GFLOP/s | - |
| 3B effective weight streaming | ~80-90 GB/s | `llama.cpp` ~180 GB/s |

Microbenchmark (`cpp/bench/kernel_microbench.cpp`, 50.6 MiB Q4_0 weights, 3072 output rows x 3072 in):

| Threads | Kernel GFLOP/s | Kernel GB/s | Streaming ceiling GB/s |
| --- | --- | --- | --- |
| 1 | 31.9 | 9.0 | 29.2 |
| 2 | 62.3 | 17.5 | 57.7 |
| 4 | 121.3 | 34.1 | 112.3 |
| 8 | 217.5 | 61.2 | 155.5 |
| 16 | 310.4 | 87.3 | 154.5 |

The kernel reaches 56% of the pure-streaming ceiling at 16 threads, so it is instruction-bound
rather than memory-bound: reducing work per weight byte still pays. The host's ceiling
(~155 GB/s) matches `llama.cpp`'s effective bandwidth, which confirms the end-to-end gap is
about how much of the ceiling the runtime extracts.

Per-token attribution on 3B Q8_0 at 8T (`JXVGPU_STAGE_TIMERS=1`, 43.4 ms total): FFN 27.0 ms,
qkv 7.7 ms, LM head 4.7 ms, output projection 3.8 ms, attention 0.5 ms.

## 2. Problem statement

Decode is bound by how fast weights can be streamed and multiplied, not by arithmetic width:
~90% of a token is the quantized matvec path, it saturates at 8 threads, and it achieves about
half the effective bandwidth of `llama.cpp`. Single-thread kernel efficiency is also ~0.7x.
Prefill already leads on the 3B, so the remaining work is decode.

## 3. Falsified hypotheses (do not repeat)

These were implemented, measured and reverted; each is recorded in `PERFORMANCE.md` §11/§12:

- Eight-row blocking (register spills): 700 vs 895 tok/s.
- Four-row-interleaved weight repacking: 3B 19.9 vs 23.1 tok/s at 8T.
- FP16 `FMLAL` widening multiply-accumulate for the LM head: 1024 vs 1083 tok/s.
- Software prefetch hints in the four-row loops: 15M 1T 970-1000 vs 1060-1083 tok/s.
- Eight-row blocking for the F16 LM-head matvec: 1120-1143 vs ~1220 tok/s.

Superseded: the Q4_0 residual activation term was removed after per-32 scales made single-term
quantization match `llama.cpp` exactly (+13% 1T decode). Eight-row blocking for the Q4_0 SDOT
matvec is neutral after that change (1229-1243 vs 1203-1240 tok/s), so the simpler four-row
version is kept.

Conclusion: the gap is not addressable by local tweaks inside the current kernel shape.

## 4. Milestones

### M0 - Measurement harness (small) - DONE
Standalone harness shipped as `cpp/bench/kernel_microbench.cpp` (parity check against the scalar
kernel, kernel GFLOP/s and GB/s, and a pure-streaming bandwidth ceiling, 1-16 threads).
- Standalone C++ microbenchmark for the matvec kernels (no Rust, no model): synthetic
  `[rows, in_cols]` Q4_0/Q8_0 weights, 1 to 16 threads, reports GFLOP/s and effective GB/s.
- A pure-streaming reference kernel (read every weight byte, sum) to establish the *pattern's*
  bandwidth ceiling on this host - this distinguishes "kernel is slow" from "this access pattern
  cannot go faster".
- Parity check against the scalar kernel in the same harness.
- Exit: a repeatable command that prints kernel GB/s, GFLOP/s and the streaming ceiling, with
  run-to-run variance recorded (3B end-to-end varies 22-30 tok/s on this shared host, so
  microbenchmarks with tight variance are required for small deltas).

### M1 - Establish the ceiling (small) - DONE
The ceiling table above is the result: ~155 GB/s at 8-16 threads, kernel at 56% of it, so the
next step is instruction-count reduction (M2), not memory-level parallelism.
- Measure the streaming ceiling for 1, 2, 4, 8, 16 interleaved row streams per thread and for
  1-16 threads.
- Decide from data whether the next step is kernel instruction count (if the kernel is well
  below the ceiling) or memory-level parallelism (if the ceiling itself is low).
- Exit: a table of ceiling vs achieved bandwidth per configuration.

### M2 - New GEMV micro-kernel (large, the core work) - DONE (exit criteria met)

Delivered: residual-term removal (+13%), vectorized weight scales (+7%), two-block unrolling
(+11%) - 1083 -> ~1460 tok/s on the 15M 1T benchmark (1.35x, target was 1.3x) with exact greedy
parity on Q4_0 and Q8_0. The full design space (8-row blocking, repacking, FMLAL, prefetch,
interleaved rows, compiler unroll hints) was measured and everything that did not win was
reverted; see the falsified list above.
Design space, to be driven by M1:
1. **Register-blocked rows x blocks**: hold N weight blocks in registers and M rows, e.g. 4 rows
   x 2 blocks, with explicit load scheduling (load next while computing current).
2. **Double-buffered block pipeline**: `vld1q` for block b+1 issued before the SDOTs of block b,
   so loads overlap arithmetic.
3. **Activation-resident loop**: keep the full quantized activation row in registers when
   `in_cols` is small (a 3B row is 96 blocks - too many; a 15M row is 9 blocks - fits), which
   removes all activation reloads for small models.
4. Re-evaluate Q8_0-specific structure: the weight block is 32 int8 + scale, so a row of 32
   bytes is exactly two 16-lane SDOTs; unroll 4 blocks to amortize the scale multiply.
- Keep each experiment behind the existing debug switches and keep only measured wins.
- Exit: a kernel that is at least 1.3x the current one on the 15M 1T benchmark with exact
  greedy parity (`stories15M` Q4_0 and Q8_0 vs `llama.cpp` b13269), and a recorded summary.

### M3 - Integrate and re-baseline (medium) - DONE

All winning kernels are wired through the dispatcher with tier fallbacks, and the full gate set
(fmt, clippy, workspace tests, C++ ABI/CTest, greedy parity, benchmarks) passes on the final build.
- Wire the winning kernel through the dispatcher (all tiers keep a correct fallback).
- Re-run the full gate set: fmt, clippy, tests, ABI tests, parity, benchmarks.
- Exit: parity exact, no gate regressions, `PERFORMANCE.md` updated.

### M4 - Parallel bandwidth (medium) - NEXT

The open problem: 3B decode reaches ~28 tok/s (8T pinned) against `llama.cpp`'s 52.5 (16T), and
the kernel is at 56% of the measured streaming ceiling at 16T. Contiguous row ranges are already
better than interleaved assignment (measured), and core pinning only helps while workers fit the
CPU set. Remaining levers are deeper register tiling of the row loop and memory-level parallelism
inside the kernel.
- With the kernel fixed, re-sweep threads and pinning; measure effective GB/s per thread count.
- Test whether the ceiling is HBM/L3 or worker contention (M1's ceiling table gives the answer).
- Exit: 3B decode >= 40 tok/s at the best thread configuration, documented with the sweep.

### M5 - Close the 3B relative gap (large)
- Re-run the mixed-quant Q4_0 3B model (Q6_K output tensor is the remaining per-element path) and
  the Q8_0 model against `llama.cpp` at matched thread counts.
- Exit: 3B decode >= 0.9x of `llama.cpp` at the same thread count, or a documented reason the
  remaining gap is structural.

### M6 - Overtake criterion (stretch)
- Definition of "beat": decode tok/s strictly greater than `llama.cpp b13269` for the same model,
  host, thread count and greedy settings, recorded in `PERFORMANCE.md`.
- Most plausible routes: continuous batching (we already lead prefill) and the mixed-quant
  Q6_K/Q4_1 paths, where `llama.cpp`'s advantage is smallest in relative terms.

## 5. Guardrails

- Greedy parity is a hard gate for every kernel change; a faster kernel that flips tokens is
  rejected (see the residual-quantization work in `PERFORMANCE.md` §11).
- Every experiment is A/B'd with the same build configuration and reverted if it loses; negative
  results are recorded so they are not retried.
- Never compare log lines across models or runs - use wall clock for long prompts and match
  token counts exactly.
- Report which host, thread count and build each claim comes from.
