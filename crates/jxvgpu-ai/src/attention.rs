use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;

use crate::model_memory::{ModelMemoryManager, TrackedKvBuffer};
use crate::send_ptr::{SendConstPtr, SendMutPtr};

/// Precomputed Rotary Position Embedding (RoPE) cosine/sine lookup table (`[max_seq_len, rope_dim / 2]`),
/// avoiding `powf` and `sin_cos` inside token decode loops (JXV-M01).
#[derive(Debug, Clone)]
pub struct RopeTable {
    max_seq_len: usize,
    rope_dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    pub fn precompute(max_seq_len: usize, rope_dim: usize, rope_theta: f32) -> JxResult<Self> {
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
            return Err(JxError::InvalidArgument(format!(
                "RoPE rope_dim ({rope_dim}) must be a positive even number"
            )));
        }
        let half = rope_dim / 2;
        let mut inv_freqs = Vec::with_capacity(half);
        for pair in 0..half {
            let freq_exp = (2 * pair) as f32 / (rope_dim as f32);
            inv_freqs.push(1.0f32 / rope_theta.powf(freq_exp));
        }

        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            let p = pos as f32;
            let row = pos * half;
            for pair in 0..half {
                let (s, c) = (p * inv_freqs[pair]).sin_cos();
                cos[row + pair] = c;
                sin[row + pair] = s;
            }
        }
        Ok(Self {
            max_seq_len,
            rope_dim,
            cos,
            sin,
        })
    }

    /// Applies RoPE in-place to `tensor` of shape `[seq_len, num_heads, head_dim]` using precomputed tables.
    pub fn apply_inplace_f32(
        &self,
        tensor: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        start_pos: usize,
    ) -> JxResult<()> {
        if self.rope_dim > head_dim {
            return Err(JxError::InvalidArgument(format!(
                "RoPE rope_dim ({}) exceeds head_dim ({head_dim})",
                self.rope_dim
            )));
        }
        if start_pos + seq_len > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "RoPE position {} exceeds table max_seq_len {}",
                start_pos + seq_len,
                self.max_seq_len
            )));
        }
        if tensor.len() != seq_len * num_heads * head_dim {
            return Err(JxError::InvalidArgument("RoPE buffer size mismatch".into()));
        }

        let half = self.rope_dim / 2;
        for s in 0..seq_len {
            let table_row = (start_pos + s) * half;
            let cos_row = &self.cos[table_row..table_row + half];
            let sin_row = &self.sin[table_row..table_row + half];
            for h in 0..num_heads {
                let base = (s * num_heads + h) * head_dim;
                for pair in 0..half {
                    let cos_a = cos_row[pair];
                    let sin_a = sin_row[pair];
                    let idx0 = base + 2 * pair;
                    let idx1 = idx0 + 1;
                    let x0 = tensor[idx0];
                    let x1 = tensor[idx1];
                    tensor[idx0] = x0 * cos_a - x1 * sin_a;
                    tensor[idx1] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
        Ok(())
    }
}

/// Applies Rotary Position Embeddings (RoPE) in-place to `tensor` of shape `[seq_len, num_heads, head_dim]`.
pub fn apply_rope_inplace_f32(
    tensor: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    start_pos: usize,
    rope_theta: f32,
) -> JxResult<()> {
    if !head_dim.is_multiple_of(2) {
        return Err(JxError::InvalidArgument(format!(
            "RoPE head_dim ({head_dim}) must be even"
        )));
    }
    if tensor.len() != seq_len * num_heads * head_dim {
        return Err(JxError::InvalidArgument(
            "apply_rope_inplace_f32 buffer size mismatch".into(),
        ));
    }

    for s in 0..seq_len {
        let pos = (start_pos + s) as f32;
        for h in 0..num_heads {
            let base = (s * num_heads + h) * head_dim;
            for pair in 0..(head_dim / 2) {
                let freq_exp = (2 * pair) as f32 / (head_dim as f32);
                let inv_freq = 1.0f32 / rope_theta.powf(freq_exp);
                let angle = pos * inv_freq;
                let (sin_a, cos_a) = angle.sin_cos();

                let idx0 = base + 2 * pair;
                let idx1 = idx0 + 1;
                let x0 = tensor[idx0];
                let x1 = tensor[idx1];
                tensor[idx0] = x0 * cos_a - x1 * sin_a;
                tensor[idx1] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
    Ok(())
}

/// Single-copy Key-Value Cache stored directly inside an aligned `DeviceBuffer` (zero double-allocation;
/// automatically frees its `VirtualMemoryEngine` and `ModelMemoryManager` bytes on drop — JXV-C06).
///
/// Layout in buffer (f32 elements):
/// `[layer_0 K (elems_per_layer), layer_0 V (elems_per_layer), layer_1 K, layer_1 V, ...]`
#[derive(Debug)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    elems_per_layer: usize,
    current_seq_len: usize,
    storage: TrackedKvBuffer,
}

impl KvCache {
    pub fn allocate(
        memory_mgr: &ModelMemoryManager,
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> JxResult<Self> {
        let elems_per_layer = max_seq_len
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| JxError::InvalidArgument("KV cache size overflow".into()))?;
        let total_bytes = num_layers
            .checked_mul(elems_per_layer)
            .and_then(|v| v.checked_mul(2 * std::mem::size_of::<f32>()))
            .ok_or_else(|| JxError::InvalidArgument("KV cache byte size overflow".into()))?;

        let storage = memory_mgr.allocate_kv_cache_buffer(total_bytes)?;

        Ok(Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            elems_per_layer,
            current_seq_len: 0,
            storage,
        })
    }

    pub fn current_seq_len(&self) -> usize {
        self.current_seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn allocated_bytes(&self) -> usize {
        self.storage.bytes()
    }

    pub fn reset(&mut self) {
        self.current_seq_len = 0;
    }

    /// Writes `new_tokens` of `k` and `v` (`[new_tokens, num_kv_heads, head_dim]`) for `layer` at `start_pos`
    /// directly into the aligned `DeviceBuffer` with zero auxiliary heap copies.
    pub fn write_layer(
        &mut self,
        layer: usize,
        start_pos: usize,
        new_tokens: usize,
        k_new: &[f32],
        v_new: &[f32],
    ) -> JxResult<()> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument(
                "KV cache layer out of bounds".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(new_tokens)
            .ok_or_else(|| JxError::InvalidArgument("KV cache position overflow".into()))?;
        if end_pos > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache context length exceeded ({end_pos} > {})",
                self.max_seq_len
            )));
        }
        let stride = self.num_kv_heads * self.head_dim;
        if k_new.len() != new_tokens * stride || v_new.len() != new_tokens * stride {
            return Err(JxError::InvalidArgument(
                "KV cache write slice mismatch".into(),
            ));
        }

        let layer_base = layer * 2 * self.elems_per_layer;
        let k_off = layer_base + start_pos * stride;
        let v_off = layer_base + self.elems_per_layer + start_pos * stride;
        let total_f32 = self.num_layers * 2 * self.elems_per_layer;

        let mut guard = self.storage.buffer().map_mut()?;
        // SAFETY: `DeviceBuffer` guarantees >= 64-byte alignment (satisfies `f32` align=4)
        // and exact byte capacity >= `total_f32 * 4`.
        let buf_f32 =
            unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr() as *mut f32, total_f32) };
        buf_f32[k_off..k_off + k_new.len()].copy_from_slice(k_new);
        buf_f32[v_off..v_off + v_new.len()].copy_from_slice(v_new);

        if end_pos > self.current_seq_len {
            self.current_seq_len = end_pos;
        }
        Ok(())
    }

    /// Executes a read-only closure with direct zero-copy `&[f32]` views of `(k_hist, v_hist)`
    /// mapped from the underlying `DeviceBuffer`.
    pub fn with_layer_kv<R>(
        &self,
        layer: usize,
        total_seq_len: usize,
        f: impl FnOnce(&[f32], &[f32]) -> JxResult<R>,
    ) -> JxResult<R> {
        if layer >= self.num_layers {
            return Err(JxError::InvalidArgument(
                "KV cache layer out of bounds".into(),
            ));
        }
        if total_seq_len > self.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "KV cache read exceeds max_seq_len ({total_seq_len} > {})",
                self.max_seq_len
            )));
        }
        let len = total_seq_len * self.num_kv_heads * self.head_dim;
        let layer_base = layer * 2 * self.elems_per_layer;
        let k_start = layer_base;
        let v_start = layer_base + self.elems_per_layer;
        let total_f32 = self.num_layers * 2 * self.elems_per_layer;

        let guard = self.storage.buffer().map()?;
        // SAFETY: `DeviceBuffer` is >= 64B aligned and holds `total_f32` floats.
        let buf_f32 =
            unsafe { std::slice::from_raw_parts(guard.as_ptr() as *const f32, total_f32) };
        f(
            &buf_f32[k_start..k_start + len],
            &buf_f32[v_start..v_start + len],
        )
    }
}

/// Minimum multiply-adds before causal GQA fans out across worker threads.
const ATTENTION_PARALLEL_MIN_WORK: usize = 1 << 16;

/// Minimum multiply-adds per dispatched head chunk (same rationale as
/// `quantized_matmul::MIN_MACS_PER_CHUNK`): during single-token decode each head only touches
/// `total_seq_len * head_dim` multiplies, so splitting heads across workers costs more in task
/// overhead than it saves. Large prefills still partition across all workers.
const MIN_MACS_PER_HEAD_CHUNK: usize = 65_536;

/// Computes causal Grouped-Query Attention (GQA) over cached keys and values.
///
/// Heads are independent, so when a multi-worker executor is supplied the
/// `(query position, query head)` pairs are distributed across worker threads.
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_f32(
    dispatcher: &SimdDispatcher,
    executor: Option<&ParallelExecutor>,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    q_seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> JxResult<()> {
    if num_kv_heads == 0 || head_dim == 0 {
        return Err(JxError::InvalidArgument(format!(
            "GQA requires num_kv_heads > 0 and head_dim > 0 (got {num_kv_heads}, {head_dim})"
        )));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(JxError::InvalidArgument(format!(
            "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )));
    }
    let total_seq_len = start_pos.checked_add(q_seq_len).ok_or_else(|| {
        JxError::InvalidArgument("start_pos + q_seq_len overflows usize".to_string())
    })?;
    let q_elems = q_seq_len
        .saturating_mul(num_q_heads)
        .saturating_mul(head_dim);
    let kv_elems = total_seq_len
        .saturating_mul(num_kv_heads)
        .saturating_mul(head_dim);
    if q.len() < q_elems
        || out.len() < q_elems
        || k_cache.len() < kv_elems
        || v_cache.len() < kv_elems
    {
        return Err(JxError::InvalidArgument(format!(
            "GQA buffer too small: q/out need {q_elems}, k/v need {kv_elems} (q={}, out={}, k={}, v={})",
            q.len(),
            out.len(),
            k_cache.len(),
            v_cache.len()
        )));
    }
    if q_seq_len == 0 {
        return Ok(());
    }

    let gqa_group = num_q_heads / num_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let heads = q_seq_len * num_q_heads;
    let work = heads * total_seq_len * head_dim;
    let use_parallel =
        executor.is_some_and(|e| e.num_workers() > 1) && work >= ATTENTION_PARALLEL_MIN_WORK;

    if let (true, Some(exec)) = (use_parallel, executor) {
        let pq = SendConstPtr::new(q.as_ptr());
        let pk = SendConstPtr::new(k_cache.as_ptr());
        let pv = SendConstPtr::new(v_cache.as_ptr());
        let pout = SendMutPtr::new(out.as_mut_ptr());
        let disp = dispatcher.clone();
        let per_head_macs = total_seq_len.saturating_mul(head_dim).max(1);
        let min_heads = MIN_MACS_PER_HEAD_CHUNK.div_ceil(per_head_macs);
        let chunk = heads.div_ceil(exec.num_workers() * 2).max(1).max(min_heads);

        exec.parallel_for(heads, chunk, move |h_start, h_end| {
            let mut scores = vec![0.0f32; total_seq_len];
            let mut probs = vec![0.0f32; total_seq_len];
            for h in h_start..h_end {
                let sq = h / num_q_heads;
                let qh = h % num_q_heads;
                let kvh = qh / gqa_group;
                // Causal mask: only attend to t_kv <= global_q_pos.
                let valid_kv_len = start_pos + sq + 1;
                // SAFETY: `q`, `k_cache` and `v_cache` are read-only; task `h` writes only the
                // disjoint `out[h * head_dim..(h + 1) * head_dim]` slice; `parallel_for`
                // unconditionally joins every chunk before returning.
                unsafe {
                    let q_vec = std::slice::from_raw_parts(pq.get().add(h * head_dim), head_dim);
                    let k_all = std::slice::from_raw_parts(pk.get(), kv_elems);
                    let v_all = std::slice::from_raw_parts(pv.get(), kv_elems);
                    let out_vec =
                        std::slice::from_raw_parts_mut(pout.get().add(h * head_dim), head_dim);
                    attention_head(
                        &disp,
                        q_vec,
                        k_all,
                        v_all,
                        out_vec,
                        valid_kv_len,
                        kvh,
                        num_kv_heads,
                        head_dim,
                        scale,
                        &mut scores,
                        &mut probs,
                    )?;
                }
            }
            Ok(())
        })
    } else {
        let mut scores = vec![0.0f32; total_seq_len];
        let mut probs = vec![0.0f32; total_seq_len];
        for sq in 0..q_seq_len {
            let valid_kv_len = start_pos + sq + 1;
            for qh in 0..num_q_heads {
                let h = sq * num_q_heads + qh;
                let out_vec = &mut out[h * head_dim..(h + 1) * head_dim];
                attention_head(
                    dispatcher,
                    &q[h * head_dim..(h + 1) * head_dim],
                    k_cache,
                    v_cache,
                    out_vec,
                    valid_kv_len,
                    qh / gqa_group,
                    num_kv_heads,
                    head_dim,
                    scale,
                    &mut scores,
                    &mut probs,
                )?;
            }
        }
        Ok(())
    }
}

/// Scores one query head against its causal KV prefix, softmaxes it, and
/// accumulates the weighted value vector into `out_vec`.
#[allow(clippy::too_many_arguments)]
fn attention_head(
    dispatcher: &SimdDispatcher,
    q_vec: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out_vec: &mut [f32],
    valid_kv_len: usize,
    kvh: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    probs: &mut [f32],
) -> JxResult<()> {
    for (tkv, score) in scores.iter_mut().enumerate().take(valid_kv_len) {
        let k_base = (tkv * num_kv_heads + kvh) * head_dim;
        *score = dispatcher.dispatch_dot(q_vec, &k_cache[k_base..k_base + head_dim])? * scale;
    }

    dispatcher.dispatch_softmax(&scores[..valid_kv_len], &mut probs[..valid_kv_len])?;

    out_vec.fill(0.0);
    for (tkv, &p) in probs.iter().enumerate().take(valid_kv_len) {
        let v_base = (tkv * num_kv_heads + kvh) * head_dim;
        let v_vec = &v_cache[v_base..v_base + head_dim];
        for (o, &v) in out_vec.iter_mut().zip(v_vec) {
            *o += p * v;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_scheduler::{SchedulerConfig, SchedulingPolicy};

    fn dispatcher() -> SimdDispatcher {
        let host = detect_cpu_capabilities().expect("host detection");
        SimdDispatcher::new(&host, None, 1)
    }

    fn executor(workers: usize) -> ParallelExecutor {
        ParallelExecutor::new(SchedulerConfig::for_workers(
            workers,
            SchedulingPolicy::Throughput,
        ))
    }

    fn deterministic(seed: usize, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37 + seed * 11) % 101) as f32 - 50.0) * scale)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_gqa(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_seq_len: usize,
        start_pos: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let group = num_q_heads / num_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; q_seq_len * num_q_heads * head_dim];
        for sq in 0..q_seq_len {
            let valid = start_pos + sq + 1;
            for qh in 0..num_q_heads {
                let kvh = qh / group;
                let mut scores = vec![0.0f32; valid];
                for t in 0..valid {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[(sq * num_q_heads + qh) * head_dim + d]
                            * k[(t * num_kv_heads + kvh) * head_dim + d];
                    }
                    scores[t] = dot * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in scores.iter_mut() {
                    *s /= sum;
                }
                for t in 0..valid {
                    for d in 0..head_dim {
                        out[(sq * num_q_heads + qh) * head_dim + d] +=
                            scores[t] * v[(t * num_kv_heads + kvh) * head_dim + d];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn gqa_matches_naive_reference() {
        let disp = dispatcher();
        let (q_seq, start, hq, hkv, hd) = (3usize, 2usize, 4usize, 2usize, 8usize);
        let total = start + q_seq;
        let q = deterministic(1, q_seq * hq * hd, 0.05);
        let k = deterministic(2, total * hkv * hd, 0.05);
        let v = deterministic(3, total * hkv * hd, 0.05);
        let mut out = vec![0.0f32; q_seq * hq * hd];

        grouped_query_attention_f32(&disp, None, &q, &k, &v, &mut out, q_seq, start, hq, hkv, hd)
            .unwrap();

        let reference = naive_gqa(&q, &k, &v, q_seq, start, hq, hkv, hd);
        for (a, b) in out.iter().zip(&reference) {
            assert!((a - b).abs() <= 1e-3, "got {a}, expected {b}");
        }
    }

    #[test]
    fn gqa_parallel_matches_serial() {
        let disp = dispatcher();
        let exec = executor(4);
        let (q_seq, start, hq, hkv, hd) = (16usize, 8usize, 8usize, 2usize, 32usize);
        let total = start + q_seq;
        let q = deterministic(4, q_seq * hq * hd, 0.02);
        let k = deterministic(5, total * hkv * hd, 0.02);
        let v = deterministic(6, total * hkv * hd, 0.02);

        let mut serial = vec![0.0f32; q_seq * hq * hd];
        grouped_query_attention_f32(
            &disp,
            None,
            &q,
            &k,
            &v,
            &mut serial,
            q_seq,
            start,
            hq,
            hkv,
            hd,
        )
        .unwrap();

        let mut parallel = vec![0.0f32; q_seq * hq * hd];
        grouped_query_attention_f32(
            &disp,
            Some(&exec),
            &q,
            &k,
            &v,
            &mut parallel,
            q_seq,
            start,
            hq,
            hkv,
            hd,
        )
        .unwrap();

        assert_eq!(serial, parallel, "parallel GQA must match serial exactly");
    }

    #[test]
    fn gqa_rejects_invalid_shapes() {
        let disp = dispatcher();
        let mut out = vec![0.0f32; 16];
        let res = grouped_query_attention_f32(
            &disp, None, &[0.0; 16], &[0.0; 16], &[0.0; 16], &mut out, 1, 0, 0, 0, 8,
        );
        assert!(matches!(res, Err(JxError::InvalidArgument(_))));

        // q buffer too small for 2 heads x head_dim 8
        let res = grouped_query_attention_f32(
            &disp, None, &[0.0; 3], &[0.0; 16], &[0.0; 16], &mut out, 1, 0, 2, 1, 8,
        );
        assert!(matches!(res, Err(JxError::InvalidArgument(_))));
    }

    #[test]
    #[ignore = "manual GQA scalar/SIMD/parallel microbenchmark"]
    fn bench_gqa_simd_parallel() {
        use std::hint::black_box;
        use std::time::Instant;

        let disp = dispatcher();
        let exec = executor(8);
        // Prefill-shaped workload: 64 new tokens over a 128-token context.
        let (q_seq, start, hq, hkv, hd) = (64usize, 64usize, 8usize, 2usize, 64usize);
        let total = start + q_seq;
        let q = deterministic(7, q_seq * hq * hd, 0.02);
        let k = deterministic(8, total * hkv * hd, 0.02);
        let v = deterministic(9, total * hkv * hd, 0.02);
        let mut out = vec![0.0f32; q_seq * hq * hd];

        fn measure<F: FnMut()>(iters: usize, mut run: F) -> f64 {
            for _ in 0..2 {
                run();
            }
            let t = Instant::now();
            for _ in 0..iters {
                run();
            }
            t.elapsed().as_secs_f64() * 1e6 / iters as f64
        }

        let scalar_us = measure(5, || {
            black_box(naive_gqa(&q, &k, &v, q_seq, start, hq, hkv, hd));
        });
        let serial_us = measure(20, || {
            grouped_query_attention_f32(
                &disp, None, &q, &k, &v, &mut out, q_seq, start, hq, hkv, hd,
            )
            .unwrap();
            black_box(&out);
        });
        let parallel_us = measure(20, || {
            grouped_query_attention_f32(
                &disp,
                Some(&exec),
                &q,
                &k,
                &v,
                &mut out,
                q_seq,
                start,
                hq,
                hkv,
                hd,
            )
            .unwrap();
            black_box(&out);
        });

        println!(
            "GQA prefill (q={q_seq}, kv={total}, heads={hq}/{hkv}, dim={hd}): \
             scalar={scalar_us:.1} us, simd={serial_us:.1} us ({:.2}x), \
             simd+parallel={parallel_us:.1} us ({:.2}x)",
            scalar_us / serial_us,
            scalar_us / parallel_us
        );
    }
}
