use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_kernels::SimdDispatcher;
use jxvgpu_scheduler::ParallelExecutor;

use crate::attention::{grouped_query_attention_f32, KvCache, RopeTable};
use crate::gguf::{GgufFile, ValidatedModelSpec};
use crate::model_memory::{ModelMemoryManager, WeightMemoryGuard};
use crate::quantized_matmul::{dequantize_row_bytes, QuantizedWeightMatrix, WeightFormat};
use crate::tokenizer::GgufTokenizer;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl TransformerConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_q_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim()
    }

    pub fn validate(&self) -> JxResult<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.max_seq_len == 0
        {
            return Err(JxError::InvalidArgument(
                "TransformerConfig dimensions must be > 0".into(),
            ));
        }
        if !self.hidden_dim.is_multiple_of(self.num_q_heads)
            || !self.num_q_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(JxError::InvalidArgument(
                "TransformerConfig head divisibility violated".into(),
            ));
        }
        if !(self.hidden_dim / self.num_q_heads).is_multiple_of(2) {
            return Err(JxError::InvalidArgument(
                "TransformerConfig head_dim must be even for RoPE".into(),
            ));
        }
        Ok(())
    }
}

/// Reusable activation scratch buffers eliminating per-token heap allocations during decoding (JXV-M02).
#[derive(Debug, Default)]
pub struct InferenceScratch {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    silu_buf: Vec<f32>,
    final_normed: Vec<f32>,
}

impl InferenceScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, seq_len: usize, h: usize, kv_dim: usize, inter: usize) {
        let sh = seq_len * h;
        let skv = seq_len * kv_dim;
        let si = seq_len * inter;
        self.hidden.resize(sh, 0.0);
        self.normed.resize(sh, 0.0);
        self.q.resize(sh, 0.0);
        self.k.resize(skv, 0.0);
        self.v.resize(skv, 0.0);
        self.attn_out.resize(sh, 0.0);
        self.proj_out.resize(sh, 0.0);
        self.silu_buf.resize(seq_len * inter, 0.0);
        self.gate_buf.resize(si, 0.0);
        self.up_buf.resize(si, 0.0);
        self.final_normed.resize(h, 0.0);
    }
}

#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantizedWeightMatrix,
    pub wk: QuantizedWeightMatrix,
    pub wv: QuantizedWeightMatrix,
    pub wo: QuantizedWeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedWeightMatrix,
    pub w_up: QuantizedWeightMatrix,
    pub w_down: QuantizedWeightMatrix,
}

/// Complete LLaMA/Mistral-style decoder-only Transformer model supporting real pretrained GGUF
/// models (`mmap` zero-copy `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q6_K`), precomputed RoPE,
/// single-copy `DeviceBuffer` KV cache, and RAII memory tracking.
#[derive(Debug)]
pub struct TransformerModel {
    config: TransformerConfig,
    weight_format: WeightFormat,
    token_embeddings: QuantizedWeightMatrix,
    layers: Vec<TransformerLayerWeights>,
    final_norm: Vec<f32>,
    lm_head: QuantizedWeightMatrix,
    rope_table: RopeTable,
    tokenizer: Option<GgufTokenizer>,
    spec: Option<ValidatedModelSpec>,
    _norm_mem_guard: Option<WeightMemoryGuard>,
    memory_mgr: Arc<ModelMemoryManager>,
    dispatcher: SimdDispatcher,
    executor: Arc<ParallelExecutor>,
}

impl TransformerModel {
    /// Opens a real pretrained `.gguf` file on disk via read-only OS `mmap`, validates all metadata
    /// and tensor shapes, loads the embedded tokenizer (if present), and constructs a ready-to-run
    /// `TransformerModel` with zero full-file weight copies (JXV-C03, JXV-C04, JXV-C06).
    pub fn from_gguf_file(
        path: impl AsRef<Path>,
        max_seq_len_override: Option<usize>,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(
            &gguf,
            max_seq_len_override,
            memory_mgr,
            dispatcher,
            executor,
        )
    }

    /// Constructs a real `TransformerModel` from a parsed `GgufFile`, mapping every pretrained
    /// tensor directly from the GGUF backing region and validating every shape and dtype.
    pub fn from_gguf(
        gguf: &GgufFile,
        max_seq_len_override: Option<usize>,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        let spec = gguf.validate_for_inference()?;
        gguf.validate_transformer_tensors(&spec)?;

        let effective_max_seq = max_seq_len_override
            .map(|o| o.clamp(1, spec.max_seq_len))
            .unwrap_or(spec.max_seq_len.min(4096));

        let config = TransformerConfig {
            vocab_size: spec.vocab_size,
            hidden_dim: spec.hidden_dim,
            intermediate_dim: spec.intermediate_dim,
            num_layers: spec.num_layers,
            num_q_heads: spec.num_q_heads,
            num_kv_heads: spec.num_kv_heads,
            max_seq_len: effective_max_seq,
            rms_norm_eps: spec.rms_norm_eps,
            rope_theta: spec.rope_theta,
        };
        config.validate()?;

        let h = config.hidden_dim;
        let kv = config.kv_dim();
        let inter = config.intermediate_dim;
        let vocab = config.vocab_size;

        let load_mat = |name: &str, out_f: usize, in_f: usize| -> JxResult<QuantizedWeightMatrix> {
            let (info, region) = gguf.tensor_region(name)?;
            let fmt = WeightFormat::from_ggml_type(info.ggml_type);
            let fp32_equiv = out_f * in_f * 4;
            let guard = memory_mgr.track_weight_region(region.len(), fp32_equiv)?;
            QuantizedWeightMatrix::from_gguf_region(out_f, in_f, fmt, region, Some(guard))
        };

        let load_norm = |name: &str| -> JxResult<Vec<f32>> {
            let (info, raw) = gguf.tensor_bytes(name)?;
            let fmt = WeightFormat::from_ggml_type(info.ggml_type);
            let mut out = vec![0.0f32; h];
            dequantize_row_bytes(fmt, raw, &mut out);
            Ok(out)
        };

        let token_embeddings = load_mat("token_embd.weight", vocab, h)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut primary_weight_format = token_embeddings.format();
        for l in 0..config.num_layers {
            let wq = load_mat(&format!("blk.{l}.attn_q.weight"), h, h)?;
            if l == 0 {
                primary_weight_format = wq.format();
            }
            let wk = load_mat(&format!("blk.{l}.attn_k.weight"), kv, h)?;
            let wv = load_mat(&format!("blk.{l}.attn_v.weight"), kv, h)?;
            let wo = load_mat(&format!("blk.{l}.attn_output.weight"), h, h)?;
            let w_gate = load_mat(&format!("blk.{l}.ffn_gate.weight"), inter, h)?;
            let w_up = load_mat(&format!("blk.{l}.ffn_up.weight"), inter, h)?;
            let w_down = load_mat(&format!("blk.{l}.ffn_down.weight"), h, inter)?;

            layers.push(TransformerLayerWeights {
                attn_norm: load_norm(&format!("blk.{l}.attn_norm.weight"))?,
                wq,
                wk,
                wv,
                wo,
                ffn_norm: load_norm(&format!("blk.{l}.ffn_norm.weight"))?,
                w_gate,
                w_up,
                w_down,
            });
        }

        let final_norm = load_norm("output_norm.weight")?;
        let lm_head = if spec.tied_embeddings {
            token_embeddings.clone()
        } else {
            load_mat("output.weight", vocab, h)?
        };

        let norm_bytes = (config.num_layers * 2 + 1) * h * 4;
        let norm_guard = memory_mgr.track_weight_region(norm_bytes, norm_bytes)?;
        let rope_table =
            RopeTable::precompute(config.max_seq_len, spec.rope_dim, config.rope_theta)?;
        let tokenizer = GgufTokenizer::from_gguf(gguf).ok();

        Ok(Self {
            config,
            weight_format: primary_weight_format,
            token_embeddings,
            layers,
            final_norm,
            lm_head,
            rope_table,
            tokenizer,
            spec: Some(spec),
            _norm_mem_guard: Some(norm_guard),
            memory_mgr,
            dispatcher,
            executor,
        })
    }

    /// Builds a deterministic synthetic transformer model in the requested `WeightFormat`.
    /// Reserved exclusively for unit tests and controlled microbenchmarks (never real-model validation).
    pub fn new_deterministic(
        config: TransformerConfig,
        weight_format: WeightFormat,
        memory_mgr: Arc<ModelMemoryManager>,
        dispatcher: SimdDispatcher,
        executor: Arc<ParallelExecutor>,
    ) -> JxResult<Self> {
        config.validate()?;
        let h = config.hidden_dim;
        let kv = config.kv_dim();
        let inter = config.intermediate_dim;
        let vocab = config.vocab_size;

        let gen_weights = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| {
                    let v = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0;
                    v * 0.005
                })
                .collect()
        };

        let build_tracked = |rows: usize,
                             cols: usize,
                             seed: usize,
                             fmt: WeightFormat|
         -> JxResult<QuantizedWeightMatrix> {
            let mat =
                QuantizedWeightMatrix::from_f32(rows, cols, &gen_weights(rows, cols, seed), fmt)?;
            let guard =
                memory_mgr.track_weight_region(mat.storage_bytes(), mat.fp32_equivalent_bytes())?;
            Ok(mat.with_memory_guard(guard))
        };

        let emb_fmt = if h.is_multiple_of(weight_format.block_elements()) {
            weight_format
        } else {
            WeightFormat::F32
        };
        let token_embeddings = build_tracked(vocab, h, 1, emb_fmt)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            layers.push(TransformerLayerWeights {
                attn_norm: vec![1.0f32; h],
                wq: build_tracked(h, h, l * 10 + 2, weight_format)?,
                wk: build_tracked(kv, h, l * 10 + 3, weight_format)?,
                wv: build_tracked(kv, h, l * 10 + 4, weight_format)?,
                wo: build_tracked(h, h, l * 10 + 5, weight_format)?,
                ffn_norm: vec![1.0f32; h],
                w_gate: build_tracked(inter, h, l * 10 + 6, weight_format)?,
                w_up: build_tracked(inter, h, l * 10 + 7, weight_format)?,
                w_down: build_tracked(h, inter, l * 10 + 8, weight_format)?,
            });
        }

        let lm_head = build_tracked(vocab, h, 999, weight_format)?;
        let norm_bytes = (config.num_layers * 2 + 1) * h * 4;
        let norm_guard = memory_mgr.track_weight_region(norm_bytes, norm_bytes)?;
        let rope_table =
            RopeTable::precompute(config.max_seq_len, config.head_dim(), config.rope_theta)?;

        Ok(Self {
            config,
            weight_format,
            token_embeddings,
            layers,
            final_norm: vec![1.0f32; h],
            lm_head,
            rope_table,
            tokenizer: None,
            spec: None,
            _norm_mem_guard: Some(norm_guard),
            memory_mgr,
            dispatcher,
            executor,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    pub fn tokenizer(&self) -> Option<&GgufTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn gguf_spec(&self) -> Option<&ValidatedModelSpec> {
        self.spec.as_ref()
    }

    pub fn memory_manager(&self) -> &Arc<ModelMemoryManager> {
        &self.memory_mgr
    }

    pub fn allocate_kv_cache(&self) -> JxResult<KvCache> {
        KvCache::allocate(
            &self.memory_mgr,
            self.config.num_layers,
            self.config.max_seq_len,
            self.config.num_kv_heads,
            self.config.head_dim(),
        )
    }

    /// Executes a forward pass for `tokens` starting at `start_pos`, allocating a one-shot scratch buffer.
    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
    ) -> JxResult<Vec<f32>> {
        let mut scratch = InferenceScratch::new();
        self.forward_tokens_with_scratch(tokens, start_pos, kv_cache, &mut scratch)
    }

    /// Executes a forward pass reusing `scratch` buffers across decode steps (zero per-token heap churn).
    pub fn forward_tokens_with_scratch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut InferenceScratch,
    ) -> JxResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "forward_tokens requires at least 1 token".into(),
            ));
        }
        let seq_len = tokens.len();
        if start_pos + seq_len > self.config.max_seq_len {
            return Err(JxError::ResourceLimitExceeded(format!(
                "sequence length {} exceeds model max_seq_len {}",
                start_pos + seq_len,
                self.config.max_seq_len
            )));
        }

        let h = self.config.hidden_dim;
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_dim;
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        scratch.prepare(seq_len, h, kv_dim, inter);

        // 1. Embedding lookup `[seq_len, hidden_dim]` (supports F32, F16, BF16, Q8_0, Q4_0, Q6_K)
        for (s, &tok) in tokens.iter().enumerate() {
            let idx = tok as usize;
            if idx >= self.config.vocab_size {
                return Err(JxError::InvalidArgument(format!(
                    "token id {idx} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            self.token_embeddings
                .dequantize_row_to_f32(idx, &mut scratch.hidden[s * h..(s + 1) * h])?;
        }

        // Optional per-stage attribution (no profiler is available in every environment).
        let timing = std::env::var_os("JXVGPU_STAGE_TIMERS").is_some();
        let mut st_qkv = 0.0f64;
        let mut st_attn = 0.0f64;
        let mut st_wo = 0.0f64;
        let mut st_ffn = 0.0f64;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Pre-attention SIMD RMSNorm
            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.attn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // Q, K, V projections
            let t0 = timing.then(std::time::Instant::now);
            layer.wq.linear_forward(
                &scratch.normed,
                seq_len,
                &mut scratch.q,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.wk.linear_forward(
                &scratch.normed,
                seq_len,
                &mut scratch.k,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.wv.linear_forward(
                &scratch.normed,
                seq_len,
                &mut scratch.v,
                &self.dispatcher,
                Some(&self.executor),
            )?;

            if let Some(t) = t0 {
                st_qkv += t.elapsed().as_secs_f64() * 1e3;
            }

            // Precomputed Rotary Position Embeddings on Q and K
            let t0 = timing.then(std::time::Instant::now);
            self.rope_table.apply_inplace_f32(
                &mut scratch.q,
                seq_len,
                self.config.num_q_heads,
                head_dim,
                start_pos,
            )?;
            self.rope_table.apply_inplace_f32(
                &mut scratch.k,
                seq_len,
                self.config.num_kv_heads,
                head_dim,
                start_pos,
            )?;

            // Append K, V to single-copy DeviceBuffer KV cache and compute causal GQA
            kv_cache.write_layer(layer_idx, start_pos, seq_len, &scratch.k, &scratch.v)?;
            let total_seq = start_pos + seq_len;
            kv_cache.with_layer_kv(layer_idx, total_seq, |k_hist, v_hist| {
                grouped_query_attention_f32(
                    &self.dispatcher,
                    Some(&self.executor),
                    &scratch.q,
                    k_hist,
                    v_hist,
                    &mut scratch.attn_out,
                    seq_len,
                    start_pos,
                    self.config.num_q_heads,
                    self.config.num_kv_heads,
                    head_dim,
                )
            })?;

            if let Some(t) = t0 {
                st_attn += t.elapsed().as_secs_f64() * 1e3;
            }

            // Output projection + residual connection
            let t0 = timing.then(std::time::Instant::now);
            layer.wo.linear_forward(
                &scratch.attn_out,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }

            if let Some(t) = t0 {
                st_wo += t.elapsed().as_secs_f64() * 1e3;
            }

            // Post-attention SIMD RMSNorm
            let t0 = timing.then(std::time::Instant::now);
            for s in 0..seq_len {
                self.dispatcher.dispatch_rms_norm(
                    &scratch.hidden[s * h..(s + 1) * h],
                    &layer.ffn_norm,
                    &mut scratch.normed[s * h..(s + 1) * h],
                    eps,
                )?;
            }

            // SwiGLU FFN: silu(gate(x)) * up(x) -> down
            layer.w_gate.linear_forward(
                &scratch.normed,
                seq_len,
                &mut scratch.gate_buf,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            layer.w_up.linear_forward(
                &scratch.normed,
                seq_len,
                &mut scratch.up_buf,
                &self.dispatcher,
                Some(&self.executor),
            )?;

            // SwiGLU through the SIMD kernel: the scalar `exp` loop was a large share of FFN time.
            self.dispatcher.dispatch_silu_mul(
                &scratch.gate_buf[..seq_len * inter],
                &scratch.up_buf[..seq_len * inter],
                &mut scratch.silu_buf[..seq_len * inter],
            )?;

            layer.w_down.linear_forward(
                &scratch.silu_buf,
                seq_len,
                &mut scratch.proj_out,
                &self.dispatcher,
                Some(&self.executor),
            )?;
            for i in 0..(seq_len * h) {
                scratch.hidden[i] += scratch.proj_out[i];
            }
            if let Some(t) = t0 {
                st_ffn += t.elapsed().as_secs_f64() * 1e3;
            }
        }

        // Final SIMD RMSNorm on last token & LM head logits
        let t_head = timing.then(std::time::Instant::now);
        let last_hidden = &scratch.hidden[(seq_len - 1) * h..seq_len * h];
        self.dispatcher.dispatch_rms_norm(
            last_hidden,
            &self.final_norm,
            &mut scratch.final_normed,
            eps,
        )?;

        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.lm_head.linear_forward(
            &scratch.final_normed,
            1,
            &mut logits,
            &self.dispatcher,
            Some(&self.executor),
        )?;
        if timing {
            let head = t_head.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            let total = st_qkv + st_attn + st_wo + st_ffn + head;
            eprintln!(
                "[stages] qkv={st_qkv:.1}ms attn={st_attn:.1}ms wo={st_wo:.1}ms ffn={st_ffn:.1}ms head={head:.1}ms total={total:.1}ms"
            );
        }
        Ok(logits)
    }
}
