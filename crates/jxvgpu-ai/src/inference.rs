use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::attention::KvCache;
use crate::model_memory::ModelMemoryBreakdown;
use crate::transformer::{InferenceScratch, TransformerModel};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    /// `<= 0.0` selects deterministic greedy argmax; `> 0.0` scales logits by `1 / temperature`.
    pub temperature: f32,
    /// Keeps only the top-`k` highest-logit tokens before nucleus sampling (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]` (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Repetition penalty (`1.0` disables; `> 1.0` penalizes recently seen tokens).
    pub repetition_penalty: f32,
    /// Window size of recent tokens considered by `repetition_penalty`.
    pub repetition_last_n: usize,
    /// Deterministic PRNG seed for reproducible non-greedy sampling.
    pub seed: u64,
    pub eos_token_id: Option<u32>,
    /// When true, stops generation upon encountering `eos_token_id` (excluding EOS from output text).
    pub stop_on_eos: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0, // Greedy deterministic decoding by default
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            repetition_last_n: 64,
            seed: 42,
            eos_token_id: None,
            stop_on_eos: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub stopped_on_eos: bool,
    pub prefill_latency_us: f64,
    pub decode_latency_us: f64,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub memory_breakdown: ModelMemoryBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextGenerationResult {
    pub prompt: String,
    pub generated_text: String,
    pub raw: GenerationResult,
}

/// Deterministic SplitMix64-backed token sampler implementing greedy argmax,
/// repetition penalty, temperature scaling, top-k truncation, and top-p (nucleus) sampling (JXV-C05).
#[derive(Debug, Clone)]
pub struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in [0.0, 1.0) using upper 24 bits of entropy.
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Samples the next token ID from `logits` given `cfg` and recent token `history`.
    pub fn sample(
        &mut self,
        logits: &[f32],
        history: &[u32],
        cfg: &GenerationConfig,
    ) -> JxResult<u32> {
        if logits.is_empty() {
            return Err(JxError::InvalidArgument(
                "cannot sample from empty logits slice".into(),
            ));
        }

        let mut adjusted = logits.to_vec();

        // 1. Apply repetition penalty over the last `repetition_last_n` tokens (CTRL / llama.cpp rule).
        if cfg.repetition_penalty > 1.0 && cfg.repetition_last_n > 0 && !history.is_empty() {
            let start = history.len().saturating_sub(cfg.repetition_last_n);
            let penalty = cfg.repetition_penalty;
            // Deduplicate small recent window so a repeated token isn't penalized multiple times per step.
            let mut seen = Vec::with_capacity(history.len() - start);
            for &tok in &history[start..] {
                if !seen.contains(&tok) {
                    seen.push(tok);
                    if let Some(slot) = adjusted.get_mut(tok as usize) {
                        if *slot > 0.0 {
                            *slot /= penalty;
                        } else {
                            *slot *= penalty;
                        }
                    }
                }
            }
        }

        // 2. Greedy argmax when temperature <= 0.0
        if cfg.temperature <= 0.0 {
            // Debug aid for cross-engine parity work: print the top-5 logits per step.
            if std::env::var_os("JXVGPU_DEBUG_LOGITS").is_some() {
                let mut top: Vec<(usize, f32)> = adjusted.iter().copied().enumerate().collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top: Vec<String> = top
                    .iter()
                    .take(5)
                    .map(|(i, v)| format!("{i}:{v:.4}"))
                    .collect();
                eprintln!("[logits] {}", top.join(" "));
            }
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in adjusted.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            return Ok(best_idx as u32);
        }

        // 3. Temperature scaling + candidate list
        let inv_temp = 1.0f32 / cfg.temperature;
        let mut candidates: Vec<(usize, f32)> = adjusted
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                (
                    i,
                    if v.is_finite() {
                        v * inv_temp
                    } else {
                        f32::NEG_INFINITY
                    },
                )
            })
            .collect();

        // Sort descending by scaled logit (deterministic tie-break by lower token ID)
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 4. Top-k truncation
        if cfg.top_k > 0 && cfg.top_k < candidates.len() {
            candidates.truncate(cfg.top_k);
        }

        // 5. Numerically stable softmax over remaining candidates
        let max_logit = candidates[0].1;
        if !max_logit.is_finite() {
            return Ok(candidates[0].0 as u32);
        }
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
        let mut sum = 0.0f64;
        for (idx, logit) in candidates {
            let p = (logit - max_logit).exp();
            probs.push((idx, p));
            sum += p as f64;
        }
        let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 1.0 };
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }

        // 6. Top-p (nucleus) truncation — always keep at least 1 token
        if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
            if renorm > 0.0 {
                for (_, p) in &mut probs {
                    *p /= renorm;
                }
            }
        }

        // 7. Categorical draw using deterministic PRNG
        let r = self.next_f32_unit();
        let mut cdf = 0.0f32;
        for &(idx, p) in &probs {
            cdf += p;
            if r < cdf {
                return Ok(idx as u32);
            }
        }
        Ok(probs.last().map(|(i, _)| *i as u32).unwrap_or(0))
    }
}

/// High-level CPU LLM Inference Engine supporting prompt prefill, KV-cached autoregressive decoding,
/// real GGUF text tokenization, and configurable sampling.
pub struct InferenceEngine {
    model: Arc<TransformerModel>,
}

impl InferenceEngine {
    pub fn new(model: Arc<TransformerModel>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &Arc<TransformerModel> {
        &self.model
    }

    /// Runs end-to-end text prompt inference using the model's embedded GGUF tokenizer.
    pub fn generate_text(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
    ) -> JxResult<TextGenerationResult> {
        let tokenizer = self.model.tokenizer().ok_or_else(|| {
            JxError::Unsupported(
                "model has no embedded GGUF tokenizer; use generate() with token IDs or load a real GGUF model"
                    .into(),
            )
        })?;
        let prompt_tokens = tokenizer.encode(prompt, None);
        let mut effective_cfg = gen_cfg.clone();
        if effective_cfg.eos_token_id.is_none() {
            effective_cfg.eos_token_id = tokenizer.eos_token_id();
        }
        let raw = self.generate(&prompt_tokens, &effective_cfg)?;
        let generated_text = tokenizer.decode(&raw.generated_tokens, true);
        Ok(TextGenerationResult {
            prompt: prompt.to_string(),
            generated_text,
            raw,
        })
    }

    /// Runs token-level prompt prefill + KV-cached autoregressive decoding.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        gen_cfg: &GenerationConfig,
    ) -> JxResult<GenerationResult> {
        if prompt_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "prompt_tokens cannot be empty".into(),
            ));
        }
        let max_ctx = self.model.config().max_seq_len;
        if prompt_tokens.len() > max_ctx {
            return Err(JxError::ResourceLimitExceeded(format!(
                "prompt length ({}) exceeds model context length ({max_ctx})",
                prompt_tokens.len()
            )));
        }

        let mut kv_cache = self.model.allocate_kv_cache()?;
        let mut scratch = InferenceScratch::new();
        let mut sampler = Sampler::new(gen_cfg.seed);
        let mut history = prompt_tokens.to_vec();

        // 1. Prompt prefill phase
        let t_prefill = Instant::now();
        let mut logits = self.model.forward_tokens_with_scratch(
            prompt_tokens,
            0,
            &mut kv_cache,
            &mut scratch,
        )?;
        let prefill_us = t_prefill.elapsed().as_secs_f64() * 1e6;

        let mut generated = Vec::with_capacity(gen_cfg.max_new_tokens);
        let mut stopped_on_eos = false;

        if gen_cfg.max_new_tokens == 0 {
            let prefill_tps = (prompt_tokens.len() as f64) / (prefill_us * 1e-6).max(1e-9);
            return Ok(GenerationResult {
                prompt_tokens: prompt_tokens.to_vec(),
                generated_tokens: generated,
                stopped_on_eos: false,
                prefill_latency_us: prefill_us,
                decode_latency_us: 0.0,
                prefill_tokens_per_sec: prefill_tps,
                decode_tokens_per_sec: 0.0,
                memory_breakdown: self.model.memory_manager().breakdown(),
            });
        }

        let mut next_tok = sampler.sample(&logits, &history, gen_cfg)?;
        if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(next_tok) {
            stopped_on_eos = true;
        } else {
            generated.push(next_tok);
            history.push(next_tok);
        }

        // 2. Autoregressive KV-cached decode phase
        let t_decode = Instant::now();
        let mut decode_steps = 0usize;
        if !stopped_on_eos {
            for _step in 1..gen_cfg.max_new_tokens {
                let pos = kv_cache.current_seq_len();
                if pos >= max_ctx {
                    break;
                }
                logits = self.model.forward_tokens_with_scratch(
                    &[next_tok],
                    pos,
                    &mut kv_cache,
                    &mut scratch,
                )?;
                decode_steps += 1;
                next_tok = sampler.sample(&logits, &history, gen_cfg)?;
                if gen_cfg.stop_on_eos && gen_cfg.eos_token_id == Some(next_tok) {
                    stopped_on_eos = true;
                    break;
                }
                generated.push(next_tok);
                history.push(next_tok);
            }
        }
        let decode_us = t_decode.elapsed().as_secs_f64() * 1e6;

        let prefill_tps = (prompt_tokens.len() as f64) / (prefill_us * 1e-6).max(1e-9);
        let decode_tps = if decode_steps > 0 {
            (decode_steps as f64) / (decode_us * 1e-6).max(1e-9)
        } else {
            0.0
        };

        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            stopped_on_eos,
            prefill_latency_us: prefill_us,
            decode_latency_us: decode_us,
            prefill_tokens_per_sec: prefill_tps,
            decode_tokens_per_sec: decode_tps,
            memory_breakdown: self.model.memory_manager().breakdown(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub eos_token_id: Option<u32>,
    pub generation_config: Option<GenerationConfig>,
}

struct ActiveSequence {
    request_id: u64,
    cfg: GenerationConfig,
    kv_cache: KvCache,
    scratch: InferenceScratch,
    sampler: Sampler,
    history: Vec<u32>,
    generated: Vec<u32>,
    last_token: u32,
}

/// Continuous batching scheduler managing multiple concurrent LLM sequences across slots.
pub struct ContinuousBatchScheduler {
    model: Arc<TransformerModel>,
    max_batch_size: usize,
    waiting: VecDeque<InferenceRequest>,
    active: Vec<ActiveSequence>,
}

impl ContinuousBatchScheduler {
    pub fn new(model: Arc<TransformerModel>, max_batch_size: usize) -> Self {
        Self {
            model,
            max_batch_size: max_batch_size.max(1),
            waiting: VecDeque::new(),
            active: Vec::new(),
        }
    }

    pub fn enqueue(&mut self, request: InferenceRequest) {
        self.waiting.push_back(request);
    }

    /// Runs all queued and active sequences to completion via continuous slot refilling.
    pub fn run_until_empty(&mut self) -> JxResult<Vec<(u64, Vec<u32>)>> {
        let mut completed = Vec::new();
        let max_ctx = self.model.config().max_seq_len;

        while !self.waiting.is_empty() || !self.active.is_empty() {
            // Admit waiting sequences into free batch slots (Prefill)
            while self.active.len() < self.max_batch_size {
                let Some(req) = self.waiting.pop_front() else {
                    break;
                };
                if req.prompt_tokens.is_empty() {
                    return Err(JxError::InvalidArgument(format!(
                        "request {} has empty prompt_tokens",
                        req.request_id
                    )));
                }
                if req.prompt_tokens.len() > max_ctx {
                    return Err(JxError::ResourceLimitExceeded(format!(
                        "request {} prompt length ({}) exceeds max_seq_len ({max_ctx})",
                        req.request_id,
                        req.prompt_tokens.len()
                    )));
                }

                let mut cfg = req.generation_config.unwrap_or_default();
                cfg.max_new_tokens = req.max_new_tokens;
                if req.eos_token_id.is_some() {
                    cfg.eos_token_id = req.eos_token_id;
                }

                if cfg.max_new_tokens == 0 {
                    completed.push((req.request_id, Vec::new()));
                    continue;
                }

                let mut kv_cache = self.model.allocate_kv_cache()?;
                let mut scratch = InferenceScratch::new();
                let mut sampler = Sampler::new(cfg.seed);
                let mut history = req.prompt_tokens.clone();

                let logits = self.model.forward_tokens_with_scratch(
                    &req.prompt_tokens,
                    0,
                    &mut kv_cache,
                    &mut scratch,
                )?;
                let first_tok = sampler.sample(&logits, &history, &cfg)?;
                let mut generated = Vec::with_capacity(cfg.max_new_tokens);

                let hit_eos = cfg.stop_on_eos && cfg.eos_token_id == Some(first_tok);
                if !hit_eos {
                    generated.push(first_tok);
                    history.push(first_tok);
                }

                if hit_eos || generated.len() >= cfg.max_new_tokens {
                    completed.push((req.request_id, generated));
                } else {
                    self.active.push(ActiveSequence {
                        request_id: req.request_id,
                        cfg,
                        kv_cache,
                        scratch,
                        sampler,
                        history,
                        generated,
                        last_token: first_tok,
                    });
                }
            }

            // Step all active sequences by 1 decode token and retire finished ones
            let mut still_active = Vec::with_capacity(self.active.len());
            for mut seq in self.active.drain(..) {
                let pos = seq.kv_cache.current_seq_len();
                if pos >= max_ctx {
                    completed.push((seq.request_id, seq.generated));
                    continue;
                }
                let logits = self.model.forward_tokens_with_scratch(
                    &[seq.last_token],
                    pos,
                    &mut seq.kv_cache,
                    &mut seq.scratch,
                )?;
                let tok = seq.sampler.sample(&logits, &seq.history, &seq.cfg)?;
                let hit_eos = seq.cfg.stop_on_eos && seq.cfg.eos_token_id == Some(tok);
                if !hit_eos {
                    seq.generated.push(tok);
                    seq.history.push(tok);
                    seq.last_token = tok;
                }

                if hit_eos || seq.generated.len() >= seq.cfg.max_new_tokens {
                    completed.push((seq.request_id, seq.generated));
                } else {
                    still_active.push(seq);
                }
            }
            self.active = still_active;
        }

        completed.sort_by_key(|(id, _)| *id);
        Ok(completed)
    }
}

/// Optional decoupled adapter for JXAI / ClideOS / BridgeAI integration.
pub struct JxAiBackendAdapter {
    engine: InferenceEngine,
}

impl JxAiBackendAdapter {
    pub fn new(engine: InferenceEngine) -> Self {
        Self { engine }
    }

    pub fn provider_name(&self) -> &'static str {
        "JX-VGPU-CPU-AI-Backend"
    }

    pub fn infer_tokens(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> JxResult<GenerationResult> {
        self.engine.generate(
            prompt_tokens,
            &GenerationConfig {
                max_new_tokens,
                temperature: 0.0,
                ..GenerationConfig::default()
            },
        )
    }

    pub fn infer_text(
        &self,
        prompt: &str,
        gen_cfg: &GenerationConfig,
    ) -> JxResult<TextGenerationResult> {
        self.engine.generate_text(prompt, gen_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_synthetic_gguf_v3, GgmlType, GgufFile, GgufMetadataValue};
    use crate::model_memory::ModelMemoryManager;
    use crate::quantized_matmul::WeightFormat;
    use crate::transformer::TransformerConfig;
    use jxvgpu_core::detect_cpu_capabilities;
    use jxvgpu_kernels::SimdDispatcher;
    use jxvgpu_memory::{MemoryPolicy, VirtualMemoryEngine};
    use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

    #[test]
    fn sampler_supports_greedy_temperature_top_k_top_p_and_repetition_penalty() {
        let logits = vec![0.1f32, 2.0, 5.0, 4.8, 0.2];

        // 1. Greedy picks index 2
        let mut s = Sampler::new(123);
        let greedy = GenerationConfig {
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        assert_eq!(s.sample(&logits, &[], &greedy).unwrap(), 2);

        // 2. Repetition penalty strongly penalizes token 2 so token 3 wins greedy
        let rep = GenerationConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            repetition_last_n: 8,
            ..GenerationConfig::default()
        };
        assert_eq!(s.sample(&logits, &[2], &rep).unwrap(), 3);

        // 3. Temperature + top_k = 2 + deterministic seed always selects within {2, 3} and is reproducible
        let sto = GenerationConfig {
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            seed: 999,
            ..GenerationConfig::default()
        };
        let mut s1 = Sampler::new(sto.seed);
        let mut s2 = Sampler::new(sto.seed);
        for _ in 0..20 {
            let a = s1.sample(&logits, &[], &sto).unwrap();
            let b = s2.sample(&logits, &[], &sto).unwrap();
            assert_eq!(a, b);
            assert!(a == 2 || a == 3, "top_k=2 must restrict to top-2 tokens");
        }
    }

    #[test]
    fn gguf_v3_end_to_end_model_loading_tokenizer_and_raii_memory_reclaim() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 2);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));

        let h = 32usize;
        let inter = 64usize;
        let vocab = 8usize;
        let kv = 16usize;

        let tokens: Vec<GgufMetadataValue> = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}hello",
            "\u{2581}world",
            "!",
            "a",
            "b",
        ]
        .into_iter()
        .map(|s| GgufMetadataValue::String(s.to_string()))
        .collect();
        let scores: Vec<GgufMetadataValue> = vec![GgufMetadataValue::Float32(0.0); vocab];

        let meta = [
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_string()),
            ),
            (
                "llama.embedding_length",
                GgufMetadataValue::UInt32(h as u32),
            ),
            (
                "llama.feed_forward_length",
                GgufMetadataValue::UInt32(inter as u32),
            ),
            ("llama.block_count", GgufMetadataValue::UInt32(1)),
            ("llama.attention.head_count", GgufMetadataValue::UInt32(4)),
            (
                "llama.attention.head_count_kv",
                GgufMetadataValue::UInt32(2),
            ),
            ("llama.context_length", GgufMetadataValue::UInt32(64)),
            (
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".into()),
            ),
            ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufMetadataValue::Array(scores)),
            ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
            ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
        ];

        let f32_bytes = |n: usize, seed: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = (((i % 13) as f32 - 6.0) * 0.01) + seed;
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let ones = |n: usize| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };

        let tensors = [
            (
                "token_embd.weight",
                vec![h as u64, vocab as u64],
                GgmlType::F32,
                f32_bytes(h * vocab, 0.01),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![h as u64],
                GgmlType::F32,
                ones(h),
            ),
            (
                "blk.0.attn_q.weight",
                vec![h as u64, h as u64],
                GgmlType::F32,
                f32_bytes(h * h, 0.0),
            ),
            (
                "blk.0.attn_k.weight",
                vec![h as u64, kv as u64],
                GgmlType::F32,
                f32_bytes(h * kv, 0.0),
            ),
            (
                "blk.0.attn_v.weight",
                vec![h as u64, kv as u64],
                GgmlType::F32,
                f32_bytes(h * kv, 0.0),
            ),
            (
                "blk.0.attn_output.weight",
                vec![h as u64, h as u64],
                GgmlType::F32,
                f32_bytes(h * h, 0.0),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![h as u64],
                GgmlType::F32,
                ones(h),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![h as u64, inter as u64],
                GgmlType::F32,
                f32_bytes(h * inter, 0.0),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![h as u64, inter as u64],
                GgmlType::F32,
                f32_bytes(h * inter, 0.0),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![inter as u64, h as u64],
                GgmlType::F32,
                f32_bytes(inter * h, 0.0),
            ),
            ("output_norm.weight", vec![h as u64], GgmlType::F32, ones(h)),
            // Intentionally omit `output.weight` to also exercise tied embeddings!
        ];

        let raw = build_synthetic_gguf_v3(&meta, &tensors);
        let parsed = GgufFile::from_bytes(raw).expect("parse GGUF v3");

        let mem =
            VirtualMemoryEngine::new("JX-VGPU-CPU-0", MemoryPolicy::with_budget(64 * 1024 * 1024));
        let mem_mgr = Arc::new(ModelMemoryManager::new(mem));

        {
            let model = Arc::new(
                TransformerModel::from_gguf(&parsed, Some(32), Arc::clone(&mem_mgr), disp, exec)
                    .expect("load real GGUF transformer"),
            );
            assert!(model.gguf_spec().unwrap().tied_embeddings);
            assert!(mem_mgr.breakdown().weight_bytes > 0);

            let engine = InferenceEngine::new(model);
            let txt = engine
                .generate_text(
                    "!",
                    &GenerationConfig {
                        max_new_tokens: 3,
                        temperature: 0.0,
                        stop_on_eos: false,
                        ..GenerationConfig::default()
                    },
                )
                .expect("generate_text");
            assert_eq!(txt.raw.generated_tokens.len(), 3);

            // max_new_tokens == 0 must return 0 tokens (JXV-C05)
            let zero = engine
                .generate(
                    &[1],
                    &GenerationConfig {
                        max_new_tokens: 0,
                        ..GenerationConfig::default()
                    },
                )
                .expect("zero tokens");
            assert!(zero.generated_tokens.is_empty());

            // Prompt exceeding max_seq_len must fail upfront (JXV-C05)
            let too_long = vec![1u32; 40];
            assert!(engine
                .generate(&too_long, &GenerationConfig::default())
                .is_err());

            // KV cache was dropped at end of generate() -> kv_cache_bytes MUST be 0 (JXV-C06)
            assert_eq!(mem_mgr.breakdown().kv_cache_bytes, 0);
        }

        // Dropping model MUST reclaim all weight_bytes back to 0 (JXV-C06)!
        let after = mem_mgr.breakdown();
        assert_eq!(after.weight_bytes, 0);
        assert_eq!(after.kv_cache_bytes, 0);
        assert_eq!(after.total_model_bytes, 0);
    }

    #[test]
    fn transformer_inference_fp32_q8_q4_and_continuous_batching() {
        let host = detect_cpu_capabilities().expect("host");
        let disp = SimdDispatcher::new(&host, None, 4);
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            4,
            SchedulingPolicy::Balanced,
        )));

        let cfg = TransformerConfig {
            vocab_size: 64,
            hidden_dim: 32,
            intermediate_dim: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };

        for fmt in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0] {
            let mem = VirtualMemoryEngine::new(
                "JX-VGPU-CPU-0",
                MemoryPolicy::with_budget(64 * 1024 * 1024),
            );
            let mem_mgr = Arc::new(ModelMemoryManager::new(mem));
            let model = Arc::new(
                TransformerModel::new_deterministic(
                    cfg.clone(),
                    fmt,
                    Arc::clone(&mem_mgr),
                    disp.clone(),
                    Arc::clone(&exec),
                )
                .expect("build model"),
            );

            let adapter = JxAiBackendAdapter::new(InferenceEngine::new(Arc::clone(&model)));
            let res = adapter
                .infer_tokens(&[1, 5, 9, 12], 4)
                .expect("infer tokens");
            assert_eq!(res.generated_tokens.len(), 4);
            assert!(res.prefill_tokens_per_sec > 0.0);
            if fmt != WeightFormat::F32 {
                assert!(res.memory_breakdown.compression_ratio > 3.0);
            }

            // Continuous batching across 3 requests with max_batch_size = 2
            let mut batch_sched = ContinuousBatchScheduler::new(model, 2);
            batch_sched.enqueue(InferenceRequest {
                request_id: 1,
                prompt_tokens: vec![2, 4],
                max_new_tokens: 3,
                eos_token_id: None,
                generation_config: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 2,
                prompt_tokens: vec![1, 5, 9, 12],
                max_new_tokens: 4,
                eos_token_id: None,
                generation_config: None,
            });
            batch_sched.enqueue(InferenceRequest {
                request_id: 3,
                prompt_tokens: vec![7],
                max_new_tokens: 2,
                eos_token_id: None,
                generation_config: None,
            });

            let outputs = batch_sched.run_until_empty().expect("continuous batch");
            assert_eq!(outputs.len(), 3);
            assert_eq!(outputs[1].1, res.generated_tokens);
        }
    }
}
