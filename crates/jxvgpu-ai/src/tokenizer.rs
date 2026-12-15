use std::collections::HashMap;

use jxvgpu_core::{JxError, JxResult};

use crate::gguf::{GgufFile, GgufMetadataValue};

/// Tokenizer algorithm parsed from `tokenizer.ggml.model` in a GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// SentencePiece BPE (`llama`, TinyLlama, Mistral, Stories).
    SentencePiece,
    /// Byte-level BPE (`gpt2`, SmolLM, Llama-3, Qwen2).
    ByteLevelBpe,
}

/// Real GGUF vocabulary & tokenizer supporting both SentencePiece (`llama`) and GPT-2 Byte-Level BPE (`gpt2`).
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    kind: TokenizerKind,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    unk_token_id: u32,
    add_bos_token: bool,
    add_space_prefix: bool,
    byte_tokens: [Option<u32>; 256],
}

impl GgufTokenizer {
    /// Loads vocabulary, scores/merges, and special token IDs directly from a parsed `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> JxResult<Self> {
        let raw_tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_array)
            .ok_or_else(|| {
                JxError::InvalidArgument(
                    "GGUF file missing required 'tokenizer.ggml.tokens' metadata".into(),
                )
            })?;

        if raw_tokens.is_empty() {
            return Err(JxError::InvalidArgument(
                "GGUF tokenizer vocabulary is empty".into(),
            ));
        }

        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id = HashMap::with_capacity(raw_tokens.len());
        let mut byte_tokens = [None; 256];

        for (idx, val) in raw_tokens.iter().enumerate() {
            let tok = val.as_str().ok_or_else(|| {
                JxError::InvalidArgument(format!("tokenizer.ggml.tokens[{idx}] is not a string"))
            })?;
            let id = idx as u32;
            tokens.push(tok.to_string());
            token_to_id.entry(tok.to_string()).or_insert(id);

            // Detect SentencePiece byte fallback tokens `<0x00>` .. `<0xFF>`.
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }

        let scores: Vec<f32> = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(GgufMetadataValue::as_array)
            .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0f32; tokens.len()]);

        let token_types: Vec<i32> = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufMetadataValue::as_array)
            .map(|arr| arr.iter().map(|v| v.as_i32().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1i32; tokens.len()]);

        let mut bpe_ranks = HashMap::new();
        if let Some(merges) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufMetadataValue::as_array)
        {
            for (rank, entry) in merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let model_name = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(GgufMetadataValue::as_str)
            .unwrap_or("llama");

        let kind = if model_name == "gpt2" || (!bpe_ranks.is_empty() && model_name != "llama") {
            TokenizerKind::ByteLevelBpe
        } else {
            TokenizerKind::SentencePiece
        };

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len());
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len());
        let unk_token_id = gguf
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(GgufMetadataValue::as_u32)
            .filter(|&id| (id as usize) < tokens.len())
            .unwrap_or(0);

        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufMetadataValue::as_bool)
            .unwrap_or(kind == TokenizerKind::SentencePiece && bos_token_id.is_some());
        let add_space_prefix = gguf
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(GgufMetadataValue::as_bool)
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        Ok(Self {
            kind,
            tokens,
            scores,
            token_types,
            token_to_id,
            bpe_ranks,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            byte_tokens,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn add_bos_default(&self) -> bool {
        self.add_bos_token
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
        tt == 3 // GGML_TOKEN_TYPE_CONTROL
            || self.bos_token_id == Some(id)
            || self.eos_token_id == Some(id)
    }

    /// Encodes UTF-8 text into model token IDs using the GGUF's native vocabulary and merge rules.
    pub fn encode(&self, text: &str, add_bos: Option<bool>) -> Vec<u32> {
        let mut out = Vec::new();
        let should_bos = add_bos.unwrap_or(self.add_bos_token);
        if should_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        match self.kind {
            TokenizerKind::SentencePiece => self.encode_sentencepiece(text, &mut out),
            TokenizerKind::ByteLevelBpe => self.encode_byte_level_bpe(text, &mut out),
        }
        out
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 4);
        if self.add_space_prefix && !text.starts_with(' ') {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Initial segmentation into known single-char tokens or byte fallback tokens.
        let mut seq: Vec<u32> = Vec::with_capacity(normalized.len());
        let mut buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                seq.push(id);
            } else {
                let mut pushed_byte = false;
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        seq.push(bid);
                        pushed_byte = true;
                    }
                }
                if !pushed_byte {
                    seq.push(self.unk_token_id);
                }
            }
        }

        // Greedy highest-score adjacent pair merging (SentencePiece BPE).
        let mut merged_buf = String::new();
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx: Option<usize> = None;
            let mut best_id: u32 = 0;

            for i in 0..seq.len().saturating_sub(1) {
                merged_buf.clear();
                merged_buf.push_str(&self.tokens[seq[i] as usize]);
                merged_buf.push_str(&self.tokens[seq[i + 1] as usize]);
                if let Some(&cand_id) = self.token_to_id.get(&merged_buf) {
                    let score = self.scores.get(cand_id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                        best_id = cand_id;
                    }
                }
            }

            if let Some(idx) = best_idx {
                seq[idx] = best_id;
                seq.remove(idx + 1);
            } else {
                break;
            }
        }

        out.extend(seq);
    }

    fn encode_byte_level_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Split into simple GPT-2 chunks (leading space attached to word, punctuation separated)
        // so cross-word merges respect whitespace boundaries.
        let chunks = split_bpe_chunks(text);
        let b2u = gpt2_bytes_to_unicode();

        for chunk in chunks {
            let mut syms: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| b2u[b as usize].to_string())
                .collect();

            while syms.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx: Option<usize> = None;
                for i in 0..(syms.len() - 1) {
                    if let Some(&rank) = self.bpe_ranks.get(&(syms[i].clone(), syms[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                if let Some(idx) = best_idx {
                    let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                    syms[idx] = merged;
                    syms.remove(idx + 1);
                } else {
                    break;
                }
            }

            for sym in syms {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    out.push(self.unk_token_id);
                }
            }
        }
    }

    /// Decodes a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        match self.kind {
            TokenizerKind::SentencePiece => {
                self.decode_sentencepiece(token_ids, skip_special_tokens)
            }
            TokenizerKind::ByteLevelBpe => {
                self.decode_byte_level_bpe(token_ids, skip_special_tokens)
            }
        }
    }

    /// Decodes a single token ID into display text (useful for streaming output).
    pub fn decode_token(&self, token_id: u32, skip_special_tokens: bool) -> String {
        self.decode(&[token_id], skip_special_tokens)
    }

    fn decode_sentencepiece(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            let Some(piece) = self.tokens.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_byte_level_bpe(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let u2b = gpt2_unicode_to_bytes();
        let mut raw_bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            let Some(piece) = self.tokens.get(id as usize) else {
                continue;
            };
            for ch in piece.chars() {
                if let Some(&b) = u2b.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

fn split_bpe_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
        } else if i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut direct = [false; 256];
    for b in 33u8..=126 {
        direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        direct[b as usize] = true;
    }

    let mut extra = 0u32;
    for b in 0..256usize {
        if direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

fn gpt2_unicode_to_bytes() -> HashMap<char, u8> {
    let b2u = gpt2_bytes_to_unicode();
    let mut map = HashMap::with_capacity(256);
    for (b, &ch) in b2u.iter().enumerate() {
        map.insert(ch, b as u8);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_synthetic_gguf_v3, GgufFile};

    #[test]
    fn sentencepiece_encode_and_decode_roundtrips() {
        let tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("<s>".into()),
            GgufMetadataValue::String("</s>".into()),
            GgufMetadataValue::String("\u{2581}".into()),
            GgufMetadataValue::String("h".into()),
            GgufMetadataValue::String("i".into()),
            GgufMetadataValue::String("\u{2581}hi".into()),
            GgufMetadataValue::String("\u{2581}h".into()),
            GgufMetadataValue::String("!".into()),
        ];
        let scores = vec![
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(0.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(-1.0),
            GgufMetadataValue::Float32(5.0),
            GgufMetadataValue::Float32(2.0),
            GgufMetadataValue::Float32(0.0),
        ];
        let raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("llama".into()),
                ),
                ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
                ("tokenizer.ggml.scores", GgufMetadataValue::Array(scores)),
                ("tokenizer.ggml.bos_token_id", GgufMetadataValue::UInt32(1)),
                ("tokenizer.ggml.eos_token_id", GgufMetadataValue::UInt32(2)),
            ],
            &[],
        );
        let gguf = GgufFile::from_bytes(raw).expect("gguf");
        let tok = GgufTokenizer::from_gguf(&gguf).expect("tokenizer");
        assert_eq!(tok.kind(), TokenizerKind::SentencePiece);

        let ids = tok.encode("hi!", Some(true));
        assert_eq!(ids, vec![1, 6, 8]); // <s>, ▁hi, !
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, " hi!");
    }

    #[test]
    fn gpt2_bpe_encode_and_decode_roundtrips() {
        let tokens = vec![
            GgufMetadataValue::String("<unk>".into()),
            GgufMetadataValue::String("h".into()),
            GgufMetadataValue::String("i".into()),
            GgufMetadataValue::String("hi".into()),
            GgufMetadataValue::String("\u{0120}".into()), // GPT-2 space
            GgufMetadataValue::String("\u{0120}hi".into()),
        ];
        let merges = vec![
            GgufMetadataValue::String("h i".into()),
            GgufMetadataValue::String("\u{0120} hi".into()),
        ];
        let raw = build_synthetic_gguf_v3(
            &[
                (
                    "tokenizer.ggml.model",
                    GgufMetadataValue::String("gpt2".into()),
                ),
                ("tokenizer.ggml.tokens", GgufMetadataValue::Array(tokens)),
                ("tokenizer.ggml.merges", GgufMetadataValue::Array(merges)),
            ],
            &[],
        );
        let gguf = GgufFile::from_bytes(raw).expect("gguf");
        let tok = GgufTokenizer::from_gguf(&gguf).expect("tokenizer");
        assert_eq!(tok.kind(), TokenizerKind::ByteLevelBpe);

        let ids = tok.encode("hi hi", Some(false));
        assert_eq!(ids, vec![3, 5]);
        assert_eq!(tok.decode(&ids, true), "hi hi");
    }
}
