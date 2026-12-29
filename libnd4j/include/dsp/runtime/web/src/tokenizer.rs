/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! Zero-dependency pure-Rust HuggingFace `tokenizer.json` encoder/decoder,
//! chat template formatter, and logits sampler for WebAssembly + WebGPU LLM chat.
//!
//! Supports:
//! - Byte-level BPE (GPT-2 / Qwen / Llama 3 / Mistral / DeepSeek) and Metaspace BPE
//! - Unigram / SentencePiece (`▁` prefix, Viterbi best-segmentation)
//! - WordPiece (`##` continuation prefix)
//! - Special / added token exact-match splitting
//! - Auto-detected chat templates (ChatML, Llama 3, Gemma, Phi-3, Mistral/Llama-2)
//! - Greedy argmax and temperature + top-k + top-p sampling over F32 logits

use std::collections::{HashMap, HashSet};
use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("invalid tokenizer JSON: {0}")]
    InvalidJson(String),
    #[error("unsupported tokenizer model type: {0}")]
    UnsupportedModel(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    Bpe,
    Unigram,
    WordPiece,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizerMode {
    ByteLevel,
    Metaspace(char),
    Whitespace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateStyle {
    ChatMl,
    Llama3,
    Gemma,
    Phi3,
    Mistral,
    Plain,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct WebTokenizer {
    kind: ModelKind,
    pre_mode: PreTokenizerMode,
    vocab: HashMap<String, i32>,
    id_to_token: HashMap<i32, String>,
    merges: HashMap<(String, String), usize>,
    unigram_scores: HashMap<String, f32>,
    added_tokens: Vec<(String, i32, bool)>,
    special_ids: HashSet<i32>,
    unk_id: Option<i32>,
    bos_id: Option<i32>,
    eos_ids: Vec<i32>,
    chat_style: ChatTemplateStyle,
    continuing_subword_prefix: String,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl WebTokenizer {
    pub fn from_json(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
        generation_config_json: Option<&str>,
    ) -> Result<Self, TokenizerError> {
        let root: Value = serde_json::from_str(tokenizer_json)
            .map_err(|e| TokenizerError::InvalidJson(e.to_string()))?;

        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::InvalidJson("missing 'model' object".into()))?;
        let raw_type = model
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("BPE");

        let kind = match raw_type {
            "BPE" => ModelKind::Bpe,
            "Unigram" => ModelKind::Unigram,
            "WordPiece" => ModelKind::WordPiece,
            other => return Err(TokenizerError::UnsupportedModel(other.to_string())),
        };

        let mut vocab: HashMap<String, i32> = HashMap::new();
        let mut id_to_token: HashMap<i32, String> = HashMap::new();
        let mut unigram_scores: HashMap<String, f32> = HashMap::new();

        match kind {
            ModelKind::Bpe | ModelKind::WordPiece => {
                if let Some(obj) = model.get("vocab").and_then(|v| v.as_object()) {
                    for (tok, id_val) in obj {
                        if let Some(id) = id_val.as_i64() {
                            let id32 = id as i32;
                            vocab.insert(tok.clone(), id32);
                            id_to_token.insert(id32, tok.clone());
                        }
                    }
                }
            }
            ModelKind::Unigram => {
                if let Some(arr) = model.get("vocab").and_then(|v| v.as_array()) {
                    for (idx, item) in arr.iter().enumerate() {
                        if let Some(pair) = item.as_array() {
                            if let Some(tok) = pair.first().and_then(|v| v.as_str()) {
                                let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(-10.0) as f32;
                                let id32 = idx as i32;
                                vocab.insert(tok.to_string(), id32);
                                id_to_token.insert(id32, tok.to_string());
                                unigram_scores.insert(tok.to_string(), score);
                            }
                        }
                    }
                }
            }
        }

        let mut merges: HashMap<(String, String), usize> = HashMap::new();
        if let Some(arr) = model.get("merges").and_then(|v| v.as_array()) {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(line) = m.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = m.as_array() {
                    if let (Some(a), Some(b)) = (
                        pair.first().and_then(|v| v.as_str()),
                        pair.get(1).and_then(|v| v.as_str()),
                    ) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let mut added_tokens: Vec<(String, i32, bool)> = Vec::new();
        let mut special_ids: HashSet<i32> = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in arr {
                let Some(content) = entry.get("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(id) = entry.get("id").and_then(|v| v.as_i64()) else {
                    continue;
                };
                let special = entry.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                let id32 = id as i32;
                vocab.entry(content.to_string()).or_insert(id32);
                id_to_token.entry(id32).or_insert_with(|| content.to_string());
                if special {
                    special_ids.insert(id32);
                }
                if !content.is_empty() {
                    added_tokens.push((content.to_string(), id32, special));
                }
            }
        }
        // Longest-first for deterministic greedy matching of special tokens
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pre_mode = detect_pre_tokenizer(&root, kind);
        let continuing_subword_prefix = model
            .get("continuing_subword_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("##")
            .to_string();

        let unk_id = model
            .get("unk_id")
            .and_then(|v| v.as_i64())
            .map(|x| x as i32)
            .or_else(|| {
                model
                    .get("unk_token")
                    .and_then(|v| v.as_str())
                    .and_then(|t| vocab.get(t).copied())
            })
            .or_else(|| vocab.get("<unk>").copied())
            .or_else(|| vocab.get("[UNK]").copied());

        let tok_cfg: Option<Value> = tokenizer_config_json
            .and_then(|s| serde_json::from_str(s).ok());
        let gen_cfg: Option<Value> = generation_config_json
            .and_then(|s| serde_json::from_str(s).ok());

        let bos_id = extract_token_id_from_cfg(tok_cfg.as_ref(), "bos_token", &vocab)
            .or_else(|| gen_cfg.as_ref().and_then(|c| c.get("bos_token_id")).and_then(|v| v.as_i64()).map(|x| x as i32));

        let mut eos_ids: Vec<i32> = Vec::new();
        if let Some(cfg) = gen_cfg.as_ref() {
            collect_eos_ids(cfg.get("eos_token_id"), &mut eos_ids);
        }
        if let Some(cfg) = tok_cfg.as_ref() {
            if let Some(id) = extract_token_id_from_cfg(Some(cfg), "eos_token", &vocab) {
                push_unique(&mut eos_ids, id);
            }
        }
        for common_eos in ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|end|>", "</s>"] {
            if let Some(&id) = vocab.get(common_eos) {
                if eos_ids.is_empty() || common_eos == "<|im_end|>" || common_eos == "<|eot_id|>" {
                    push_unique(&mut eos_ids, id);
                }
            }
        }

        let chat_style = detect_chat_style(tok_cfg.as_ref(), &vocab);
        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            kind,
            pre_mode,
            vocab,
            id_to_token,
            merges,
            unigram_scores,
            added_tokens,
            special_ids,
            unk_id,
            bos_id,
            eos_ids,
            chat_style,
            continuing_subword_prefix,
            byte_encoder,
            byte_decoder,
        })
    }

    pub fn vocab_size(&self) -> usize {
        let max_id_plus_one = self
            .id_to_token
            .keys()
            .copied()
            .filter(|&id| id >= 0)
            .max()
            .map(|m| (m as usize) + 1)
            .unwrap_or(0);
        self.vocab.len().max(max_id_plus_one)
    }

    pub fn eos_ids(&self) -> &[i32] {
        &self.eos_ids
    }

    pub fn chat_style(&self) -> ChatTemplateStyle {
        self.chat_style
    }

    /// Format a slice of `{role, content}` chat messages according to the detected template.
    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        match self.chat_style {
            ChatTemplateStyle::ChatMl => {
                for m in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(&m.role);
                    out.push('\n');
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplateStyle::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for m in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&m.role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&m.content);
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateStyle::Gemma => {
                for m in messages {
                    let role = if m.role == "assistant" { "model" } else { "user" };
                    out.push_str("<start_of_turn>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&m.content);
                    out.push_str("<end_of_turn>\n");
                }
                out.push_str("<start_of_turn>model\n");
            }
            ChatTemplateStyle::Phi3 => {
                for m in messages {
                    out.push_str("<|");
                    out.push_str(&m.role);
                    out.push_str("|>\n");
                    out.push_str(&m.content);
                    out.push_str("<|end|>\n");
                }
                out.push_str("<|assistant|>\n");
            }
            ChatTemplateStyle::Mistral => {
                for m in messages {
                    if m.role == "assistant" {
                        out.push_str(&m.content);
                        out.push_str("</s>");
                    } else {
                        out.push_str("[INST] ");
                        out.push_str(&m.content);
                        out.push_str(" [/INST]");
                    }
                }
            }
            ChatTemplateStyle::Plain => {
                for m in messages {
                    out.push_str(&m.role);
                    out.push_str(": ");
                    out.push_str(&m.content);
                    out.push('\n');
                }
                out.push_str("assistant: ");
            }
        }
        out
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<i32> {
        let mut ids = Vec::new();
        if add_special_tokens {
            if let Some(bos) = self.bos_id {
                // Avoid duplicating BOS if the formatted prompt already begins with it
                let bos_str = self.id_to_token.get(&bos).map(|s| s.as_str()).unwrap_or("");
                if bos_str.is_empty() || !text.starts_with(bos_str) {
                    ids.push(bos);
                }
            }
        }

        // Split input around exact added/special tokens first
        let mut pos = 0usize;
        while pos < text.len() {
            let mut best_match: Option<(usize, usize, i32)> = None;
            let rest = &text[pos..];
            for (tok, id, _) in &self.added_tokens {
                if let Some(rel) = rest.find(tok.as_str()) {
                    let abs = pos + rel;
                    let replace = match best_match {
                        None => true,
                        Some((best_start, best_len, _)) => {
                            abs < best_start || (abs == best_start && tok.len() > best_len)
                        }
                    };
                    if replace {
                        best_match = Some((abs, tok.len(), *id));
                    }
                }
            }

            match best_match {
                Some((m_start, m_len, m_id)) => {
                    if m_start > pos {
                        self.encode_plain(&text[pos..m_start], &mut ids);
                    }
                    ids.push(m_id);
                    pos = m_start + m_len;
                }
                None => {
                    self.encode_plain(&text[pos..], &mut ids);
                    break;
                }
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut pieces = String::new();
        let mut raw_bytes: Vec<u8> = Vec::new();
        let flush_bytes = |raw: &mut Vec<u8>, out: &mut String| {
            if !raw.is_empty() {
                out.push_str(&String::from_utf8_lossy(raw));
                raw.clear();
            }
        };

        for &id in ids {
            if skip_special_tokens && self.special_ids.contains(&id) {
                continue;
            }
            let Some(tok) = self.id_to_token.get(&id) else {
                continue;
            };
            if self.special_ids.contains(&id) {
                flush_bytes(&mut raw_bytes, &mut pieces);
                pieces.push_str(tok);
                continue;
            }
            match self.pre_mode {
                PreTokenizerMode::ByteLevel => {
                    for ch in tok.chars() {
                        if let Some(&b) = self.byte_decoder.get(&ch) {
                            raw_bytes.push(b);
                        } else {
                            flush_bytes(&mut raw_bytes, &mut pieces);
                            pieces.push(ch);
                        }
                    }
                }
                PreTokenizerMode::Metaspace(rep) => {
                    for ch in tok.chars() {
                        if ch == rep {
                            pieces.push(' ');
                        } else {
                            pieces.push(ch);
                        }
                    }
                }
                PreTokenizerMode::Whitespace => {
                    if let Some(stripped) = tok.strip_prefix(&self.continuing_subword_prefix) {
                        pieces.push_str(stripped);
                    } else {
                        if !pieces.is_empty() && !pieces.ends_with(' ') {
                            pieces.push(' ');
                        }
                        pieces.push_str(tok);
                    }
                }
            }
        }
        flush_bytes(&mut raw_bytes, &mut pieces);
        if matches!(self.pre_mode, PreTokenizerMode::Metaspace(_)) {
            if let Some(stripped) = pieces.strip_prefix(' ') {
                return stripped.to_string();
            }
        }
        pieces
    }

    fn encode_plain(&self, chunk: &str, out: &mut Vec<i32>) {
        if chunk.is_empty() {
            return;
        }
        match self.kind {
            ModelKind::Bpe => self.encode_bpe(chunk, out),
            ModelKind::Unigram => self.encode_unigram(chunk, out),
            ModelKind::WordPiece => self.encode_wordpiece(chunk, out),
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<i32>) {
        let words = pretokenize_words(text, self.pre_mode);
        for word in words {
            let encoded = match self.pre_mode {
                PreTokenizerMode::ByteLevel => word
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_encoder[b as usize])
                    .collect::<String>(),
                PreTokenizerMode::Metaspace(rep) => word.replace(' ', &rep.to_string()),
                PreTokenizerMode::Whitespace => word,
            };
            let mut syms: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
            if syms.is_empty() {
                continue;
            }
            while syms.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..(syms.len() - 1) {
                    if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", syms[idx], syms[idx + 1]);
                syms[idx] = merged;
                syms.remove(idx + 1);
            }
            for s in syms {
                if let Some(&id) = self.vocab.get(&s) {
                    out.push(id);
                } else if let Some(unk) = self.unk_id {
                    out.push(unk);
                }
            }
        }
    }

    fn encode_unigram(&self, text: &str, out: &mut Vec<i32>) {
        let rep = match self.pre_mode {
            PreTokenizerMode::Metaspace(c) => c,
            _ => '\u{2581}',
        };
        let normalized = format!("{}{}", rep, text.replace(' ', &rep.to_string()));
        let chars: Vec<char> = normalized.chars().collect();
        let n = chars.len();
        if n == 0 {
            return;
        }
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev: Vec<(usize, i32)> = vec![(0, self.unk_id.unwrap_or(0)); n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            let max_end = (i + 32).min(n);
            let mut piece = String::new();
            let mut matched_any = false;
            for j in (i + 1)..=max_end {
                piece.push(chars[j - 1]);
                if let Some(&id) = self.vocab.get(&piece) {
                    let sc = self.unigram_scores.get(&piece).copied().unwrap_or(-10.0);
                    let cand = best_score[i] + sc;
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        best_prev[j] = (i, id);
                    }
                    matched_any = true;
                }
            }
            if !matched_any {
                let cand = best_score[i] - 50.0;
                if cand > best_score[i + 1] {
                    best_score[i + 1] = cand;
                    best_prev[i + 1] = (i, self.unk_id.unwrap_or(0));
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (prev, id) = best_prev[cur];
            rev.push(id);
            if prev == cur {
                break;
            }
            cur = prev;
        }
        rev.reverse();
        out.extend(rev);
    }

    fn encode_wordpiece(&self, text: &str, out: &mut Vec<i32>) {
        for word in text.split_whitespace() {
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0usize;
            let mut sub_ids = Vec::new();
            let mut failed = false;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found = None;
                while end > start {
                    let sub: String = chars[start..end].iter().collect();
                    let cand = if start == 0 {
                        sub
                    } else {
                        format!("{}{}", self.continuing_subword_prefix, sub)
                    };
                    if let Some(&id) = self.vocab.get(&cand) {
                        found = Some((end, id));
                        break;
                    }
                    end -= 1;
                }
                match found {
                    Some((next_start, id)) => {
                        sub_ids.push(id);
                        start = next_start;
                    }
                    None => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                if let Some(unk) = self.unk_id {
                    out.push(unk);
                }
            } else {
                out.extend(sub_ids);
            }
        }
    }
}

/// Extract the final sequence position's vocabulary logit slice without shifting token IDs
/// when the model's LM head is padded beyond `tokenizer_vocab_size` (e.g. `[1, 1, 65536]`
/// logits paired with a `64402`-token tokenizer).
pub fn extract_last_position_logits<'a>(
    floats: &'a [f32],
    output_shape: &[i64],
    tokenizer_vocab_size: usize,
) -> &'a [f32] {
    if floats.is_empty() {
        return floats;
    }
    let model_vocab = output_shape
        .last()
        .copied()
        .filter(|&d| d > 0)
        .map(|d| d as usize);
    let last_pos = match model_vocab {
        Some(mv) if floats.len() >= mv => &floats[floats.len() - mv..],
        _ => {
            if tokenizer_vocab_size > 0 && floats.len() > tokenizer_vocab_size {
                if floats.len() % tokenizer_vocab_size == 0 {
                    &floats[floats.len() - tokenizer_vocab_size..]
                } else {
                    &floats[..tokenizer_vocab_size]
                }
            } else {
                floats
            }
        }
    };
    if tokenizer_vocab_size > 0 && tokenizer_vocab_size < last_pos.len() {
        &last_pos[..tokenizer_vocab_size]
    } else {
        last_pos
    }
}

/// Sample a token ID from a single-position logits slice.
/// Uses deterministic greedy argmax when `temperature <= 0.0`, otherwise temperature + top-k + top-p.
pub fn sample_next_token(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u32,
) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as i32;
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && pairs.len() > top_k {
        pairs.truncate(top_k);
    }

    let max_logit = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f32;
    for (idx, v) in pairs {
        let p = (v - max_logit).exp();
        sum += p;
        probs.push((idx, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0 as i32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= top_p {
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

    // Xorshift32 deterministic PRNG in [0, 1)
    let mut x = if seed == 0 { 0x9e37_79b9 } else { seed };
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    let r = (x as f32) / (u32::MAX as f32);

    let mut cdf = 0.0f32;
    for &(idx, p) in &probs {
        cdf += p;
        if r <= cdf {
            return idx as i32;
        }
    }
    probs.last().map(|&(i, _)| i as i32).unwrap_or(0)
}

fn pretokenize_words(text: &str, mode: PreTokenizerMode) -> Vec<String> {
    match mode {
        PreTokenizerMode::ByteLevel => {
            // Split on GPT-2/Qwen-style word boundaries preserving leading whitespace on each word
            let mut out = Vec::new();
            let mut cur = String::new();
            let mut prev_ws = false;
            let mut prev_punct = false;
            for ch in text.chars() {
                let is_ws = ch.is_whitespace();
                let is_punct = !is_ws && !ch.is_alphanumeric() && ch != '\'';
                if !cur.is_empty() {
                    let start_new = if is_ws && !prev_ws {
                        true
                    } else if is_punct {
                        true
                    } else if prev_punct && !is_ws {
                        true
                    } else {
                        false
                    };
                    if start_new {
                        out.push(std::mem::take(&mut cur));
                    }
                }
                cur.push(ch);
                prev_ws = is_ws;
                prev_punct = is_punct;
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        }
        PreTokenizerMode::Metaspace(_) => vec![format!(" {}", text)],
        PreTokenizerMode::Whitespace => text.split_whitespace().map(|s| s.to_string()).collect(),
    }
}

fn detect_pre_tokenizer(root: &Value, kind: ModelKind) -> PreTokenizerMode {
    if kind == ModelKind::WordPiece {
        return PreTokenizerMode::Whitespace;
    }
    if let Some(pre) = root.get("pre_tokenizer") {
        let s = pre.to_string();
        if s.contains("\"ByteLevel\"") {
            return PreTokenizerMode::ByteLevel;
        }
        if s.contains("\"Metaspace\"") {
            let rep = pre
                .get("replacement")
                .and_then(|v| v.as_str())
                .and_then(|r| r.chars().next())
                .unwrap_or('\u{2581}');
            return PreTokenizerMode::Metaspace(rep);
        }
    }
    if let Some(dec) = root.get("decoder") {
        let s = dec.to_string();
        if s.contains("\"ByteLevel\"") {
            return PreTokenizerMode::ByteLevel;
        }
        if s.contains("\"Metaspace\"") {
            return PreTokenizerMode::Metaspace('\u{2581}');
        }
    }
    match kind {
        ModelKind::Bpe => PreTokenizerMode::ByteLevel,
        ModelKind::Unigram => PreTokenizerMode::Metaspace('\u{2581}'),
        ModelKind::WordPiece => PreTokenizerMode::Whitespace,
    }
}

fn detect_chat_style(tok_cfg: Option<&Value>, vocab: &HashMap<String, i32>) -> ChatTemplateStyle {
    if let Some(tmpl) = tok_cfg.and_then(|c| c.get("chat_template")).and_then(|v| v.as_str()) {
        if tmpl.contains("<|im_start|>") {
            return ChatTemplateStyle::ChatMl;
        }
        if tmpl.contains("<|start_header_id|>") {
            return ChatTemplateStyle::Llama3;
        }
        if tmpl.contains("<start_of_turn>") {
            return ChatTemplateStyle::Gemma;
        }
        if tmpl.contains("<|assistant|>") {
            return ChatTemplateStyle::Phi3;
        }
        if tmpl.contains("[INST]") {
            return ChatTemplateStyle::Mistral;
        }
    }
    if vocab.contains_key("<|im_start|>") {
        ChatTemplateStyle::ChatMl
    } else if vocab.contains_key("<|start_header_id|>") {
        ChatTemplateStyle::Llama3
    } else if vocab.contains_key("<start_of_turn>") {
        ChatTemplateStyle::Gemma
    } else if vocab.contains_key("<|assistant|>") {
        ChatTemplateStyle::Phi3
    } else if vocab.contains_key("[INST]") {
        ChatTemplateStyle::Mistral
    } else {
        ChatTemplateStyle::Plain
    }
}

fn extract_token_id_from_cfg(
    cfg: Option<&Value>,
    key: &str,
    vocab: &HashMap<String, i32>,
) -> Option<i32> {
    let val = cfg?.get(key)?;
    if let Some(s) = val.as_str() {
        return vocab.get(s).copied();
    }
    if let Some(s) = val.get("content").and_then(|v| v.as_str()) {
        return vocab.get(s).copied();
    }
    None
}

fn collect_eos_ids(val: Option<&Value>, out: &mut Vec<i32>) {
    let Some(v) = val else {
        return;
    };
    if let Some(id) = v.as_i64() {
        push_unique(out, id as i32);
    } else if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(id) = item.as_i64() {
                push_unique(out, id as i32);
            }
        }
    }
}

fn push_unique(vec: &mut Vec<i32>, id: i32) {
    if !vec.contains(&id) {
        vec.push(id);
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut direct = [false; 256];
    for b in 33..=126usize {
        direct[b] = true;
    }
    for b in 161..=172usize {
        direct[b] = true;
    }
    for b in 174..=255usize {
        direct[b] = true;
    }

    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        encoder[b] = ch;
        decoder.insert(ch, b as u8);
    }
    (encoder, decoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_byte_level_round_trip_and_chatml_template() {
        let tok_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
                    "he": 8, "ll": 9, "hel": 10, "hell": 11, "hello": 12,
                    "Ġw": 13, "Ġwo": 14, "Ġwor": 15, "Ġworl": 16, "Ġworld": 17,
                    "<|im_start|>": 18, "<|im_end|>": 19, "\n": 20, "Ċ": 21
                },
                "merges": [
                    "h e", "he l", "hel l", "hell o",
                    "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"
                ]
            },
            "pre_tokenizer": { "type": "ByteLevel" },
            "added_tokens": [
                { "id": 18, "content": "<|im_start|>", "special": true },
                { "id": 19, "content": "<|im_end|>", "special": true }
            ]
        })
        .to_string();

        let tok = WebTokenizer::from_json(&tok_json, None, None).unwrap();
        assert_eq!(tok.chat_style(), ChatTemplateStyle::ChatMl);
        assert_eq!(tok.eos_ids(), &[19]);

        let ids = tok.encode("hello world", false);
        assert_eq!(ids, vec![12, 17]);
        assert_eq!(tok.decode(&ids, true), "hello world");

        let prompt = tok.format_chat(&[ChatMessage {
            role: "user".into(),
            content: "hello".into(),
        }]);
        assert!(prompt.starts_with("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"));
        let prompt_ids = tok.encode(&prompt, false);
        assert_eq!(prompt_ids[0], 18);
        assert!(prompt_ids.contains(&19));
    }

    #[test]
    fn unigram_and_wordpiece_and_sampling_work() {
        let unigram_json = serde_json::json!({
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["▁hello", -1.0],
                    ["▁world", -1.2],
                    ["▁", -5.0]
                ]
            }
        })
        .to_string();
        let u = WebTokenizer::from_json(&unigram_json, None, None).unwrap();
        let uids = u.encode("hello world", false);
        assert_eq!(uids, vec![1, 2]);
        assert_eq!(u.decode(&uids, true), "hello world");

        let wp_json = serde_json::json!({
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": { "[UNK]": 0, "play": 1, "##ing": 2 }
            }
        })
        .to_string();
        let wp = WebTokenizer::from_json(&wp_json, None, None).unwrap();
        let wp_ids = wp.encode("playing", false);
        assert_eq!(wp_ids, vec![1, 2]);
        assert_eq!(wp.decode(&wp_ids, true), "playing");

        let logits = vec![-2.0, 0.5, 4.2, 1.1];
        assert_eq!(sample_next_token(&logits, 0.0, 0, 1.0, 42), 2);
        let sampled = sample_next_token(&logits, 0.7, 2, 0.9, 12345);
        assert!(sampled == 2 || sampled == 3);
    }

    #[test]
    fn extract_last_position_logits_handles_padded_model_vocab_without_shifting() {
        // Single-token logits [1, 1, 65536] paired with a 64402-token tokenizer (LFM2.5):
        // token ID 1098 (< 65536 - 64402 = 1134) MUST NOT be chopped off, and padded slots
        // >= 64402 must be excluded rather than shifting token indices.
        let mut single = vec![-10.0f32; 65536];
        single[1098] = 27.04;
        single[41677] = 18.4;
        single[65000] = 999.0; // padded out-of-vocab slot
        let slice = extract_last_position_logits(&single, &[1, 1, 65536], 64402);
        assert_eq!(slice.len(), 64402);
        assert_eq!(sample_next_token(slice, 0.0, 40, 0.95, 42), 1098);

        // Multi-token logits [1, 3, 65536]: pick the 3rd position [2*65536 .. 2*65536+64402]
        let mut multi = vec![-10.0f32; 3 * 65536];
        multi[1098] = 50.0; // position 0 (ignored)
        multi[2 * 65536 + 41677] = 22.5; // position 2 (selected)
        multi[2 * 65536 + 65000] = 999.0; // position 2 padding (excluded)
        let multi_slice = extract_last_position_logits(&multi, &[1, 3, 65536], 64402);
        assert_eq!(multi_slice.len(), 64402);
        assert_eq!(sample_next_token(multi_slice, 0.0, 40, 0.95, 42), 41677);

        // Empty-shape fallback: padded single position vs exact multiple positions
        let padded_no_shape = extract_last_position_logits(&single, &[], 64402);
        assert_eq!(padded_no_shape.len(), 64402);
        assert_eq!(sample_next_token(padded_no_shape, 0.0, 40, 0.95, 42), 1098);

        let mut exact_multi = vec![0.0f32; 3 * 16];
        exact_multi[2 * 16 + 5] = 9.0;
        let exact_slice = extract_last_position_logits(&exact_multi, &[], 16);
        assert_eq!(exact_slice.len(), 16);
        assert_eq!(sample_next_token(exact_slice, 0.0, 40, 0.95, 42), 5);
    }
}
