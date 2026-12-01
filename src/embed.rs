use std::borrow::Cow;
use std::cell::RefCell;
use std::env;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

/// Official EmbeddingGemma 2 asymmetric `CodeRetrieval` query instruction prefix.
pub const EMBEDDINGGEMMA_QUERY_PREFIX: &str = "task: code retrieval | query: ";

/// Official EmbeddingGemma 2 asymmetric `CodeRetrieval` document instruction template.
/// When `{title}` is present, `format_document_with_prefix` extracts `path :: symbol_name`
/// from a leading `// ...` header line, falling back to `none` when untitled.
pub const EMBEDDINGGEMMA_DOC_PREFIX: &str = "title: {title} | text: ";

/// Format a document string with `doc_prefix`, populating `{title}` from a leading
/// `// {path} :: {symbol_name}` header line when present, or `none` when untitled.
pub fn format_document_with_prefix<'a>(doc_prefix: &str, text: &'a str) -> Cow<'a, str> {
    if doc_prefix.is_empty() {
        return Cow::Borrowed(text);
    }
    if doc_prefix.contains("{title}") {
        if let Some(rest) = text.strip_prefix("// ") {
            if let Some(nl) = rest.find('\n') {
                let header = rest[..nl].trim();
                let body = &rest[nl + 1..];
                if !header.is_empty() {
                    return Cow::Owned(format!("{}{}", doc_prefix.replace("{title}", header), body));
                }
            }
        }
        return Cow::Owned(format!("{}{}", doc_prefix.replace("{title}", "none"), text));
    }
    Cow::Owned(format!("{doc_prefix}{text}"))
}

/// Short deterministic fingerprint for non-empty query/document prefixes so vector cache keys
/// stay isolated whenever prompt formatting changes.
pub fn prefix_cache_fingerprint(query_prefix: &str, doc_prefix: &str) -> Option<String> {
    if query_prefix.is_empty() && doc_prefix.is_empty() {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(query_prefix.as_bytes());
    hasher.update(b"\0");
    hasher.update(doc_prefix.as_bytes());
    let hex = hasher.finalize().to_hex();
    Some(hex[..8].to_string())
}

/// Compute the SQLite vector cache key for `model_id` and its active query/document prefixes.
/// Unprefixed models keep `model_id` verbatim for backward compatibility.
pub fn format_vector_cache_key<'a>(
    model_id: &'a str,
    query_prefix: &str,
    doc_prefix: &str,
) -> Cow<'a, str> {
    match prefix_cache_fingerprint(query_prefix, doc_prefix) {
        Some(fp) => Cow::Owned(format!("{model_id}@p:{fp}")),
        None => Cow::Borrowed(model_id),
    }
}

/// Scalar-quantized embedding vector (`i8` values in `[-127, 127]` plus `scale`).
#[derive(Debug, Clone)]
pub struct QuantizedVec {
    pub scale: f32,
    pub data: Vec<i8>,
}

/// Quantize an L2-normalized `f32` embedding vector to `i8` with per-vector max-abs scaling.
pub fn quantize_f32_to_i8(vec: &[f32]) -> QuantizedVec {
    let max_abs = vec.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let scale = if max_abs > 1e-12 {
        max_abs / 127.0
    } else {
        1.0 / 127.0
    };
    let inv = 1.0 / scale;
    let data = vec
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    QuantizedVec { scale, data }
}

/// 8-way unrolled `i8` dot product accumulating into `i32` (auto-vectorizable on NEON/AVX).
#[inline]
pub fn dot_product_i8_unrolled(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    let mut s0 = 0_i32;
    let mut s1 = 0_i32;
    let mut s2 = 0_i32;
    let mut s3 = 0_i32;
    let mut s4 = 0_i32;
    let mut s5 = 0_i32;
    let mut s6 = 0_i32;
    let mut s7 = 0_i32;

    let chunks = len / 8;
    for i in 0..chunks {
        let base = i * 8;
        s0 += (a[base] as i32) * (b[base] as i32);
        s1 += (a[base + 1] as i32) * (b[base + 1] as i32);
        s2 += (a[base + 2] as i32) * (b[base + 2] as i32);
        s3 += (a[base + 3] as i32) * (b[base + 3] as i32);
        s4 += (a[base + 4] as i32) * (b[base + 4] as i32);
        s5 += (a[base + 5] as i32) * (b[base + 5] as i32);
        s6 += (a[base + 6] as i32) * (b[base + 6] as i32);
        s7 += (a[base + 7] as i32) * (b[base + 7] as i32);
    }

    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..len {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

/// Approximate cosine similarity between two `i8`-quantized unit vectors.
#[inline]
pub fn cosine_similarity_i8(a: &[i8], scale_a: f32, b: &[i8], scale_b: f32) -> f32 {
    let dot = dot_product_i8_unrolled(a, b) as f32;
    (dot * (scale_a * scale_b)).clamp(-1.0, 1.0)
}

/// Pluggable embedding backend trait.
pub trait Embedder: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn backend_detail(&self) -> String;
    fn model_id(&self) -> &str;
    /// Internal SQLite cache key isolating vectors by model and active prompt prefixes.
    fn vector_cache_key(&self) -> Cow<'_, str> {
        Cow::Borrowed(self.model_id())
    }
    fn dims(&self) -> usize;
    fn configured_dims(&self) -> Option<usize> {
        Some(self.dims())
    }
    fn is_local_fast(&self) -> bool {
        false
    }
    fn embed_text(&self, text: &str) -> Result<Vec<f32>>;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_text(query)
    }
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed_text(t)).collect()
    }
    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch(texts)
    }
    fn embed_text_quantized(&self, text: &str) -> Result<QuantizedVec> {
        Ok(quantize_f32_to_i8(&self.embed_text(text)?))
    }
}

/// Explicit configuration for selecting and initializing an embedder without mutating process env.
#[derive(Debug, Clone, Default)]
pub struct EmbedConfig {
    pub device: Option<String>,
    pub verbose: bool,
}

/// Select the active embedder using environment defaults.
pub fn default_embedder() -> Result<Box<dyn Embedder>> {
    default_embedder_with_config(&EmbedConfig::default())
}

/// Select the active embedder by priority using `cfg` overrides over environment variables:
/// 1. `EMBEDDING_URL` env var -> `OpenAICompatibleEmbedder` (HTTP BYOEmbeddings)
/// 2. Active GGUF model in local registry -> `LazyLlamaEmbedder` (lazy mmap `llama-cpp-4`)
/// 3. Zero-dependency fallback -> `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`)
pub fn default_embedder_with_config(cfg: &EmbedConfig) -> Result<Box<dyn Embedder>> {
    if let Ok(url) = env::var("EMBEDDING_URL") {
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            return Ok(Box::new(OpenAICompatibleEmbedder::from_env(
                trimmed.to_string(),
            )));
        }
    }

    let disable_local = env::var("LATTICE_NO_LOCAL_MODEL")
        .map(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if !disable_local {
        if let Some(model_dir) = crate::model_registry::resolve_active_model_dir()? {
            return Ok(Box::new(
                crate::llama_embed::LazyLlamaEmbedder::from_dir_with_config(
                    &model_dir,
                    cfg.device.clone(),
                    cfg.verbose,
                )?,
            ));
        }
    }

    Ok(Box::new(DeterministicFeatureHasherEmbedder::new(256)))
}

/// Synchronous HTTP embedding provider supporting OpenAI-compatible `/v1/embeddings`
/// batch requests (chunks of 64) and Ollama `/api/embed` or legacy `/api/embeddings`.
pub struct OpenAICompatibleEmbedder {
    url: String,
    api_key: Option<String>,
    model: String,
    target_dims: Option<usize>,
    agent: ureq::Agent,
}

#[derive(Serialize)]
struct OpenAIEmbedReq<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Serialize)]
struct OllamaEmbedReq<'a> {
    model: &'a str,
    prompt: &'a str,
}

#[derive(Deserialize)]
struct OpenAIEmbedResp {
    data: Vec<OpenAIEmbedItem>,
}

#[derive(Deserialize)]
struct OpenAIEmbedItem {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OllamaSingleResp {
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OllamaBatchResp {
    embeddings: Vec<Vec<f32>>,
}

impl OpenAICompatibleEmbedder {
    pub fn new(
        url: String,
        model: String,
        api_key: Option<String>,
        target_dims: Option<usize>,
    ) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(60)))
            .build()
            .into();

        Self {
            url,
            api_key,
            model,
            target_dims,
            agent,
        }
    }

    pub fn from_env(url: String) -> Self {
        let api_key = env::var("EMBEDDING_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let model = env::var("EMBEDDING_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "nomic-embed-text".to_string());
        let target_dims = env::var("EMBEDDING_DIMS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&d| d > 0);

        Self::new(url, model, api_key, target_dims)
    }

    fn is_ollama_legacy(&self) -> bool {
        self.url.trim_end_matches('/').ends_with("/api/embeddings")
    }

    fn is_nomic(&self) -> bool {
        self.model.to_ascii_lowercase().contains("nomic-embed")
    }

    fn is_embeddinggemma(&self) -> bool {
        let lower = self.model.to_ascii_lowercase();
        lower.contains("embeddinggemma") || lower.contains("gemma-embedding")
    }

    fn finalize_vec(&self, mut vec: Vec<f32>) -> Vec<f32> {
        if let Some(d) = self.target_dims {
            if vec.len() > d {
                vec.truncate(d);
            }
        }
        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for OpenAICompatibleEmbedder {
    fn backend_name(&self) -> &'static str {
        "OpenAICompatibleEmbedder"
    }

    fn backend_detail(&self) -> String {
        self.url.clone()
    }

    fn model_id(&self) -> &str {
        &self.model
    }

    fn vector_cache_key(&self) -> Cow<'_, str> {
        if self.is_embeddinggemma() {
            format_vector_cache_key(
                &self.model,
                EMBEDDINGGEMMA_QUERY_PREFIX,
                EMBEDDINGGEMMA_DOC_PREFIX,
            )
        } else {
            Cow::Borrowed(&self.model)
        }
    }

    fn dims(&self) -> usize {
        self.target_dims.unwrap_or(768)
    }

    fn configured_dims(&self) -> Option<usize> {
        self.target_dims
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[text])?;
        batch
            .pop()
            .ok_or_else(|| anyhow!("embedding endpoint returned empty batch"))
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        if self.is_nomic() {
            let prefixed = format!("search_query: {query}");
            self.embed_text(&prefixed)
        } else if self.is_embeddinggemma() {
            let prefixed = format!("{EMBEDDINGGEMMA_QUERY_PREFIX}{query}");
            self.embed_text(&prefixed)
        } else {
            self.embed_text(query)
        }
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if self.is_nomic() {
            let prefixed: Vec<String> = texts
                .iter()
                .map(|t| format!("search_document: {t}"))
                .collect();
            let refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
            return self.embed_batch(&refs);
        }
        if self.is_embeddinggemma() {
            let formatted: Vec<Cow<'_, str>> = texts
                .iter()
                .map(|t| format_document_with_prefix(EMBEDDINGGEMMA_DOC_PREFIX, t))
                .collect();
            let refs: Vec<&str> = formatted.iter().map(Cow::as_ref).collect();
            return self.embed_batch(&refs);
        }
        self.embed_batch(texts)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        if self.is_ollama_legacy() {
            let mut out = Vec::with_capacity(texts.len());
            for &t in texts {
                let mut req = self.agent.post(&self.url);
                if let Some(ref key) = self.api_key {
                    req = req.header("Authorization", &format!("Bearer {key}"));
                }
                let resp: OllamaSingleResp = req
                    .send_json(OllamaEmbedReq {
                        model: &self.model,
                        prompt: t,
                    })
                    .context("Ollama /api/embeddings request failed")?
                    .body_mut()
                    .read_json()
                    .context("failed to parse Ollama /api/embeddings JSON")?;
                out.push(self.finalize_vec(resp.embedding));
            }
            return Ok(out);
        }

        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(64) {
            let mut req = self.agent.post(&self.url);
            if let Some(ref key) = self.api_key {
                req = req.header("Authorization", &format!("Bearer {key}"));
            }
            let body = req
                .send_json(OpenAIEmbedReq {
                    model: &self.model,
                    input: chunk,
                })
                .context("OpenAI-compatible embedding request failed")?
                .body_mut()
                .read_to_string()
                .context("failed to read embedding response body")?;

            if let Ok(mut parsed) = serde_json::from_str::<OpenAIEmbedResp>(&body) {
                if parsed.data.iter().all(|item| item.index.is_some()) {
                    parsed.data.sort_by_key(|item| item.index.unwrap_or(0));
                }
                for item in parsed.data {
                    out.push(self.finalize_vec(item.embedding));
                }
            } else if let Ok(parsed) = serde_json::from_str::<OllamaBatchResp>(&body) {
                for vec in parsed.embeddings {
                    out.push(self.finalize_vec(vec));
                }
            } else {
                return Err(anyhow!("unrecognized embedding JSON response: {body}"));
            }
        }
        Ok(out)
    }
}

/// Zero-dependency, zero-string-allocation local subword/AST-token TF + signed projector.
pub struct DeterministicFeatureHasherEmbedder {
    dims: usize,
    model_id: String,
}

impl DeterministicFeatureHasherEmbedder {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            model_id: format!("det-fhash-v2-{dims}"),
        }
    }

    #[inline]
    fn project_hash(&self, vec: &mut [f32], feat_hash: u64, weight: f32) {
        let z1 = splitmix64(feat_hash);
        let z2 = splitmix64(z1);
        let h1 = (z1 as usize) % self.dims;
        let h2 = (z2 as usize) % self.dims;
        let s1 = if (z1 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
        let s2 = if (z2 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
        vec[h1] += weight * s1;
        vec[h2] += weight * s2;
    }

    pub fn embed_text_fast(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.dims];
        FEAT_TABLE.with(|cell| {
            let mut counts = cell.borrow_mut();
            counts.clear();
            let mut prev_word_hash: Option<u64> = None;
            let mut sub_buf = [0u8; 256];

            let bytes = text.as_bytes();
            let len = bytes.len();
            let mut i = 0;

            while i < len {
                let b = bytes[i];
                if !b.is_ascii()
                    || b.is_ascii_whitespace()
                    || matches!(
                        b,
                        b'(' | b')' | b'{' | b'}' | b'[' | b']' | b',' | b';' | b':'
                    )
                {
                    if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }

                if i + 1 < len {
                    let two = &bytes[i..i + 2];
                    if matches!(
                        two,
                        b"==" | b"!=" | b"<=" | b">=" | b"&&" | b"||" | b"->" | b"=>"
                    ) {
                        let op_h = hash_tagged(b'O', two);
                        counts.insert(op_h, 1.5);
                        if let Some(prev) = prev_word_hash {
                            counts.insert(hash_pair(prev, op_h), 0.55);
                        }
                        prev_word_hash = Some(op_h);
                        i += 2;
                        continue;
                    }
                }

                if matches!(
                    b,
                    b'<' | b'>' | b'!' | b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'?'
                ) {
                    let op_slice = &bytes[i..i + 1];
                    let op_h = hash_tagged(b'O', op_slice);
                    counts.insert(op_h, 1.5);
                    if let Some(prev) = prev_word_hash {
                        counts.insert(hash_pair(prev, op_h), 0.55);
                    }
                    prev_word_hash = Some(op_h);
                    i += 1;
                    continue;
                }

                if b.is_ascii_alphanumeric() || b == b'_' {
                    let start = i;
                    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let tok = &bytes[start..i];
                    if is_control_word(tok) {
                        let op_h = hash_tagged_lower(b'O', tok);
                        counts.insert(op_h, 1.5);
                        if let Some(prev) = prev_word_hash {
                            counts.insert(hash_pair(prev, op_h), 0.55);
                        }
                        prev_word_hash = Some(op_h);
                        continue;
                    }

                    let id_h = hash_tagged_lower(b'I', tok);
                    counts.insert(id_h, 1.2);

                    // Split snake_case / camelCase / PascalCase into subwords without heap allocation.
                    for seg in tok.split(|&c| c == b'_') {
                        if seg.is_empty() {
                            continue;
                        }
                        let mut seg_start = 0usize;
                        for idx in 1..seg.len() {
                            let ch = seg[idx];
                            let is_boundary = ch.is_ascii_uppercase()
                                && (seg[idx - 1].is_ascii_lowercase()
                                    || (idx + 1 < seg.len() && seg[idx + 1].is_ascii_lowercase()));
                            if is_boundary && idx > seg_start {
                                self.emit_subword(
                                    &seg[seg_start..idx],
                                    &mut sub_buf,
                                    &mut counts,
                                    &mut prev_word_hash,
                                );
                                seg_start = idx;
                            }
                        }
                        if seg_start < seg.len() {
                            self.emit_subword(
                                &seg[seg_start..],
                                &mut sub_buf,
                                &mut counts,
                                &mut prev_word_hash,
                            );
                        }
                    }
                    continue;
                }

                i += 1;
            }

            counts.for_each(|feat_h, base_w, tf| {
                let weight = base_w * (1.0 + (tf as f32).ln());
                self.project_hash(&mut vec, feat_h, weight);
            });
        });

        l2_normalize(&mut vec);
        vec
    }

    #[inline]
    fn emit_subword(
        &self,
        raw_sub: &[u8],
        sub_buf: &mut [u8; 256],
        counts: &mut FastFeatTable,
        prev_word_hash: &mut Option<u64>,
    ) {
        let sub_len = raw_sub.len().min(sub_buf.len());
        for (dst, &src) in sub_buf[..sub_len].iter_mut().zip(raw_sub[..sub_len].iter()) {
            *dst = src.to_ascii_lowercase();
        }
        let sub = &sub_buf[..sub_len];
        let sub_h = hash_tagged(b'S', sub);
        counts.insert(sub_h, 1.0);

        if sub.len() >= 4 {
            for w in sub.windows(3) {
                counts.insert(hash_tagged(b'3', w), 0.28);
            }
            for w in sub.windows(4) {
                counts.insert(hash_tagged(b'4', w), 0.32);
            }
        }
        if let Some(prev) = *prev_word_hash {
            counts.insert(hash_pair(prev, sub_h), 0.55);
        }
        *prev_word_hash = Some(sub_h);
    }
}

#[derive(Clone, Copy, Default)]
struct FeatSlot {
    key: u64,
    weight: f32,
    count: u32,
}

thread_local! {
    static FEAT_TABLE: RefCell<FastFeatTable> = RefCell::new(FastFeatTable::new());
}

/// Fast open-addressed AoS feature frequency table using pre-mixed `u64` keys (no SipHash).
struct FastFeatTable {
    slots: Vec<FeatSlot>,
    len: usize,
    mask: usize,
}

impl FastFeatTable {
    #[inline]
    fn new() -> Self {
        let cap = 256;
        Self {
            slots: vec![FeatSlot::default(); cap],
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.slots.len() > 2048 {
            self.slots.resize(256, FeatSlot::default());
            self.mask = 255;
        }
        self.slots.fill(FeatSlot::default());
        self.len = 0;
    }

    #[inline]
    fn insert(&mut self, raw_key: u64, base_w: f32) {
        let key = if raw_key == 0 { 1 } else { raw_key };
        if (self.len + 1) * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let mut idx = (key as usize) & self.mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.key == 0 {
                *slot = FeatSlot {
                    key,
                    weight: base_w,
                    count: 1,
                };
                self.len += 1;
                return;
            }
            if slot.key == key {
                slot.count += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![FeatSlot::default(); new_cap];
        for slot in &self.slots {
            if slot.key == 0 {
                continue;
            }
            let mut idx = (slot.key as usize) & new_mask;
            while new_slots[idx].key != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = *slot;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn for_each<F: FnMut(u64, f32, u32)>(&self, mut f: F) {
        for slot in &self.slots {
            if slot.key != 0 {
                f(slot.key, slot.weight, slot.count);
            }
        }
    }
}

impl Embedder for DeterministicFeatureHasherEmbedder {
    fn backend_name(&self) -> &'static str {
        "DeterministicFeatureHasherEmbedder"
    }

    fn backend_detail(&self) -> String {
        "in-process (lexical)".to_string()
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn is_local_fast(&self) -> bool {
        true
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_text_fast(text))
    }

    fn embed_text_quantized(&self, text: &str) -> Result<QuantizedVec> {
        Ok(quantize_f32_to_i8(&self.embed_text_fast(text)))
    }
}

#[inline]
fn hash_tagged(tag: u8, bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (tag as u64);
    h = h.wrapping_mul(0x1000_0000_01b3);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    splitmix64(h)
}

#[inline]
fn hash_tagged_lower(tag: u8, bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (tag as u64);
    h = h.wrapping_mul(0x1000_0000_01b3);
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    splitmix64(h)
}

#[inline]
fn hash_pair(a: u64, b: u64) -> u64 {
    splitmix64(a ^ b.rotate_left(27) ^ 0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn is_control_word(tok: &[u8]) -> bool {
    matches!(
        tok,
        b"not"
            | b"and"
            | b"or"
            | b"return"
            | b"if"
            | b"else"
            | b"match"
            | b"while"
            | b"for"
            | b"async"
            | b"await"
            | b"raise"
            | b"try"
            | b"except"
            | b"unwrap"
            | b"panic"
            | b"unsafe"
    )
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm_sq = dot_product_unrolled(vec, vec);
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

/// 8-way unrolled dot product enabling LLVM auto-vectorization (NEON/AVX).
#[inline]
pub fn dot_product_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let chunks = len / 8;
    for i in 0..chunks {
        let base = i * 8;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
        s4 += a[base + 4] * b[base + 4];
        s5 += a[base + 5] * b[base + 5];
        s6 += a[base + 6] * b[base + 6];
        s7 += a[base + 7] * b[base + 7];
    }

    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..len {
        sum += a[i] * b[i];
    }
    sum
}

/// Cosine similarity between two L2-normalized vectors.
#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    dot_product_unrolled(a, b).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_embedder_ranks_logic_inversion_higher_drift_and_matches_concepts() {
        let embedder = DeterministicFeatureHasherEmbedder::new(256);
        let v1 = embedder
            .embed_text("function validate_token validate_token fn validate_token ( token ) { if token == expected { return true } return false }")
            .unwrap();
        let v2 = embedder
            .embed_text("function validate_token validate_token fn validate_token ( token ) { if token != expected { return false } return true }")
            .unwrap();
        let sim_inv = cosine_similarity(&v1, &v2);
        assert!(
            sim_inv < 0.999,
            "logic inversion must produce nonzero drift, got sim={sim_inv}"
        );

        let q = embedder
            .embed_text("validate authentication token")
            .unwrap();
        let unrelated = embedder
            .embed_text("function render_svg_matrix render_svg_matrix fn render_svg_matrix ( canvas ) { draw_polygon ( canvas ) }")
            .unwrap();
        assert!(cosine_similarity(&q, &v1) > cosine_similarity(&q, &unrelated));

        // Ensure multi-byte UTF-8 adjacent to ASCII never panics
        let utf8_vec = embedder
            .embed_text("fn test_utf8() { let s = \"☃éδ•\"; if x==\"é\" {} }")
            .unwrap();
        assert_eq!(utf8_vec.len(), 256);
    }

    #[test]
    fn i8_quantization_preserves_cosine_similarity_within_0_01() {
        let embedder = DeterministicFeatureHasherEmbedder::new(256);
        let samples = [
            "fn parse_ast_tokens(input: &str) -> Vec<Token> { tokenize(input) }",
            "parse ast syntax tokens",
            "async fn handle_http_request(req: Request) -> Response { req.send().await }",
            "def validate_user_credentials(username, password): return check_hash(password)",
        ];
        let f32_vecs: Vec<Vec<f32>> = samples
            .iter()
            .map(|s| embedder.embed_text(s).unwrap())
            .collect();
        let i8_vecs: Vec<QuantizedVec> = f32_vecs.iter().map(|v| quantize_f32_to_i8(v)).collect();

        for i in 0..samples.len() {
            for j in 0..samples.len() {
                let sim_f32 = cosine_similarity(&f32_vecs[i], &f32_vecs[j]);
                let sim_i8 = cosine_similarity_i8(
                    &i8_vecs[i].data,
                    i8_vecs[i].scale,
                    &i8_vecs[j].data,
                    i8_vecs[j].scale,
                );
                let err = (sim_f32 - sim_i8).abs();
                assert!(
                    err < 0.01,
                    "quantization error too large ({err}) for ({i}, {j}): f32={sim_f32}, i8={sim_i8}"
                );
            }
        }
    }

    #[test]
    fn format_document_with_prefix_handles_title_template_and_fallbacks() {
        assert_eq!(
            format_document_with_prefix("", "// src/a.rs :: foo\nfn foo() {}").as_ref(),
            "// src/a.rs :: foo\nfn foo() {}"
        );
        assert_eq!(
            format_document_with_prefix(
                EMBEDDINGGEMMA_DOC_PREFIX,
                "// src/a.rs :: foo\nfn foo() {}"
            )
            .as_ref(),
            "title: src/a.rs :: foo | text: fn foo() {}"
        );
        assert_eq!(
            format_document_with_prefix(EMBEDDINGGEMMA_DOC_PREFIX, "fn probe() {}").as_ref(),
            "title: none | text: fn probe() {}"
        );
        assert_eq!(
            format_document_with_prefix(EMBEDDINGGEMMA_DOC_PREFIX, "//   \nfn probe() {}")
                .as_ref(),
            "title: none | text: //   \nfn probe() {}"
        );
        assert_eq!(
            format_document_with_prefix("search_document: ", "// src/a.rs :: foo\nfn foo() {}")
                .as_ref(),
            "search_document: // src/a.rs :: foo\nfn foo() {}"
        );
    }

    #[test]
    fn prefix_cache_key_isolates_prefixed_models_and_preserves_unprefixed() {
        assert_eq!(prefix_cache_fingerprint("", ""), None);
        assert_eq!(
            format_vector_cache_key("embeddinggemma-2", "", "").as_ref(),
            "embeddinggemma-2"
        );
        let k1 = format_vector_cache_key(
            "embeddinggemma-2",
            EMBEDDINGGEMMA_QUERY_PREFIX,
            EMBEDDINGGEMMA_DOC_PREFIX,
        );
        let k2 = format_vector_cache_key("embeddinggemma-2", "task: search result | query: ", "");
        assert!(k1.starts_with("embeddinggemma-2@p:"));
        assert_eq!(k1.len(), "embeddinggemma-2@p:".len() + 8);
        assert_ne!(k1, k2);
    }

    #[test]
    fn openai_embedder_detects_embeddinggemma_and_isolates_cache_key() {
        let gemma = OpenAICompatibleEmbedder::new(
            "http://127.0.0.1:11434/v1/embeddings".to_string(),
            "embeddinggemma-2:270m".to_string(),
            None,
            Some(768),
        );
        assert!(gemma.is_embeddinggemma());
        assert!(gemma.vector_cache_key().starts_with("embeddinggemma-2:270m@p:"));

        let gemma_hf = OpenAICompatibleEmbedder::new(
            "http://127.0.0.1:8080/v1/embeddings".to_string(),
            "google/embeddinggemma-2".to_string(),
            None,
            None,
        );
        assert!(gemma_hf.is_embeddinggemma());

        let nomic = OpenAICompatibleEmbedder::new(
            "http://127.0.0.1:11434/v1/embeddings".to_string(),
            "nomic-embed-text".to_string(),
            None,
            Some(768),
        );
        assert!(!nomic.is_embeddinggemma());
        assert_eq!(nomic.vector_cache_key().as_ref(), "nomic-embed-text");
    }
}
