use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::CStr;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, Context, Result};
use llama_cpp_4::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{AddBos, LlamaModel, Special};
use llama_cpp_4::token::LlamaToken;
use serde::{Deserialize, Serialize};

use crate::embed::{format_document_with_prefix, format_vector_cache_key, l2_normalize, Embedder};

pub const DEFAULT_MAX_TOKENS: usize = 512;
pub const MICRO_BATCH_SEQS: u32 = 16;
pub const MICRO_BATCH_TOKEN_CAP: u32 = 4096;
pub const MAX_SUPPORTED_CONTEXT_TOKENS: usize = 8192;
const LLAMA_LOG_RING_CAP: usize = 64;
const LLAMA_LOG_TAIL_LINES: usize = 12;

fn resolve_max_tokens(raw: usize) -> usize {
    raw.clamp(16, MAX_SUPPORTED_CONTEXT_TOKENS)
}

fn batch_token_cap_for_max_tokens(max_tokens: usize) -> u32 {
    MICRO_BATCH_TOKEN_CAP.max(max_tokens.min(MAX_SUPPORTED_CONTEXT_TOKENS) as u32)
}

static LLAMA_BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();
static LLAMA_LOG_RING: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
static LLAMA_LOG_VERBOSE: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn capture_llama_log(
    level: llama_cpp_sys_4::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::os::raw::c_void,
) {
    if text.is_null() {
        return;
    }
    let msg = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    if LLAMA_LOG_VERBOSE.load(Ordering::Relaxed) {
        eprint!("{msg}");
    }
    let mut ring = LLAMA_LOG_RING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if level == llama_cpp_sys_4::GGML_LOG_LEVEL_CONT {
        if let Some(last) = ring.back_mut() {
            last.push_str(msg.trim_end_matches(['\r', '\n']));
            return;
        }
    }
    for line in msg.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if ring.len() >= LLAMA_LOG_RING_CAP {
            ring.pop_front();
        }
        ring.push_back(trimmed.to_string());
    }
}

fn clear_recent_llama_logs() {
    let mut ring = LLAMA_LOG_RING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    ring.clear();
}

fn recent_llama_logs_suffix() -> String {
    let ring = LLAMA_LOG_RING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if ring.is_empty() {
        return String::new();
    }
    let start = ring.len().saturating_sub(LLAMA_LOG_TAIL_LINES);
    let mut out = String::from("\nllama.cpp logs:");
    for line in ring.iter().skip(start) {
        out.push_str("\n  ");
        out.push_str(line);
    }
    out
}

fn get_llama_backend(verbose_override: bool) -> Result<&'static LlamaBackend> {
    let verbose = verbose_override
        || std::env::var("LATTICE_VERBOSE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
    if verbose {
        LLAMA_LOG_VERBOSE.store(true, Ordering::Relaxed);
    }
    let res = LLAMA_BACKEND.get_or_init(|| {
        unsafe {
            llama_cpp_sys_4::llama_log_set(Some(capture_llama_log), std::ptr::null_mut());
            llama_cpp_sys_4::ggml_log_set(Some(capture_llama_log), std::ptr::null_mut());
        }
        let backend = LlamaBackend::init().map_err(|e| format!("{e}"))?;
        unsafe {
            llama_cpp_sys_4::llama_log_set(Some(capture_llama_log), std::ptr::null_mut());
            llama_cpp_sys_4::ggml_log_set(Some(capture_llama_log), std::ptr::null_mut());
        }
        Ok(backend)
    });
    match res {
        Ok(b) => Ok(b),
        Err(e) => Err(anyhow!(
            "failed to initialize llama.cpp backend: {e}{}",
            recent_llama_logs_suffix()
        )),
    }
}

/// Pooling strategy applied to final hidden states inside `llama.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingStrategy {
    Mean,
    Cls,
    #[serde(rename = "last", alias = "last_token", alias = "last-token")]
    Last,
}

impl std::fmt::Display for PoolingStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PoolingStrategy::Mean => write!(f, "mean"),
            PoolingStrategy::Cls => write!(f, "cls"),
            PoolingStrategy::Last => write!(f, "last"),
        }
    }
}

impl std::str::FromStr for PoolingStrategy {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(PoolingStrategy::Mean),
            "cls" => Ok(PoolingStrategy::Cls),
            "last" | "last_token" | "last-token" => Ok(PoolingStrategy::Last),
            _ => Err(anyhow!(
                "unsupported --pooling '{s}'; expected 'mean', 'cls', or 'last'"
            )),
        }
    }
}

/// Header metadata inspected from a GGUF file without allocating GPU/CPU weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufMetadata {
    pub dims: usize,
    pub architecture: Option<String>,
    pub pooling_type: Option<PoolingStrategy>,
}

/// Persisted metadata manifest stored as `lattice_model.json` inside each model directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    pub source: String,
    #[serde(default = "default_gguf_file")]
    pub gguf_file: String,
    pub pooling: PoolingStrategy,
    pub dims: usize,
    #[serde(default)]
    pub matryoshka_dims: Option<usize>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub query_prefix: String,
    #[serde(default)]
    pub doc_prefix: String,
}

fn default_gguf_file() -> String {
    "model.gguf".to_string()
}

fn default_max_tokens() -> usize {
    DEFAULT_MAX_TOKENS
}

fn resolve_device_override(device_override: Option<&str>) -> Option<String> {
    device_override
        .map(str::to_string)
        .or_else(|| std::env::var("LATTICE_DEVICE").ok())
}

fn select_n_gpu_layers(device_override: Option<&str>) -> Result<u32> {
    if let Some(raw) = resolve_device_override(device_override) {
        let norm = raw.trim().to_ascii_lowercase();
        if norm == "cpu" {
            return Ok(0);
        }
        if norm == "metal" {
            #[cfg(target_os = "macos")]
            {
                return Ok(99);
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err(anyhow!("LATTICE_DEVICE=metal is only supported on macOS"));
            }
        }
        if !norm.is_empty() && norm != "auto" {
            return Err(anyhow!(
                "unsupported LATTICE_DEVICE '{raw}'; expected cpu, metal, or auto"
            ));
        }
    }
    #[cfg(target_os = "macos")]
    {
        Ok(99)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(0)
    }
}

fn active_device_label(device_override: Option<&str>) -> &'static str {
    if let Some(raw) = resolve_device_override(device_override) {
        let norm = raw.trim().to_ascii_lowercase();
        if norm == "cpu" {
            return "cpu";
        }
        if norm == "metal" {
            return "metal";
        }
    }
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "cpu"
    }
}

/// Partition `(orig_idx, tokens)` items greedily into micro-batches bounded by both
/// `max_seqs` and `max_tokens`. A single sequence near or at `max_tokens` runs alone.
pub fn partition_micro_batches<T>(
    items: Vec<(usize, Vec<T>)>,
    max_seqs: usize,
    max_tokens: usize,
) -> Vec<Vec<(usize, Vec<T>)>> {
    let max_seqs = max_seqs.max(1);
    let max_tokens = max_tokens.max(1);
    let mut batches: Vec<Vec<(usize, Vec<T>)>> = Vec::new();
    let mut current: Vec<(usize, Vec<T>)> = Vec::new();
    let mut current_tokens = 0usize;

    for item in items {
        let item_len = item.1.len();
        if !current.is_empty()
            && (current.len() >= max_seqs || current_tokens + item_len > max_tokens)
        {
            batches.push(std::mem::take(&mut current));
            current_tokens = 0;
        }
        current_tokens += item_len;
        current.push(item);
        if current.len() >= max_seqs || current_tokens >= max_tokens {
            batches.push(std::mem::take(&mut current));
            current_tokens = 0;
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Select the token-level embedding index within a batch when `embeddings_ith` fallback is used.
pub fn select_token_embedding_index(
    pooling: PoolingStrategy,
    seq_start_tok: usize,
    seq_len: usize,
) -> usize {
    match pooling {
        PoolingStrategy::Cls => seq_start_tok,
        PoolingStrategy::Last | PoolingStrategy::Mean => seq_start_tok + seq_len.saturating_sub(1),
    }
}

/// Truncate an embedding vector to Matryoshka `target_dims`, L2-normalize, and verify finiteness.
pub fn finalize_embedding(raw: &[f32], target_dims: usize) -> Result<Vec<f32>> {
    let mut vec = raw[..raw.len().min(target_dims)].to_vec();
    l2_normalize(&mut vec);
    if vec.iter().any(|x| !x.is_finite()) {
        return Err(anyhow!("llama.cpp produced non-finite embedding value"));
    }
    Ok(vec)
}

fn pooling_from_gguf_id(id: u32) -> Option<PoolingStrategy> {
    match id {
        1 => Some(PoolingStrategy::Mean),
        2 => Some(PoolingStrategy::Cls),
        3 => Some(PoolingStrategy::Last),
        _ => None,
    }
}

fn find_meta_value(model: &LlamaModel, arch: Option<&str>, suffix: &str) -> Option<String> {
    if let Some(a) = arch {
        if let Ok(val) = model.meta_val_str(&format!("{a}.{suffix}"), 256) {
            return Some(val);
        }
    }
    let needle = format!(".{suffix}");
    let count = model.meta_count();
    for i in 0..count {
        if let Ok(key) = model.meta_key_by_index(i, 512) {
            if key.ends_with(&needle) {
                if let Ok(val) = model.meta_val_str_by_index(i, 256) {
                    return Some(val);
                }
            }
        }
    }
    None
}

/// Eager in-process GGUF embedding model powered by `llama-cpp-4`.
pub struct LlamaCppEmbedder {
    manifest: ModelManifest,
    backend: &'static LlamaBackend,
    model: LlamaModel,
    max_tokens: usize,
    device: Option<String>,
}

impl LlamaCppEmbedder {
    /// Inspect GGUF header metadata (`embedding_length_out`, `embedding_length`,
    /// `general.architecture`, `{arch}.pooling_type`) without loading tensor weights
    /// or initializing GPU shaders.
    pub fn inspect_gguf_metadata(gguf_path: &Path) -> Result<GgufMetadata> {
        if !gguf_path.exists() {
            return Err(anyhow!(
                "missing GGUF model file at {}",
                gguf_path.display()
            ));
        }

        let backend = get_llama_backend(false)?;
        clear_recent_llama_logs();
        let vocab_params = LlamaModelParams::default()
            .with_vocab_only(true)
            .with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, gguf_path, &vocab_params).map_err(|e| {
            anyhow!(
                "failed to parse GGUF header at {}: {e}{}",
                gguf_path.display(),
                recent_llama_logs_suffix()
            )
        })?;

        let architecture = model
            .meta_val_str("general.architecture", 256)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let pooling_type = find_meta_value(&model, architecture.as_deref(), "pooling_type")
            .and_then(|raw| {
                let trimmed = raw.trim();
                trimmed
                    .parse::<u32>()
                    .ok()
                    .and_then(pooling_from_gguf_id)
                    .or_else(|| trimmed.parse::<PoolingStrategy>().ok())
            });

        let meta_dims = find_meta_value(&model, architecture.as_deref(), "embedding_length_out")
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&d| d > 0)
            .or_else(|| {
                find_meta_value(&model, architecture.as_deref(), "embedding_length")
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&d| d > 0)
            });

        if let Some(dims) = meta_dims {
            return Ok(GgufMetadata {
                dims,
                architecture,
                pooling_type,
            });
        }

        // Fallback: load CPU model without vocab_only if header keys were omitted.
        clear_recent_llama_logs();
        let params = LlamaModelParams::default().with_n_gpu_layers(0);
        let full_model = LlamaModel::load_from_file(backend, gguf_path, &params).map_err(|e| {
            anyhow!(
                "failed to inspect GGUF metadata at {}: {e}{}",
                gguf_path.display(),
                recent_llama_logs_suffix()
            )
        })?;
        let out_dims = full_model.n_embd_out();
        let dims = if out_dims > 0 {
            out_dims
        } else {
            full_model.n_embd()
        };
        if dims <= 0 {
            return Err(anyhow!(
                "GGUF reported invalid n_embd={dims} at {}",
                gguf_path.display()
            ));
        }
        Ok(GgufMetadata {
            dims: dims as usize,
            architecture,
            pooling_type,
        })
    }

    /// Inspect native embedding dimensionality (`embedding_length`) from GGUF header metadata
    /// without loading weights or initializing GPU shaders.
    pub fn inspect_gguf_dims(gguf_path: &Path) -> Result<usize> {
        Ok(Self::inspect_gguf_metadata(gguf_path)?.dims)
    }

    /// Load a GGUF model directory containing `lattice_model.json` and `manifest.gguf_file`.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        Self::from_dir_with_config(model_dir, None, false)
    }

    /// Load a GGUF model directory with explicit device/verbose configuration.
    pub fn from_dir_with_config(
        model_dir: &Path,
        device: Option<&str>,
        verbose: bool,
    ) -> Result<Self> {
        let manifest_path = model_dir.join("lattice_model.json");
        let manifest_str = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: ModelManifest = serde_json::from_str(&manifest_str)
            .with_context(|| format!("failed to parse {}", manifest_path.display()))?;

        let gguf_path = model_dir.join(&manifest.gguf_file);
        if !gguf_path.exists() {
            return Err(anyhow!(
                "missing GGUF model file at {}",
                gguf_path.display()
            ));
        }

        let backend = get_llama_backend(verbose)?;
        let n_gpu_layers = select_n_gpu_layers(device)?;
        clear_recent_llama_logs();
        let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(backend, &gguf_path, &params).map_err(|e| {
            anyhow!(
                "failed to load GGUF model {}: {e}{}",
                gguf_path.display(),
                recent_llama_logs_suffix()
            )
        })?;

        let max_tokens = resolve_max_tokens(manifest.max_tokens);

        Ok(Self {
            manifest,
            backend,
            model,
            max_tokens,
            device: device.map(str::to_string),
        })
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    fn tokenize_raw(&self, text: &str) -> Result<Vec<LlamaToken>> {
        match self
            .model
            .str_to_token_with_special(text, AddBos::Always, Special::Plaintext)
        {
            Ok(toks) => Ok(toks),
            Err(_) if text.as_bytes().contains(&0) => {
                let sanitized = text.replace('\0', " ");
                self.model
                    .str_to_token_with_special(&sanitized, AddBos::Always, Special::Plaintext)
                    .map_err(|e| anyhow!("failed to tokenize input text: {e}"))
            }
            Err(e) => Err(anyhow!("failed to tokenize input text: {e}")),
        }
    }

    /// Count exact `llama.cpp` tokens for a single `embed_text` payload (untruncated, with special tokens).
    #[cfg(feature = "bench-tools")]
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.tokenize_raw(text)?.len())
    }

    fn tokenize_truncated(&self, text: &str) -> Result<Vec<LlamaToken>> {
        let max_len = self.max_tokens.min(MAX_SUPPORTED_CONTEXT_TOKENS);
        let mut toks = self.tokenize_raw(text)?;
        if self.manifest.pooling == PoolingStrategy::Last && self.model.add_eos_token() {
            let eos = self.model.token_eos();
            if eos.0 >= 0 && toks.last() != Some(&eos) {
                toks.push(eos);
            }
        }
        if toks.len() > max_len {
            let tail = *toks.last().unwrap();
            let preserve_tail = self.model.is_eog_token(tail)
                || tail == self.model.token_sep()
                || tail == self.model.token_eos();
            toks.truncate(max_len);
            if preserve_tail && max_len >= 2 {
                *toks.last_mut().unwrap() = tail;
            }
        }
        if toks.is_empty() {
            let bos = self.model.token_bos();
            if bos.0 >= 0 {
                toks.push(bos);
            } else {
                let eos = self.model.token_eos();
                if eos.0 >= 0 {
                    toks.push(eos);
                } else {
                    toks.push(LlamaToken::new(0));
                }
            }
        }
        Ok(toks)
    }

    fn embed_batch_inner(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut tokenized: Vec<(usize, Vec<LlamaToken>)> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Ok((i, self.tokenize_truncated(t)?)))
            .collect::<Result<Vec<_>>>()?;
        let batch_token_cap = batch_token_cap_for_max_tokens(self.max_tokens);
        // Group similar lengths together so packed micro-batches stay well within `batch_token_cap`.
        tokenized.sort_by_key(|(_, toks)| toks.len());
        let micro_batches = partition_micro_batches(
            tokenized,
            MICRO_BATCH_SEQS as usize,
            batch_token_cap as usize,
        );

        let pooling_type = match self.manifest.pooling {
            PoolingStrategy::Cls => LlamaPoolingType::Cls,
            PoolingStrategy::Mean => LlamaPoolingType::Mean,
            PoolingStrategy::Last => LlamaPoolingType::Last,
        };
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8) as i32;

        let ctx_params = LlamaContextParams::default()
            .with_embeddings(true)
            .with_kv_unified(true)
            .with_n_seq_max(MICRO_BATCH_SEQS)
            .with_n_ctx(NonZeroU32::new(batch_token_cap))
            .with_n_batch(batch_token_cap)
            .with_n_ubatch(batch_token_cap)
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads)
            .with_pooling_type(pooling_type);

        clear_recent_llama_logs();
        let mut ctx = self
            .model
            .new_context(self.backend, ctx_params)
            .map_err(|e| {
                anyhow!(
                    "failed to create llama embedding context: {e}{}",
                    recent_llama_logs_suffix()
                )
            })?;

        let target_dims = self.manifest.matryoshka_dims.unwrap_or(self.manifest.dims);
        let mut batch = LlamaBatch::new(batch_token_cap as usize, 1);
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];

        for sub_batch in micro_batches {
            batch.clear();
            let mut seq_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(sub_batch.len());
            let mut tok_cursor = 0usize;
            for (seq_id, (orig_idx, toks)) in sub_batch.iter().enumerate() {
                batch
                    .add_sequence(toks, seq_id as i32, true)
                    .map_err(|e| anyhow!("failed to pack token sequence into LlamaBatch: {e}"))?;
                seq_spans.push((*orig_idx, tok_cursor, toks.len()));
                tok_cursor += toks.len();
            }

            ctx.clear_kv_cache();
            clear_recent_llama_logs();
            ctx.decode(&mut batch).map_err(|e| {
                anyhow!(
                    "llama.cpp embedding decode failed: {e}{}",
                    recent_llama_logs_suffix()
                )
            })?;

            for (seq_id, &(orig_idx, tok_start, tok_len)) in seq_spans.iter().enumerate() {
                let emb = match ctx.embeddings_seq_ith(seq_id as i32) {
                    Ok(seq_emb) => seq_emb,
                    Err(_) => {
                        let tok_idx =
                            select_token_embedding_index(self.manifest.pooling, tok_start, tok_len);
                        ctx.embeddings_ith(tok_idx as i32).map_err(|e| {
                            anyhow!("failed to read seq {seq_id} (tok {tok_idx}) embeddings: {e}")
                        })?
                    }
                };
                results[orig_idx] = finalize_embedding(emb, target_dims)?;
            }
        }

        Ok(results)
    }
}

impl Embedder for LlamaCppEmbedder {
    fn backend_name(&self) -> &'static str {
        "LocalLlamaEmbedder"
    }

    fn backend_detail(&self) -> String {
        format!(
            "{} ({})",
            active_device_label(self.device.as_deref()),
            self.manifest.gguf_file
        )
    }

    fn model_id(&self) -> &str {
        &self.manifest.name
    }

    fn vector_cache_key(&self) -> Cow<'_, str> {
        format_vector_cache_key(
            &self.manifest.name,
            &self.manifest.query_prefix,
            &self.manifest.doc_prefix,
        )
    }

    fn dims(&self) -> usize {
        self.manifest.matryoshka_dims.unwrap_or(self.manifest.dims)
    }

    fn configured_dims(&self) -> Option<usize> {
        Some(self.dims())
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch_inner(&[text])?;
        batch
            .pop()
            .ok_or_else(|| anyhow!("llama.cpp embedder returned empty batch"))
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        if self.manifest.query_prefix.is_empty() {
            self.embed_text(query)
        } else {
            let prefixed = format!("{}{}", self.manifest.query_prefix, query);
            self.embed_text(&prefixed)
        }
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_inner(texts)
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if self.manifest.doc_prefix.is_empty() {
            self.embed_batch_inner(texts)
        } else {
            let formatted: Vec<Cow<'_, str>> = texts
                .iter()
                .map(|t| format_document_with_prefix(&self.manifest.doc_prefix, t))
                .collect();
            let refs: Vec<&str> = formatted.iter().map(Cow::as_ref).collect();
            self.embed_batch_inner(&refs)
        }
    }
}

/// Zero-overhead lazy wrapper reading only `lattice_model.json` at startup and
/// deferring GGUF mmap + Metal initialization until first actual inference call.
pub struct LazyLlamaEmbedder {
    model_dir: PathBuf,
    manifest: ModelManifest,
    device: Option<String>,
    verbose: bool,
    inner: OnceLock<std::result::Result<LlamaCppEmbedder, String>>,
}

impl LazyLlamaEmbedder {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        Self::from_dir_with_config(model_dir, None, false)
    }

    pub fn from_dir_with_config(
        model_dir: &Path,
        device: Option<String>,
        verbose: bool,
    ) -> Result<Self> {
        let manifest_path = model_dir.join("lattice_model.json");
        let manifest_str = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: ModelManifest = serde_json::from_str(&manifest_str)
            .with_context(|| format!("failed to parse {}", manifest_path.display()))?;
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            manifest,
            device,
            verbose,
            inner: OnceLock::new(),
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.inner.get().is_some()
    }

    pub fn get_or_load(&self) -> Result<&LlamaCppEmbedder> {
        let res = self.inner.get_or_init(|| {
            LlamaCppEmbedder::from_dir_with_config(
                &self.model_dir,
                self.device.as_deref(),
                self.verbose,
            )
            .map_err(|e| format!("{e:#}"))
        });
        match res {
            Ok(emb) => Ok(emb),
            Err(e) => Err(anyhow!("{e}")),
        }
    }

    #[cfg(feature = "bench-tools")]
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        self.get_or_load()?.count_tokens(text)
    }
}

impl Embedder for LazyLlamaEmbedder {
    fn backend_name(&self) -> &'static str {
        "LocalLlamaEmbedder"
    }

    fn backend_detail(&self) -> String {
        format!(
            "{} ({})",
            active_device_label(self.device.as_deref()),
            self.manifest.gguf_file
        )
    }

    fn model_id(&self) -> &str {
        &self.manifest.name
    }

    fn vector_cache_key(&self) -> Cow<'_, str> {
        format_vector_cache_key(
            &self.manifest.name,
            &self.manifest.query_prefix,
            &self.manifest.doc_prefix,
        )
    }

    fn dims(&self) -> usize {
        self.manifest.matryoshka_dims.unwrap_or(self.manifest.dims)
    }

    fn configured_dims(&self) -> Option<usize> {
        Some(self.dims())
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        self.get_or_load()?.embed_text(text)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.get_or_load()?.embed_query(query)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.get_or_load()?.embed_batch(texts)
    }

    fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.get_or_load()?.embed_documents(texts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_micro_batches_respects_seq_and_token_caps() {
        let mut items: Vec<(usize, Vec<u32>)> = Vec::new();
        for i in 0..40 {
            items.push((i, vec![1; 128]));
        }
        items.push((40, vec![1; 4000]));
        items.push((41, vec![1; 512]));
        items.push((42, vec![1; 4096]));

        let batches = partition_micro_batches(
            items,
            MICRO_BATCH_SEQS as usize,
            MICRO_BATCH_TOKEN_CAP as usize,
        );

        let mut seen = Vec::new();
        for b in &batches {
            assert!(!b.is_empty());
            assert!(b.len() <= MICRO_BATCH_SEQS as usize);
            let total_toks: usize = b.iter().map(|(_, toks)| toks.len()).sum();
            assert!(total_toks <= MICRO_BATCH_TOKEN_CAP as usize);
            for (idx, toks) in b {
                if toks.len() >= 4000 {
                    assert_eq!(b.len(), 1, "near-cap sequence must run alone");
                }
                seen.push(*idx);
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..=42).collect::<Vec<_>>());
    }

    #[test]
    fn pooling_strategy_last_serde_and_parse() {
        assert_eq!(
            serde_json::from_str::<PoolingStrategy>("\"last\"").unwrap(),
            PoolingStrategy::Last
        );
        assert_eq!(
            serde_json::from_str::<PoolingStrategy>("\"last_token\"").unwrap(),
            PoolingStrategy::Last
        );
        assert_eq!(
            serde_json::from_str::<PoolingStrategy>("\"last-token\"").unwrap(),
            PoolingStrategy::Last
        );
        assert_eq!(
            serde_json::to_string(&PoolingStrategy::Last).unwrap(),
            "\"last\""
        );
        assert_eq!(PoolingStrategy::Last.to_string(), "last");
        assert_eq!("last".parse::<PoolingStrategy>().unwrap(), PoolingStrategy::Last);
        assert_eq!(
            "LAST_TOKEN".parse::<PoolingStrategy>().unwrap(),
            PoolingStrategy::Last
        );
        assert_eq!(
            "last-token".parse::<PoolingStrategy>().unwrap(),
            PoolingStrategy::Last
        );
        assert!("bogus".parse::<PoolingStrategy>().is_err());
    }

    #[test]
    fn last_token_index_and_finalize_embedding_matryoshka_l2() {
        assert_eq!(select_token_embedding_index(PoolingStrategy::Cls, 10, 5), 10);
        assert_eq!(select_token_embedding_index(PoolingStrategy::Last, 10, 5), 14);
        assert_eq!(select_token_embedding_index(PoolingStrategy::Last, 0, 1), 0);

        let out = finalize_embedding(&[3.0, 4.0, 100.0, 200.0], 2).unwrap();
        assert_eq!(out.len(), 2);
        let norm_sq: f32 = out.iter().map(|x| x * x).sum();
        assert!((norm_sq - 1.0).abs() < 1e-5);
        assert!((out[0] - 0.6).abs() < 1e-5);
        assert!((out[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn context_window_allows_up_to_8k_and_keeps_4k_batch_cap_for_smaller_budgets() {
        assert_eq!(resolve_max_tokens(4), 16);
        assert_eq!(resolve_max_tokens(1024), 1024);
        assert_eq!(resolve_max_tokens(8192), 8192);
        assert_eq!(resolve_max_tokens(16384), 8192);

        assert_eq!(batch_token_cap_for_max_tokens(512), 4096);
        assert_eq!(batch_token_cap_for_max_tokens(1024), 4096);
        assert_eq!(batch_token_cap_for_max_tokens(4096), 4096);
        assert_eq!(batch_token_cap_for_max_tokens(8192), 8192);

        assert_eq!(
            format_vector_cache_key("embeddinggemma-2", "", "").as_ref(),
            "embeddinggemma-2"
        );
        let prefixed = format_vector_cache_key(
            "embeddinggemma-2",
            crate::embed::EMBEDDINGGEMMA_QUERY_PREFIX,
            crate::embed::EMBEDDINGGEMMA_DOC_PREFIX,
        );
        assert!(prefixed.starts_with("embeddinggemma-2@p:"));
    }
}
