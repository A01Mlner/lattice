use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::gguf::GgufContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::vocab::LlamaVocab;
use serde::{Deserialize, Serialize};

use crate::embed::{Embedder, l2_normalize};

const DEFAULT_MAX_TOKENS: usize = 512;
const DEFAULT_UBATCH_TOKENS: u32 = 512;
const MAX_SEQS_PER_BATCH: u32 = 128;

static LLAMA_BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();

fn get_llama_backend(verbose_override: bool) -> Result<&'static LlamaBackend> {
    let res = LLAMA_BACKEND.get_or_init(|| {
        let verbose = verbose_override
            || std::env::var("LATTICE_VERBOSE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        if !verbose {
            llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
        }
        let mut backend = LlamaBackend::init().map_err(|e| format!("{e}"))?;
        if !verbose {
            backend.void_logs();
        }
        Ok(backend)
    });
    match res {
        Ok(b) => Ok(b),
        Err(e) => Err(anyhow!("failed to initialize llama.cpp backend: {e}")),
    }
}

/// Pooling strategy applied to final hidden states inside `llama.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingStrategy {
    Mean,
    Cls,
}

impl std::fmt::Display for PoolingStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PoolingStrategy::Mean => write!(f, "mean"),
            PoolingStrategy::Cls => write!(f, "cls"),
        }
    }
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

/// Eager in-process GGUF embedding model powered by `llama-cpp-2`.
pub struct LlamaCppEmbedder {
    manifest: ModelManifest,
    backend: &'static LlamaBackend,
    model: LlamaModel,
    max_tokens: usize,
    n_ubatch: u32,
    device: Option<String>,
}

impl LlamaCppEmbedder {
    /// Inspect native embedding dimensionality (`embedding_length`) from GGUF header metadata
    /// without loading weights or initializing GPU shaders.
    pub fn inspect_gguf_dims(gguf_path: &Path) -> Result<usize> {
        let ctx = GgufContext::from_file(gguf_path)
            .ok_or_else(|| anyhow!("failed to parse GGUF header at {}", gguf_path.display()))?;

        let arch = {
            let idx = ctx.find_key("general.architecture");
            if idx >= 0 {
                ctx.val_str(idx).map(str::to_string)
            } else {
                None
            }
        };

        let emb_idx = arch
            .as_deref()
            .map(|a| ctx.find_key(&format!("{a}.embedding_length")))
            .filter(|&i| i >= 0)
            .or_else(|| {
                (0..ctx.n_kv()).find(|&i| {
                    ctx.key_at(i)
                        .is_some_and(|k| k.ends_with(".embedding_length"))
                })
            });

        if let Some(idx) = emb_idx {
            let dims = ctx.val_u32(idx) as usize;
            if dims > 0 {
                return Ok(dims);
            }
        }

        // Fallback: load CPU model header without vocab_only
        let backend = get_llama_backend(false)?;
        let params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, gguf_path, &params)
            .with_context(|| format!("failed to inspect GGUF metadata at {}", gguf_path.display()))?;
        let dims = model.n_embd();
        if dims <= 0 {
            return Err(anyhow!(
                "GGUF reported invalid n_embd={dims} at {}",
                gguf_path.display()
            ));
        }
        Ok(dims as usize)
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
        let params = LlamaModelParams::default()
            .with_n_gpu_layers(n_gpu_layers)
            .with_use_mmap(true);
        let model = LlamaModel::load_from_file(backend, &gguf_path, &params)
            .with_context(|| format!("failed to load GGUF model {}", gguf_path.display()))?;

        let max_tokens = manifest.max_tokens.max(16);
        let n_ubatch = DEFAULT_UBATCH_TOKENS.max(max_tokens as u32);

        Ok(Self {
            manifest,
            backend,
            model,
            max_tokens,
            n_ubatch,
            device: device.map(str::to_string),
        })
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    /// Count exact `llama.cpp` tokens for a single `embed_text` payload (untruncated, with special tokens).
    #[cfg(feature = "bench-tools")]
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        let vocab = self.model.vocab();
        Ok(vocab.tokenize(text.as_bytes(), true, false).len())
    }

    fn tokenize_truncated(&self, vocab: &LlamaVocab<'_>, text: &str) -> Vec<LlamaToken> {
        let mut toks = vocab.tokenize(text.as_bytes(), true, false);
        if toks.len() > self.max_tokens {
            let tail = *toks.last().unwrap();
            let preserve_tail =
                vocab.is_eog(tail) || tail == vocab.sep() || tail == vocab.eos();
            toks.truncate(self.max_tokens);
            if preserve_tail && self.max_tokens >= 2 {
                *toks.last_mut().unwrap() = tail;
            }
        }
        if toks.is_empty() {
            toks.push(vocab.bos());
        }
        toks
    }

    fn embed_batch_inner(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let vocab = self.model.vocab();
        let mut tokenized: Vec<(usize, Vec<LlamaToken>)> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| (i, self.tokenize_truncated(&vocab, t)))
            .collect();
        // Group similar lengths together so packed batches maximize utilization under n_ubatch.
        tokenized.sort_by_key(|(_, toks)| toks.len());

        let pooling_type = match self.manifest.pooling {
            PoolingStrategy::Cls => LlamaPoolingType::Cls,
            PoolingStrategy::Mean => LlamaPoolingType::Mean,
        };
        let n_ctx = (self.max_tokens as u32).max(self.n_ubatch);
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8) as i32;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(self.n_ubatch)
            .with_n_ubatch(self.n_ubatch)
            .with_n_seq_max(MAX_SEQS_PER_BATCH)
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads)
            .with_embeddings(true)
            .with_pooling_type(pooling_type);

        let mut ctx = self
            .model
            .new_context(self.backend, ctx_params)
            .map_err(|e| anyhow!("failed to create llama embedding context: {e}"))?;

        let target_dims = self.manifest.matryoshka_dims.unwrap_or(self.manifest.dims);
        let mut batch = LlamaBatch::new(self.n_ubatch as usize, 1);
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];

        let mut pending: Vec<(usize, Vec<LlamaToken>)> = Vec::new();
        let mut pending_tokens = 0usize;

        let flush_batch = |ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
                           batch: &mut LlamaBatch<'_>,
                           pending: &mut Vec<(usize, Vec<LlamaToken>)>,
                           results: &mut [Vec<f32>]|
         -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            batch.clear();
            for (seq_id, (_, toks)) in pending.iter().enumerate() {
                batch
                    .add_sequence(toks, seq_id as i32, false)
                    .map_err(|e| anyhow!("failed to pack token sequence into LlamaBatch: {e}"))?;
            }
            ctx.clear_kv_cache();
            ctx.decode(batch)
                .map_err(|e| anyhow!("llama.cpp embedding decode failed: {e}"))?;

            for (seq_id, &(orig_idx, _)) in pending.iter().enumerate() {
                let emb = ctx
                    .embeddings_seq_ith(seq_id as i32)
                    .map_err(|e| anyhow!("failed to read seq {seq_id} embeddings: {e}"))?;
                let mut vec = emb[..emb.len().min(target_dims)].to_vec();
                l2_normalize(&mut vec);
                if vec.iter().any(|x| !x.is_finite()) {
                    return Err(anyhow!("llama.cpp produced non-finite embedding value"));
                }
                results[orig_idx] = vec;
            }
            pending.clear();
            Ok(())
        };

        for (orig_idx, toks) in tokenized {
            if !pending.is_empty()
                && (pending_tokens + toks.len() > self.n_ubatch as usize
                    || pending.len() >= MAX_SEQS_PER_BATCH as usize)
            {
                flush_batch(&mut ctx, &mut batch, &mut pending, &mut results)?;
                pending_tokens = 0;
            }
            pending_tokens += toks.len();
            pending.push((orig_idx, toks));
        }
        flush_batch(&mut ctx, &mut batch, &mut pending, &mut results)?;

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
            let prefixed: Vec<String> = texts
                .iter()
                .map(|t| format!("{}{}", self.manifest.doc_prefix, t))
                .collect();
            let refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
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
