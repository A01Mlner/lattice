use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

use crate::embed::{Embedder, EMBEDDINGGEMMA_DOC_PREFIX, EMBEDDINGGEMMA_QUERY_PREFIX};
use crate::llama_embed::{
    GgufMetadata, LlamaCppEmbedder, ModelManifest, PoolingStrategy, DEFAULT_MAX_TOKENS,
};

pub const EMBEDDINGGEMMA_DEFAULT_MAX_TOKENS: usize = 1024;
const EMBEDDINGGEMMA_MRL_DIMS: &[usize] = &[128, 256, 512, 768];

#[derive(Debug, Clone, Serialize)]
pub struct ModelListEntry {
    pub name: String,
    pub active: bool,
    pub gguf_file: String,
    pub pooling: PoolingStrategy,
    pub dims: usize,
    pub matryoshka_dims: Option<usize>,
    pub max_tokens: usize,
    pub query_prefix: String,
    pub doc_prefix: String,
    pub source: String,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct ImportModelOptions {
    pub name: Option<String>,
    pub pooling: Option<PoolingStrategy>,
    pub dims: Option<usize>,
    pub max_tokens: Option<usize>,
    pub query_prefix: Option<String>,
    pub doc_prefix: Option<String>,
    pub symlink: bool,
}

/// Resolve the local model registry directory (`$LATTICE_MODELS_DIR` > `$XDG_DATA_HOME/lattice/models` > OS default).
pub fn models_root_dir() -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("LATTICE_MODELS_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed).join("lattice").join("models"));
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .map_err(|_| anyhow!("cannot determine HOME or XDG_DATA_HOME for model registry"))?;

    #[cfg(target_os = "macos")]
    {
        Ok(home
            .join("Library")
            .join("Application Support")
            .join("lattice")
            .join("models"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(home
            .join(".local")
            .join("share")
            .join("lattice")
            .join("models"))
    }
}

fn active_model_file() -> Result<PathBuf> {
    Ok(models_root_dir()?.join("active_model"))
}

/// Return the directory of the currently active local GGUF model, if present and valid.
pub fn resolve_active_model_dir() -> Result<Option<PathBuf>> {
    let active_file = active_model_file()?;
    if !active_file.exists() {
        return Ok(None);
    }
    let name = fs::read_to_string(&active_file)?.trim().to_string();
    if name.is_empty() || name == "none" || name == "lexical" {
        return Ok(None);
    }
    let dir = models_root_dir()?.join(&name);
    let manifest_path = dir.join("lattice_model.json");
    if !manifest_path.exists() {
        return Ok(None);
    }
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return Ok(None);
    };
    let Ok(manifest) = serde_json::from_str::<ModelManifest>(&raw) else {
        return Ok(None);
    };
    if dir.join(&manifest.gguf_file).exists() {
        Ok(Some(dir))
    } else {
        Ok(None)
    }
}

pub const DEFAULT_MODEL_ALIAS: &str = "embeddinggemma-2";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHfTarget {
    pub repo_id: String,
    pub gguf_file: Option<String>,
    pub default_slug: String,
    pub alias_pooling: Option<PoolingStrategy>,
    pub alias_dims: Option<usize>,
    pub alias_max_tokens: Option<usize>,
    pub alias_query_prefix: Option<String>,
    pub alias_doc_prefix: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct InstallModelOptions {
    pub file: Option<String>,
    pub dims: Option<usize>,
    pub name: Option<String>,
    pub max_tokens: Option<usize>,
    pub pooling: Option<PoolingStrategy>,
    pub query_prefix: Option<String>,
    pub doc_prefix: Option<String>,
}

struct AliasSpec {
    repo_id: &'static str,
    gguf_file: &'static str,
    pooling: PoolingStrategy,
    default_dims: Option<usize>,
    default_max_tokens: Option<usize>,
    query_prefix: &'static str,
    doc_prefix: &'static str,
}

fn lookup_alias(model_or_alias: &str) -> Option<AliasSpec> {
    match model_or_alias {
        DEFAULT_MODEL_ALIAS => Some(AliasSpec {
            repo_id: "unsloth/embeddinggemma-2-GGUF",
            gguf_file: "embeddinggemma-2-UD-Q4_K_XL.gguf",
            pooling: PoolingStrategy::Mean,
            default_dims: Some(256),
            default_max_tokens: Some(EMBEDDINGGEMMA_DEFAULT_MAX_TOKENS),
            query_prefix: EMBEDDINGGEMMA_QUERY_PREFIX,
            doc_prefix: EMBEDDINGGEMMA_DOC_PREFIX,
        }),
        _ => None,
    }
}

/// Parse a model alias (`embeddinggemma-2`), a Hugging Face repo ID (`org/repo`),
/// or a direct GGUF file path (`org/repo/file.gguf`) together with an optional `--file` flag.
pub fn parse_hf_install_target(
    model_or_alias: &str,
    file_override: Option<&str>,
) -> Result<ParsedHfTarget> {
    let trimmed = model_or_alias.trim();
    let normalized_override = file_override
        .map(|s| s.trim().trim_start_matches('/').to_string())
        .filter(|s| !s.is_empty());

    if let Some(a) = lookup_alias(trimmed) {
        return Ok(ParsedHfTarget {
            repo_id: a.repo_id.to_string(),
            gguf_file: normalized_override.or_else(|| Some(a.gguf_file.to_string())),
            default_slug: trimmed.to_string(),
            alias_pooling: Some(a.pooling),
            alias_dims: a.default_dims,
            alias_max_tokens: a.default_max_tokens,
            alias_query_prefix: Some(a.query_prefix.to_string()),
            alias_doc_prefix: Some(a.doc_prefix.to_string()),
        });
    }

    let path_trimmed = trimmed.trim_matches('/');
    let segments: Vec<&str> = path_trimmed.split('/').collect();
    if segments.len() >= 3
        && !segments[0].is_empty()
        && !segments[1].is_empty()
        && segments
            .last()
            .is_some_and(|s| !s.is_empty() && s.to_ascii_lowercase().ends_with(".gguf"))
    {
        let repo_id = format!("{}/{}", segments[0], segments[1]);
        let path_file = segments[2..].join("/");
        if let Some(ref f_norm) = normalized_override {
            if f_norm != &path_file {
                return Err(anyhow!(
                    "conflicting GGUF file: target path specifies '{path_file}' while --file specifies '{f_norm}'"
                ));
            }
        }
        return Ok(ParsedHfTarget {
            repo_id,
            gguf_file: Some(path_file.clone()),
            default_slug: slugify_name(&path_file),
            alias_pooling: None,
            alias_dims: None,
            alias_max_tokens: None,
            alias_query_prefix: None,
            alias_doc_prefix: None,
        });
    }

    if segments.len() == 2 && !segments[0].is_empty() && !segments[1].is_empty() {
        let repo_id = format!("{}/{}", segments[0], segments[1]);
        return Ok(ParsedHfTarget {
            default_slug: slugify_name(&repo_id),
            repo_id,
            gguf_file: normalized_override,
            alias_pooling: None,
            alias_dims: None,
            alias_max_tokens: None,
            alias_query_prefix: None,
            alias_doc_prefix: None,
        });
    }

    Err(anyhow!(
        "unknown alias '{model_or_alias}'; pass '{DEFAULT_MODEL_ALIAS}', a Hugging Face GGUF repo ID ('org/model-GGUF'), or a direct GGUF path ('org/model-GGUF/file.gguf')"
    ))
}

fn slugify_name(raw: &str) -> String {
    let tail = raw.rsplit('/').next().unwrap_or(raw);
    let stem = tail.strip_suffix(".gguf").unwrap_or(tail);
    let mut out = String::with_capacity(stem.len());
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "custom-model".to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_gemma_embedding_hint(hint: &str) -> bool {
    let lower = hint.to_ascii_lowercase();
    lower.contains("gemma-embedding") || lower.contains("embeddinggemma")
}

fn is_causal_decoder_hint(hint: &str) -> bool {
    if is_gemma_embedding_hint(hint) {
        return false;
    }
    let lower = hint.to_ascii_lowercase();
    ["qwen2", "qwen3", "llama", "gemma", "mistral", "phi"]
        .iter()
        .any(|kw| lower.contains(kw))
}

fn infer_defaults_from_hint(hint: &str) -> (PoolingStrategy, String, String) {
    let lower = hint.to_ascii_lowercase();
    let pooling = if is_causal_decoder_hint(&lower) {
        PoolingStrategy::Last
    } else if lower.contains("bge") {
        PoolingStrategy::Cls
    } else {
        PoolingStrategy::Mean
    };
    let (query_prefix, doc_prefix) = if is_gemma_embedding_hint(&lower) {
        (
            EMBEDDINGGEMMA_QUERY_PREFIX.to_string(),
            EMBEDDINGGEMMA_DOC_PREFIX.to_string(),
        )
    } else if lower.contains("bge") {
        (
            "Represent this sentence for searching relevant passages: ".to_string(),
            String::new(),
        )
    } else if lower.contains("e5") {
        ("query: ".to_string(), "passage: ".to_string())
    } else if lower.contains("nomic") {
        (
            "search_query: ".to_string(),
            "search_document: ".to_string(),
        )
    } else {
        (String::new(), String::new())
    };
    (pooling, query_prefix, doc_prefix)
}

fn resolve_pooling_strategy(
    override_pooling: Option<PoolingStrategy>,
    alias_pooling: Option<PoolingStrategy>,
    gguf_meta: &GgufMetadata,
    hint_pooling: PoolingStrategy,
) -> PoolingStrategy {
    if let Some(p) = override_pooling {
        return p;
    }
    if let Some(p) = alias_pooling {
        return p;
    }
    if let Some(p) = gguf_meta.pooling_type {
        return p;
    }
    if gguf_meta
        .architecture
        .as_deref()
        .is_some_and(is_gemma_embedding_hint)
    {
        return PoolingStrategy::Mean;
    }
    if gguf_meta
        .architecture
        .as_deref()
        .is_some_and(is_causal_decoder_hint)
    {
        return PoolingStrategy::Last;
    }
    hint_pooling
}

struct TempDirGuard(Option<PathBuf>);

impl TempDirGuard {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(ref path) = self.0 {
            if path.exists() {
                let _ = fs::remove_dir_all(path);
            }
        }
    }
}

fn is_mmproj_filename(name: &str) -> bool {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    base.starts_with("mmproj") || base.contains("-mmproj") || base.contains("_mmproj")
}

fn is_f16_not_bf16(name: &str) -> bool {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase()
        .replace("bf16", "");
    base.contains("-f16") || base.contains("_f16") || base.contains(".f16") || base.contains("fp16")
}

fn select_best_gguf_candidate(ggufs: &[String], prefer_avoid_f16: bool) -> Option<String> {
    let non_mmproj: Vec<&String> = ggufs.iter().filter(|n| !is_mmproj_filename(n)).collect();
    if non_mmproj.is_empty() {
        return None;
    }
    let pool: Vec<&String> = if prefer_avoid_f16 {
        let non_f16: Vec<&String> = non_mmproj
            .iter()
            .copied()
            .filter(|n| !is_f16_not_bf16(n))
            .collect();
        if non_f16.is_empty() {
            non_mmproj
        } else {
            non_f16
        }
    } else {
        non_mmproj
    };

    if let Some(q8) = pool.iter().find(|n| {
        let l = n.to_ascii_lowercase();
        l.contains("q8_0") || l.contains("q8-0")
    }) {
        return Some((*q8).clone());
    }
    if let Some(ud_q4) = pool
        .iter()
        .find(|n| n.to_ascii_lowercase().contains("ud-q4_k_xl"))
    {
        return Some((*ud_q4).clone());
    }
    pool.into_iter().next().cloned()
}

fn resolve_hf_gguf_filename(
    agent: &ureq::Agent,
    repo_id: &str,
    hf_token: Option<&str>,
) -> Result<String> {
    let api_url = format!("https://huggingface.co/api/models/{repo_id}");
    let mut req = agent.get(&api_url);
    if let Some(tok) = hf_token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req
        .call()
        .with_context(|| format!("failed to query Hugging Face model API for {repo_id}"))?;
    #[derive(Deserialize)]
    struct Sibling {
        rfilename: String,
    }
    #[derive(Deserialize)]
    struct ModelInfo {
        #[serde(default)]
        siblings: Vec<Sibling>,
    }
    let info: ModelInfo = resp.body_mut().read_json()?;
    let mut ggufs: Vec<String> = info
        .siblings
        .into_iter()
        .map(|s| s.rfilename)
        .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    ggufs.sort();
    if ggufs.is_empty() {
        return Err(anyhow!(
            "no .gguf files found in Hugging Face repo '{repo_id}'; pass --file or import a local GGUF"
        ));
    }
    select_best_gguf_candidate(&ggufs, is_gemma_embedding_hint(repo_id)).ok_or_else(|| {
        anyhow!(
            "only multimodal projector (mmproj) .gguf files found in Hugging Face repo '{repo_id}'; pass --file or import a text model GGUF"
        )
    })
}

/// Download and register the built-in `embeddinggemma-2` alias, a Hugging Face GGUF repo ID,
/// or a direct `<org>/<repo>/<file.gguf>` Hugging Face target.
pub fn install_model(
    model_or_alias: &str,
    file_override: Option<&str>,
    matryoshka_dims: Option<usize>,
    name_override: Option<&str>,
    max_tokens: usize,
    pooling_override: Option<PoolingStrategy>,
) -> Result<ModelListEntry> {
    install_model_with_options(
        model_or_alias,
        &InstallModelOptions {
            file: file_override.map(str::to_string),
            dims: matryoshka_dims,
            name: name_override.map(str::to_string),
            max_tokens: Some(max_tokens),
            pooling: pooling_override,
            query_prefix: None,
            doc_prefix: None,
        },
    )
}

/// Download and register a Hugging Face GGUF model with full prefix/pooling/dims options.
pub fn install_model_with_options(
    model_or_alias: &str,
    opts: &InstallModelOptions,
) -> Result<ModelListEntry> {
    let target = parse_hf_install_target(model_or_alias, opts.file.as_deref())?;
    let slug = slugify_name(opts.name.as_deref().unwrap_or(&target.default_slug));
    let root = models_root_dir()?;
    let model_dir = root.join(&slug);
    let tmp_dir = root.join(format!(".tmp-{slug}-{}", std::process::id()));
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;
    let mut tmp_guard = TempDirGuard::new(tmp_dir.clone());

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(600)))
        .build()
        .into();
    let hf_token = std::env::var("HF_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let remote_file = match target.gguf_file {
        Some(f) => f,
        None => resolve_hf_gguf_filename(&agent, &target.repo_id, hf_token.as_deref())?,
    };

    let gguf_url = format!(
        "https://huggingface.co/{}/resolve/main/{remote_file}",
        target.repo_id
    );
    download_hf_file(
        &agent,
        &gguf_url,
        &tmp_dir.join("model.gguf"),
        hf_token.as_deref(),
    )?;

    let hint = format!("{}/{remote_file}", target.repo_id);
    let (hint_pooling, default_q_pref, default_d_pref) = infer_defaults_from_hint(&hint);
    let effective_dims = opts.dims.or(target.alias_dims);

    let entry = finalize_staged_model(
        &tmp_dir,
        &model_dir,
        StagedModelMeta {
            slug: &slug,
            source: format!("{}:{remote_file}", target.repo_id),
            pooling_override: opts.pooling,
            alias_pooling: target.alias_pooling,
            hint_pooling: target.alias_pooling.unwrap_or(hint_pooling),
            is_gemma_hint: is_gemma_embedding_hint(&hint),
            matryoshka_dims: effective_dims,
            explicit_max_tokens: opts.max_tokens,
            alias_max_tokens: target.alias_max_tokens,
            explicit_query_prefix: opts.query_prefix.clone(),
            alias_query_prefix: target.alias_query_prefix,
            hint_query_prefix: default_q_pref,
            explicit_doc_prefix: opts.doc_prefix.clone(),
            alias_doc_prefix: target.alias_doc_prefix,
            hint_doc_prefix: default_d_pref,
        },
    )?;
    tmp_guard.disarm();
    Ok(entry)
}

struct StagedModelMeta<'a> {
    slug: &'a str,
    source: String,
    pooling_override: Option<PoolingStrategy>,
    alias_pooling: Option<PoolingStrategy>,
    hint_pooling: PoolingStrategy,
    is_gemma_hint: bool,
    matryoshka_dims: Option<usize>,
    explicit_max_tokens: Option<usize>,
    alias_max_tokens: Option<usize>,
    explicit_query_prefix: Option<String>,
    alias_query_prefix: Option<String>,
    hint_query_prefix: String,
    explicit_doc_prefix: Option<String>,
    alias_doc_prefix: Option<String>,
    hint_doc_prefix: String,
}

fn finalize_staged_model(
    tmp_dir: &Path,
    model_dir: &Path,
    meta: StagedModelMeta<'_>,
) -> Result<ModelListEntry> {
    let gguf_path = tmp_dir.join("model.gguf");
    let gguf_meta = LlamaCppEmbedder::inspect_gguf_metadata(&gguf_path)?;
    let native_dims = gguf_meta.dims;
    if let Some(d) = meta.matryoshka_dims {
        if d == 0 || d > native_dims {
            return Err(anyhow!(
                "requested --dims {d} exceeds model native n_embd {native_dims}"
            ));
        }
    }

    let is_gemma_emb = meta.is_gemma_hint
        || gguf_meta
            .architecture
            .as_deref()
            .is_some_and(is_gemma_embedding_hint);
    if is_gemma_emb {
        if is_f16_not_bf16(&meta.source) {
            eprintln!(
                "[lattice] warning: EmbeddingGemma 2 activations can overflow in float16 (NaN/degraded embeddings); prefer UD-Q4_K_XL, Q8_0, or BF16."
            );
        }
        if let Some(d) = meta.matryoshka_dims {
            if !EMBEDDINGGEMMA_MRL_DIMS.contains(&d) {
                eprintln!(
                    "[lattice] warning: EmbeddingGemma 2 MRL was trained for dimensions 128, 256, 512, or 768 (got {d}); verify retrieval quality."
                );
            }
        }
    }

    let pooling = resolve_pooling_strategy(
        meta.pooling_override,
        meta.alias_pooling,
        &gguf_meta,
        meta.hint_pooling,
    );

    let query_prefix = meta
        .explicit_query_prefix
        .or(meta.alias_query_prefix)
        .unwrap_or_else(|| {
            if meta.hint_query_prefix.is_empty() && is_gemma_emb {
                EMBEDDINGGEMMA_QUERY_PREFIX.to_string()
            } else {
                meta.hint_query_prefix
            }
        });
    let doc_prefix = meta
        .explicit_doc_prefix
        .or(meta.alias_doc_prefix)
        .unwrap_or_else(|| {
            if meta.hint_doc_prefix.is_empty() && is_gemma_emb {
                EMBEDDINGGEMMA_DOC_PREFIX.to_string()
            } else {
                meta.hint_doc_prefix
            }
        });
    let max_tokens = meta
        .explicit_max_tokens
        .or(meta.alias_max_tokens)
        .unwrap_or({
            if is_gemma_emb {
                EMBEDDINGGEMMA_DEFAULT_MAX_TOKENS
            } else {
                DEFAULT_MAX_TOKENS
            }
        });

    let manifest = ModelManifest {
        name: meta.slug.to_string(),
        source: meta.source,
        gguf_file: "model.gguf".to_string(),
        pooling,
        dims: native_dims,
        matryoshka_dims: meta.matryoshka_dims,
        max_tokens,
        query_prefix,
        doc_prefix,
    };
    fs::write(
        tmp_dir.join("lattice_model.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    smoke_test_model(tmp_dir, manifest.matryoshka_dims.unwrap_or(manifest.dims))?;

    if model_dir.exists() {
        fs::remove_dir_all(model_dir)?;
    }
    fs::rename(tmp_dir, model_dir)?;
    set_active_model(meta.slug)?;

    Ok(ModelListEntry {
        name: manifest.name,
        active: true,
        gguf_file: manifest.gguf_file,
        pooling: manifest.pooling,
        dims: manifest.dims,
        matryoshka_dims: manifest.matryoshka_dims,
        max_tokens: manifest.max_tokens,
        query_prefix: manifest.query_prefix,
        doc_prefix: manifest.doc_prefix,
        source: manifest.source,
        path: model_dir.display().to_string(),
    })
}

fn find_gguf_in_path(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let mut ggufs: Vec<PathBuf> = fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        ggufs.sort();
        if ggufs.is_empty() {
            return Err(anyhow!("no .gguf file found in {}", path.display()));
        }
        let names: Vec<String> = ggufs
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_string))
            .collect();
        let prefer_avoid_f16 = is_gemma_embedding_hint(&path.to_string_lossy())
            || names.iter().any(|n| is_gemma_embedding_hint(n));
        if let Some(chosen) = select_best_gguf_candidate(&names, prefer_avoid_f16) {
            if let Some(found) = ggufs.into_iter().find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n == chosen)
            }) {
                return Ok(found);
            }
        }
        return Err(anyhow!(
            "only multimodal projector (mmproj) .gguf files found in {}; pass a text model .gguf file",
            path.display()
        ));
    }
    Err(anyhow!("{} does not exist", path.display()))
}

/// Import a local `.gguf` file (or directory containing one) into the registry and activate it.
pub fn import_model(local_path: &Path, opts: &ImportModelOptions) -> Result<ModelListEntry> {
    let src_gguf = find_gguf_in_path(local_path)?;
    let raw_name = opts.name.as_deref().unwrap_or_else(|| {
        src_gguf
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported-model")
    });
    let slug = slugify_name(raw_name);
    let root = models_root_dir()?;
    let model_dir = root.join(&slug);
    let tmp_dir = root.join(format!(".tmp-import-{slug}-{}", std::process::id()));
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;
    let mut tmp_guard = TempDirGuard::new(tmp_dir.clone());

    let dst_gguf = tmp_dir.join("model.gguf");
    if opts.symlink {
        let abs_src = fs::canonicalize(&src_gguf)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(&abs_src, &dst_gguf)?;
        #[cfg(not(unix))]
        fs::copy(&abs_src, &dst_gguf)?;
    } else {
        fs::copy(&src_gguf, &dst_gguf)?;
    }

    let hint = format!(
        "{} {}",
        slug,
        src_gguf.file_name().and_then(|s| s.to_str()).unwrap_or("")
    );
    let (hint_pooling, default_q_pref, default_d_pref) = infer_defaults_from_hint(&hint);
    let entry = finalize_staged_model(
        &tmp_dir,
        &model_dir,
        StagedModelMeta {
            slug: &slug,
            source: fs::canonicalize(&src_gguf)?.display().to_string(),
            pooling_override: opts.pooling,
            alias_pooling: None,
            hint_pooling,
            is_gemma_hint: is_gemma_embedding_hint(&hint),
            matryoshka_dims: opts.dims,
            explicit_max_tokens: opts.max_tokens,
            alias_max_tokens: None,
            explicit_query_prefix: opts.query_prefix.clone(),
            alias_query_prefix: None,
            hint_query_prefix: default_q_pref,
            explicit_doc_prefix: opts.doc_prefix.clone(),
            alias_doc_prefix: None,
            hint_doc_prefix: default_d_pref,
        },
    )?;
    tmp_guard.disarm();
    Ok(entry)
}

pub fn list_models() -> Result<Vec<ModelListEntry>> {
    let root = models_root_dir()?;
    if !root.exists() {
        return Ok(Vec::new());
    }
    let active_name = resolve_active_name()?;
    let mut entries = Vec::new();
    for item in fs::read_dir(&root)? {
        let item = item?;
        let path = item.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join("lattice_model.json");
        if !manifest_path.exists() {
            continue;
        }
        let Ok(manifest) =
            serde_json::from_str::<ModelManifest>(&fs::read_to_string(&manifest_path)?)
        else {
            continue;
        };
        if !path.join(&manifest.gguf_file).exists() {
            continue;
        }
        let is_active = active_name.as_deref() == Some(manifest.name.as_str());
        entries.push(ModelListEntry {
            name: manifest.name,
            active: is_active,
            gguf_file: manifest.gguf_file,
            pooling: manifest.pooling,
            dims: manifest.dims,
            matryoshka_dims: manifest.matryoshka_dims,
            max_tokens: manifest.max_tokens,
            query_prefix: manifest.query_prefix,
            doc_prefix: manifest.doc_prefix,
            source: manifest.source,
            path: path.display().to_string(),
        });
    }
    entries.sort_by(|a, b| b.active.cmp(&a.active).then_with(|| a.name.cmp(&b.name)));
    Ok(entries)
}

pub fn use_model(name: &str) -> Result<()> {
    let root = models_root_dir()?;
    if name == "none" || name == "lexical" {
        let active_file = active_model_file()?;
        if active_file.exists() {
            fs::remove_file(&active_file)?;
        }
        return Ok(());
    }
    let dir = root.join(name);
    let manifest_path = dir.join("lattice_model.json");
    if !manifest_path.exists() {
        return Err(anyhow!(
            "model '{name}' is not installed in {}",
            root.display()
        ));
    }
    let manifest: ModelManifest = serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;
    if !dir.join(&manifest.gguf_file).exists() {
        return Err(anyhow!(
            "model '{name}' is missing GGUF weights ({}); reinstall with `lat model install {name}`",
            dir.join(&manifest.gguf_file).display()
        ));
    }
    set_active_model(name)
}

pub fn remove_model(name: &str) -> Result<()> {
    let root = models_root_dir()?;
    let dir = root.join(name);
    if !dir.exists() {
        return Err(anyhow!(
            "model '{name}' is not installed in {}",
            root.display()
        ));
    }
    fs::remove_dir_all(&dir)?;
    if resolve_active_name()?.as_deref() == Some(name) {
        let active_file = active_model_file()?;
        if active_file.exists() {
            fs::remove_file(&active_file)?;
        }
    }
    Ok(())
}

fn resolve_active_name() -> Result<Option<String>> {
    let active_file = active_model_file()?;
    if !active_file.exists() {
        return Ok(None);
    }
    let s = fs::read_to_string(&active_file)?.trim().to_string();
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s))
    }
}

fn set_active_model(name: &str) -> Result<()> {
    let root = models_root_dir()?;
    fs::create_dir_all(&root)?;
    fs::write(active_model_file()?, format!("{name}\n"))?;
    Ok(())
}

fn smoke_test_model(model_dir: &Path, expected_dims: usize) -> Result<()> {
    let embedder = LlamaCppEmbedder::from_dir(model_dir)?;
    let vec = embedder.embed_query("fn smoke_test(x: i32) -> i32 { x + 1 }")?;
    if vec.len() != expected_dims {
        return Err(anyhow!(
            "smoke test expected {expected_dims} dims, got {}",
            vec.len()
        ));
    }
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if !norm_sq.is_finite() || norm_sq < 0.5 {
        return Err(anyhow!(
            "smoke test produced invalid embedding vector (norm_sq={norm_sq})"
        ));
    }
    Ok(())
}

fn download_hf_file(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    hf_token: Option<&str>,
) -> Result<()> {
    let mut req = agent.get(url);
    if let Some(tok) = hf_token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let resp = req
        .call()
        .with_context(|| format!("failed to download {url}"))?;
    let total_len: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok());

    let fname = dest.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    if let Some(total) = total_len {
        if total > 1_000_000 {
            eprintln!(
                "[lattice] downloading {} ({:.1} MB)...",
                fname,
                total as f64 / (1024.0 * 1024.0)
            );
        }
    }

    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(dest)?;
    let mut buf = [0u8; 65536];
    let mut downloaded = 0u64;
    let mut next_report_mb = 25u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if let Some(total) = total_len {
            if total > 30_000_000 && downloaded >= next_report_mb * 1024 * 1024 {
                let pct = (downloaded as f64 / total as f64) * 100.0;
                eprintln!(
                    "[lattice] {} {:.0}% ({:.1}/{:.1} MB)",
                    fname,
                    pct,
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                );
                next_report_mb += 25;
            }
        }
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_detects_last_pooling_for_causal_backbones_and_respects_override() {
        for hint in [
            "qwen2-0.5b-embed",
            "mradermacher/jina-embeddings-v5-text-small-retrieval-GGUF/qwen3.gguf",
            "Qwen2.5-Coder",
            "meta-llama-3-8b",
            "google-gemma-2b",
            "mistral-7b-embed",
            "microsoft-phi-3",
        ] {
            let (pooling, _, _) = infer_defaults_from_hint(hint);
            assert_eq!(pooling, PoolingStrategy::Last, "expected Last for {hint}");
        }

        let qwen_meta = GgufMetadata {
            dims: 896,
            architecture: Some("qwen2".to_string()),
            pooling_type: None,
        };
        assert_eq!(
            resolve_pooling_strategy(None, None, &qwen_meta, PoolingStrategy::Mean),
            PoolingStrategy::Last
        );
        assert_eq!(
            resolve_pooling_strategy(
                Some(PoolingStrategy::Mean),
                None,
                &qwen_meta,
                PoolingStrategy::Last
            ),
            PoolingStrategy::Mean
        );

        let explicit_gguf_meta = GgufMetadata {
            dims: 1024,
            architecture: Some("qwen3".to_string()),
            pooling_type: Some(PoolingStrategy::Last),
        };
        assert_eq!(
            resolve_pooling_strategy(None, None, &explicit_gguf_meta, PoolingStrategy::Mean),
            PoolingStrategy::Last
        );

        for hint in [
            "unsloth/embeddinggemma-2-GGUF",
            "unsloth/embeddinggemma-300m-GGUF",
            "gemma-embedding",
            "gemma-embedding2",
        ] {
            let (pooling, q_pref, d_pref) = infer_defaults_from_hint(hint);
            assert_eq!(pooling, PoolingStrategy::Mean, "expected Mean for {hint}");
            assert_eq!(q_pref, EMBEDDINGGEMMA_QUERY_PREFIX);
            assert_eq!(d_pref, EMBEDDINGGEMMA_DOC_PREFIX);
        }

        for arch in ["gemma-embedding", "gemma-embedding2"] {
            let gemma_emb_meta = GgufMetadata {
                dims: 768,
                architecture: Some(arch.to_string()),
                pooling_type: None,
            };
            assert_eq!(
                resolve_pooling_strategy(None, None, &gemma_emb_meta, PoolingStrategy::Last),
                PoolingStrategy::Mean
            );
            assert_eq!(
                resolve_pooling_strategy(
                    Some(PoolingStrategy::Cls),
                    None,
                    &gemma_emb_meta,
                    PoolingStrategy::Mean
                ),
                PoolingStrategy::Cls
            );
        }
    }

    #[test]
    fn temp_dir_guard_removes_staging_dir_on_drop_unless_disarmed() {
        let base = tempfile::tempdir().unwrap();
        let tmp_fail = base.path().join(".tmp-fail");
        fs::create_dir_all(&tmp_fail).unwrap();
        {
            let _guard = TempDirGuard::new(tmp_fail.clone());
        }
        assert!(!tmp_fail.exists(), ".tmp-* dir should be removed on drop");

        let tmp_ok = base.path().join(".tmp-ok");
        fs::create_dir_all(&tmp_ok).unwrap();
        {
            let mut guard = TempDirGuard::new(tmp_ok.clone());
            guard.disarm();
        }
        assert!(tmp_ok.exists(), "disarmed guard must leave dir intact");
    }

    #[test]
    fn parse_hf_target_supports_embeddinggemma2_3seg_and_file_flag() {
        let def = parse_hf_install_target("embeddinggemma-2", None).unwrap();
        assert_eq!(def.repo_id, "unsloth/embeddinggemma-2-GGUF");
        assert_eq!(
            def.gguf_file.as_deref(),
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
        );
        assert_eq!(def.default_slug, "embeddinggemma-2");
        assert_eq!(def.alias_pooling, Some(PoolingStrategy::Mean));
        assert_eq!(def.alias_dims, Some(256));
        assert_eq!(def.alias_max_tokens, Some(EMBEDDINGGEMMA_DEFAULT_MAX_TOKENS));
        assert_eq!(
            def.alias_query_prefix.as_deref(),
            Some(EMBEDDINGGEMMA_QUERY_PREFIX)
        );
        assert_eq!(
            def.alias_doc_prefix.as_deref(),
            Some(EMBEDDINGGEMMA_DOC_PREFIX)
        );

        assert!(parse_hf_install_target("bge-small", None).is_err());
        assert!(parse_hf_install_target("jina-code", None).is_err());

        let combined = parse_hf_install_target(
            "unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf",
            None,
        )
        .unwrap();
        assert_eq!(combined.repo_id, "unsloth/embeddinggemma-2-GGUF");
        assert_eq!(
            combined.gguf_file.as_deref(),
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
        );
        assert_eq!(combined.default_slug, "embeddinggemma-2-UD-Q4_K_XL");

        let nested = parse_hf_install_target("org/repo/sub/dir/model.gguf", None).unwrap();
        assert_eq!(nested.repo_id, "org/repo");
        assert_eq!(nested.gguf_file.as_deref(), Some("sub/dir/model.gguf"));

        let same_flag = parse_hf_install_target(
            "unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf",
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf"),
        )
        .unwrap();
        assert_eq!(
            same_flag.gguf_file.as_deref(),
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
        );

        let conflict = parse_hf_install_target(
            "unsloth/embeddinggemma-2-GGUF/a.gguf",
            Some("b.gguf"),
        );
        assert!(conflict.is_err());

        let separate = parse_hf_install_target(
            "unsloth/embeddinggemma-2-GGUF",
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf"),
        )
        .unwrap();
        assert_eq!(separate.repo_id, "unsloth/embeddinggemma-2-GGUF");
        assert_eq!(
            separate.gguf_file.as_deref(),
            Some("embeddinggemma-2-UD-Q4_K_XL.gguf")
        );
    }

    #[test]
    fn gguf_selection_excludes_mmproj_and_avoids_f16_for_embeddinggemma() {
        assert!(is_mmproj_filename("mmproj-BF16.gguf"));
        assert!(is_mmproj_filename("mmproj-Q8_0.gguf"));
        assert!(is_mmproj_filename("sub/embeddinggemma-mmproj-F16.gguf"));
        assert!(!is_mmproj_filename("embeddinggemma-2-UD-Q4_K_XL.gguf"));

        assert!(is_f16_not_bf16("embeddinggemma-2-F16.gguf"));
        assert!(is_f16_not_bf16("model_fp16.gguf"));
        assert!(!is_f16_not_bf16("embeddinggemma-2-BF16.gguf"));
        assert!(!is_f16_not_bf16("embeddinggemma-2-UD-Q4_K_XL.gguf"));

        let repo_files = vec![
            "embeddinggemma-2-BF16.gguf".to_string(),
            "embeddinggemma-2-F16.gguf".to_string(),
            "embeddinggemma-2-Q8_0.gguf".to_string(),
            "embeddinggemma-2-UD-Q4_K_XL.gguf".to_string(),
            "mmproj-BF16.gguf".to_string(),
            "mmproj-F16.gguf".to_string(),
            "mmproj-Q8_0.gguf".to_string(),
        ];
        assert_eq!(
            select_best_gguf_candidate(&repo_files, true).as_deref(),
            Some("embeddinggemma-2-Q8_0.gguf")
        );

        let f16_vs_bf16 = vec![
            "embeddinggemma-2-BF16.gguf".to_string(),
            "embeddinggemma-2-F16.gguf".to_string(),
            "mmproj-Q8_0.gguf".to_string(),
        ];
        assert_eq!(
            select_best_gguf_candidate(&f16_vs_bf16, true).as_deref(),
            Some("embeddinggemma-2-BF16.gguf")
        );

        let only_mmproj = vec![
            "mmproj-BF16.gguf".to_string(),
            "mmproj-Q8_0.gguf".to_string(),
        ];
        assert_eq!(select_best_gguf_candidate(&only_mmproj, true), None);
    }
}
