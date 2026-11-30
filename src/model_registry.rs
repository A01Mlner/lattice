use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::embed::Embedder;
use crate::llama_embed::{LlamaCppEmbedder, ModelManifest, PoolingStrategy};

#[derive(Debug, Clone, Serialize)]
pub struct ModelListEntry {
    pub name: String,
    pub active: bool,
    pub gguf_file: String,
    pub pooling: PoolingStrategy,
    pub dims: usize,
    pub matryoshka_dims: Option<usize>,
    pub max_tokens: usize,
    pub source: String,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct ImportModelOptions {
    pub name: Option<String>,
    pub pooling: Option<PoolingStrategy>,
    pub dims: Option<usize>,
    pub max_tokens: usize,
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

struct AliasSpec {
    repo_id: &'static str,
    gguf_file: &'static str,
    pooling: PoolingStrategy,
    query_prefix: &'static str,
    doc_prefix: &'static str,
}

fn lookup_alias(model_or_alias: &str) -> Option<AliasSpec> {
    match model_or_alias {
        "bge-small" => Some(AliasSpec {
            repo_id: "CompendiumLabs/bge-small-en-v1.5-gguf",
            gguf_file: "bge-small-en-v1.5-q8_0.gguf",
            pooling: PoolingStrategy::Cls,
            query_prefix: "Represent this sentence for searching relevant passages: ",
            doc_prefix: "",
        }),
        "jina-code" => Some(AliasSpec {
            repo_id: "second-state/jina-embeddings-v2-base-code-GGUF",
            gguf_file: "jina-embeddings-v2-base-code-Q8_0.gguf",
            pooling: PoolingStrategy::Mean,
            query_prefix: "",
            doc_prefix: "",
        }),
        _ => None,
    }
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

fn infer_defaults_from_hint(hint: &str) -> (PoolingStrategy, String, String) {
    let lower = hint.to_ascii_lowercase();
    let pooling = if lower.contains("bge") {
        PoolingStrategy::Cls
    } else {
        PoolingStrategy::Mean
    };
    let (query_prefix, doc_prefix) = if lower.contains("bge") {
        (
            "Represent this sentence for searching relevant passages: ".to_string(),
            String::new(),
        )
    } else if lower.contains("e5") {
        ("query: ".to_string(), "passage: ".to_string())
    } else if lower.contains("nomic") {
        ("search_query: ".to_string(), "search_document: ".to_string())
    } else {
        (String::new(), String::new())
    };
    (pooling, query_prefix, doc_prefix)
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
    if let Some(q8) = ggufs.iter().find(|n| {
        let l = n.to_ascii_lowercase();
        l.contains("q8_0") || l.contains("q8-0")
    }) {
        return Ok(q8.clone());
    }
    Ok(ggufs.into_iter().next().unwrap())
}

/// Download and register a built-in alias (`bge-small`, `jina-code`) or Hugging Face GGUF repo ID.
pub fn install_model(
    model_or_alias: &str,
    file_override: Option<&str>,
    matryoshka_dims: Option<usize>,
    name_override: Option<&str>,
    max_tokens: usize,
    pooling_override: Option<PoolingStrategy>,
) -> Result<ModelListEntry> {
    let alias = lookup_alias(model_or_alias);
    let repo_id = alias
        .as_ref()
        .map(|a| a.repo_id)
        .unwrap_or(model_or_alias);
    if !repo_id.contains('/') {
        return Err(anyhow!(
            "unknown alias '{model_or_alias}'; pass 'bge-small', 'jina-code', or a Hugging Face GGUF repo ID ('org/model-GGUF')"
        ));
    }

    let slug = slugify_name(name_override.unwrap_or(model_or_alias));
    let root = models_root_dir()?;
    let model_dir = root.join(&slug);
    let tmp_dir = root.join(format!(".tmp-{slug}-{}", std::process::id()));
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;

    let install_res = (|| -> Result<ModelListEntry> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(600)))
            .build()
            .into();
        let hf_token = std::env::var("HF_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let remote_file = if let Some(f) = file_override {
            f.to_string()
        } else if let Some(ref a) = alias {
            a.gguf_file.to_string()
        } else {
            resolve_hf_gguf_filename(&agent, repo_id, hf_token.as_deref())?
        };

        let gguf_url = format!("https://huggingface.co/{repo_id}/resolve/main/{remote_file}");
        let local_gguf = tmp_dir.join("model.gguf");
        download_hf_file(&agent, &gguf_url, &local_gguf, hf_token.as_deref())?;

        let native_dims = LlamaCppEmbedder::inspect_gguf_dims(&local_gguf)?;
        if let Some(d) = matryoshka_dims {
            if d == 0 || d > native_dims {
                return Err(anyhow!(
                    "requested --dims {d} exceeds model native n_embd {native_dims}"
                ));
            }
        }

        let (default_pooling, query_prefix, doc_prefix) = match alias {
            Some(ref a) => (
                a.pooling,
                a.query_prefix.to_string(),
                a.doc_prefix.to_string(),
            ),
            None => infer_defaults_from_hint(&format!("{repo_id}/{remote_file}")),
        };
        let pooling = pooling_override.unwrap_or(default_pooling);

        let manifest = ModelManifest {
            name: slug.clone(),
            source: format!("{repo_id}:{remote_file}"),
            gguf_file: "model.gguf".to_string(),
            pooling,
            dims: native_dims,
            matryoshka_dims,
            max_tokens,
            query_prefix,
            doc_prefix,
        };
        fs::write(
            tmp_dir.join("lattice_model.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        smoke_test_model(&tmp_dir, manifest.matryoshka_dims.unwrap_or(manifest.dims))?;

        if model_dir.exists() {
            fs::remove_dir_all(&model_dir)?;
        }
        fs::rename(&tmp_dir, &model_dir)?;
        set_active_model(&slug)?;

        Ok(ModelListEntry {
            name: manifest.name,
            active: true,
            gguf_file: manifest.gguf_file,
            pooling: manifest.pooling,
            dims: manifest.dims,
            matryoshka_dims: manifest.matryoshka_dims,
            max_tokens: manifest.max_tokens,
            source: manifest.source,
            path: model_dir.display().to_string(),
        })
    })();

    if install_res.is_err() && tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    install_res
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
        if let Some(q8) = ggufs.iter().find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().contains("q8_0"))
        }) {
            return Ok(q8.clone());
        }
        if let Some(first) = ggufs.into_iter().next() {
            return Ok(first);
        }
        return Err(anyhow!("no .gguf file found in {}", path.display()));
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

    let res = (|| -> Result<ModelListEntry> {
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

        let native_dims = LlamaCppEmbedder::inspect_gguf_dims(&dst_gguf)?;
        if let Some(d) = opts.dims {
            if d == 0 || d > native_dims {
                return Err(anyhow!(
                    "requested --dims {d} exceeds model native n_embd {native_dims}"
                ));
            }
        }

        let hint = format!(
            "{} {}",
            slug,
            src_gguf.file_name().and_then(|s| s.to_str()).unwrap_or("")
        );
        let (default_pooling, default_q_pref, default_d_pref) = infer_defaults_from_hint(&hint);

        let manifest = ModelManifest {
            name: slug.clone(),
            source: fs::canonicalize(&src_gguf)?.display().to_string(),
            gguf_file: "model.gguf".to_string(),
            pooling: opts.pooling.unwrap_or(default_pooling),
            dims: native_dims,
            matryoshka_dims: opts.dims,
            max_tokens: opts.max_tokens,
            query_prefix: opts.query_prefix.clone().unwrap_or(default_q_pref),
            doc_prefix: opts.doc_prefix.clone().unwrap_or(default_d_pref),
        };
        fs::write(
            tmp_dir.join("lattice_model.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        smoke_test_model(&tmp_dir, manifest.matryoshka_dims.unwrap_or(manifest.dims))?;

        if model_dir.exists() {
            fs::remove_dir_all(&model_dir)?;
        }
        fs::rename(&tmp_dir, &model_dir)?;
        set_active_model(&slug)?;

        Ok(ModelListEntry {
            name: manifest.name,
            active: true,
            gguf_file: manifest.gguf_file,
            pooling: manifest.pooling,
            dims: manifest.dims,
            matryoshka_dims: manifest.matryoshka_dims,
            max_tokens: manifest.max_tokens,
            source: manifest.source,
            path: model_dir.display().to_string(),
        })
    })();

    if res.is_err() && tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    res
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

    let fname = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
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
