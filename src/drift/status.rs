use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ast::parse_blob;
use crate::embed::Embedder;
use crate::git::{GitHealth, GitRepo};

#[derive(Debug, Clone, Default)]
pub struct StatusOptions {
    pub rev: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub no_ping: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingReport {
    pub status: String,
    pub latency_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusReport {
    pub git: GitHealth,
    pub rev: String,
    pub total_files: usize,
    pub dirty_supported_files: usize,
    pub languages: BTreeMap<String, usize>,
    pub parsed_blobs: usize,
    pub total_symbols: usize,
    pub blob_edges: usize,
    pub db_path: String,
    pub db_exists: bool,
    pub db_size_bytes: u64,
    pub unique_symbols_for_embedding: usize,
    pub embedded_symbols: usize,
    pub embedding_coverage_pct: f64,
    pub embedding_backend: String,
    pub model_id: String,
    pub dims: usize,
    pub device_or_endpoint: String,
    pub ping: PingReport,
    pub tips: Vec<String>,
}

/// Inspect Git health, `.lattice/index.db` coverage, active embedder status, live model ping,
/// and actionable usability tips.
pub fn run_status(
    repo: &GitRepo,
    embedder: &dyn Embedder,
    opts: &StatusOptions,
) -> Result<StatusReport> {
    let (store, _) = super::pipeline::ensure_bootstrapped_store(repo)?;
    let st = repo.worktree_status()?;
    let git = repo.git_health_with_status(&st);
    let snapshot = repo.resolve_snapshot_with_status(
        opts.rev.as_deref(),
        opts.worktree,
        opts.no_worktree,
        Some(&st),
    )?;
    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_oids: Vec<String> = Vec::with_capacity(snapshot.blobs.len());
    let mut unique_committed_oids: HashSet<&str> = HashSet::with_capacity(snapshot.blobs.len());
    for b in &snapshot.blobs {
        *languages.entry(b.language.to_string()).or_insert(0) += 1;
        all_oids.push(b.oid.clone());
        if !snapshot.dirty_blobs.contains_key(&b.oid) {
            unique_committed_oids.insert(b.oid.as_str());
        }
    }
    let unique_committed_blobs = unique_committed_oids.len();

    let db_path = repo.root_dir().join(".lattice").join("index.db");
    let db_exists = db_path.exists();
    let db_size_bytes = if db_exists {
        std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let mut parsed_blobs = 0usize;
    let mut total_symbols = 0usize;
    let mut blob_edges = 0usize;
    let mut unique_norms: HashSet<String> = HashSet::new();
    let mut embedded_symbols = 0usize;

    if db_exists {
        let parsed_set = store.get_parsed_blob_set(&all_oids)?;
        parsed_blobs = parsed_set.len();
        let cached_oids: Vec<String> = all_oids
            .iter()
            .filter(|oid| parsed_set.contains(*oid))
            .cloned()
            .collect();
        let syms_by_oid = store.get_symbols_for_blobs(&cached_oids)?;
        for b in &snapshot.blobs {
            if let Some(syms) = syms_by_oid.get(&b.oid) {
                total_symbols += syms.len();
            }
        }
        for syms in syms_by_oid.values() {
            for s in syms {
                unique_norms.insert(s.norm_hash.clone());
            }
        }
        blob_edges = store.count_edges_for_blobs(&cached_oids)?;
        if !unique_norms.is_empty() {
            let norm_list: Vec<String> = unique_norms.iter().cloned().collect();
            let vec_keys = store.get_vector_key_set(
                &norm_list,
                &embedder.vector_cache_key(),
                embedder.configured_dims(),
            )?;
            embedded_symbols = vec_keys.len();
        }
    }

    // Include dirty worktree symbols in counts without modifying SQLite.
    for b in &snapshot.blobs {
        if let Some(dirty_bytes) = snapshot.dirty_blobs.get(&b.oid) {
            if let Ok(parsed) = parse_blob(b.language, &b.path, dirty_bytes) {
                total_symbols += parsed.symbols.len();
                blob_edges += parsed.edges.len();
                for s in parsed.symbols {
                    unique_norms.insert(s.norm_hash);
                }
            }
        }
    }

    let unique_symbols_for_embedding = unique_norms.len();
    let embedding_coverage_pct = if unique_symbols_for_embedding == 0 {
        if unique_committed_blobs == 0 || parsed_blobs >= unique_committed_blobs {
            100.0
        } else {
            0.0
        }
    } else {
        ((embedded_symbols as f64 / unique_symbols_for_embedding as f64) * 1000.0).round() / 10.0
    };

    let ping = if opts.no_ping {
        PingReport {
            status: "skipped".to_string(),
            latency_ms: 0.0,
            error: None,
        }
    } else {
        let pt0 = Instant::now();
        match embedder.embed_query("lattice health ping") {
            Ok(_) => PingReport {
                status: "healthy".to_string(),
                latency_ms: (pt0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                error: None,
            },
            Err(err) => PingReport {
                status: "degraded".to_string(),
                latency_ms: (pt0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                error: Some(format!("{err:#}")),
            },
        }
    };

    let mut tips = Vec::new();
    if !db_exists {
        tips.push("Index not initialized: run `lat init` to warm .lattice/index.db and install Git hooks.".to_string());
    } else {
        if embedded_symbols < unique_symbols_for_embedding {
            tips.push(format!(
                "{} symbols missing embeddings for '{}': run `lat index` to warm 100% coverage.",
                unique_symbols_for_embedding.saturating_sub(embedded_symbols),
                embedder.model_id()
            ));
        }
        if parsed_blobs < unique_committed_blobs {
            tips.push(format!(
                "{} committed blobs not yet parsed in cache: run `lat index` to warm cache.",
                unique_committed_blobs.saturating_sub(parsed_blobs)
            ));
        }
    }
    if embedder.backend_name() == "DeterministicFeatureHasherEmbedder" {
        tips.push("Using lexical fallback embedder: run `lat model install embeddinggemma-2` (or set EMBEDDING_URL) for neural search.".to_string());
    }
    let root = repo.root_dir();
    if !root.join(".agents/skills/lattice/SKILL.md").exists()
        || !root.join(".github/skills/lattice/SKILL.md").exists()
    {
        tips.push("AI skill files missing or outdated: run `lat init-ai --force` to configure Copilot, Claude, Cursor, Codex, and Gemini.".to_string());
    }
    if git.hooks.iter().any(|h| h.status != "installed") {
        tips.push("Auto-index Git hooks missing: run `lat init` to install background post-commit/post-checkout hooks.".to_string());
    }

    Ok(StatusReport {
        git,
        rev: snapshot.label,
        total_files: snapshot.blobs.len(),
        dirty_supported_files: snapshot.dirty_paths.len(),
        languages,
        parsed_blobs,
        total_symbols,
        blob_edges,
        db_path: db_path.display().to_string(),
        db_exists,
        db_size_bytes,
        unique_symbols_for_embedding,
        embedded_symbols,
        embedding_coverage_pct,
        embedding_backend: embedder.backend_name().to_string(),
        model_id: embedder.model_id().to_string(),
        dims: embedder.dims(),
        device_or_endpoint: embedder.backend_detail(),
        ping,
        tips,
    })
}
