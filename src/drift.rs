use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::IsTerminal;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ast::common::strip_generic_args;
use crate::ast::{is_test_path, parse_blob_thread_local_with_path};
use crate::embed::{
    DeterministicFeatureHasherEmbedder, Embedder, QuantizedVec, cosine_similarity_i8,
    quantize_f32_to_i8,
};
use crate::git::{GitHealth, GitRepo, HookInstallResult, SourceChange, TreeBlob};
use crate::store::{
    BlobWriteEntry, FlatQuantizedVectors, RawQueryResult, Store, StoredEdge, StoredSymbol,
};

const CROSS_FILE_MOVE_EDIT_THRESHOLD: f32 = 0.75;
const TWO_STAGE_CANDIDATE_LIMIT: usize = 256;
const HTTP_BATCH_SIZE: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriftStatus {
    Modified,
    FormattingOnly,
    Moved,
    MovedAndModified,
    Added,
    Removed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftEntry {
    pub symbol_name: String,
    pub kind: String,
    pub status: DriftStatus,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_start_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_end_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_start_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_end_line: Option<usize>,
    pub semantic_drift: f32,
    pub lines_added: usize,
    pub lines_removed: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_norm_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_norm_hash: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftReport {
    pub rev_a: String,
    pub rev_b: String,
    pub model_id: String,
    pub files_changed: usize,
    pub blobs_parsed: usize,
    pub blobs_cached: usize,
    pub parse_errors: usize,
    pub unchanged_symbols: usize,
    pub formatting_only_symbols: usize,
    pub moved_symbols: usize,
    pub entries: Vec<DriftEntry>,
}

#[derive(Debug, Clone)]
pub struct QueryOptions {
    pub rev: String,
    pub explicit_rev: bool,
    pub worktree: bool,
    pub no_worktree: bool,
    pub top_k: usize,
    pub full_index: bool,
    pub no_tests: bool,
    pub include_tests: bool,
    pub path: Option<String>,
    pub kind: Option<String>,
    pub include_source: bool,
    pub max_tokens: usize,
    pub verbose: bool,
}

impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            rev: "HEAD".to_string(),
            explicit_rev: false,
            worktree: false,
            no_worktree: false,
            top_k: 10,
            full_index: false,
            no_tests: false,
            include_tests: false,
            path: None,
            kind: None,
            include_source: false,
            max_tokens: 4000,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryHit {
    pub rank: usize,
    pub score: f32,
    pub path: String,
    pub symbol_name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    pub norm_hash: String,
    pub is_test: bool,
    pub imports: Vec<String>,
    pub neighbor_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryReport {
    pub query: String,
    pub rev: String,
    pub model_id: String,
    pub retrieval_mode: String,
    pub total_files: usize,
    pub total_symbols: usize,
    pub blobs_parsed: usize,
    pub blobs_cached: usize,
    pub parse_errors: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_tokens_used: Option<usize>,
    pub results: Vec<QueryHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReport {
    pub rev: String,
    pub model_id: String,
    pub dims: usize,
    pub total_files: usize,
    pub total_symbols: usize,
    pub blobs_parsed: usize,
    pub blobs_cached: usize,
    pub vectors_embedded: usize,
    pub vectors_cached: usize,
    pub parse_errors: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitReport {
    pub repo_root: String,
    pub db_path: String,
    pub exclude_path: String,
    pub exclude_updated: bool,
    pub embedding_backend: String,
    pub model_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub install_tip: Option<String>,
    pub hooks_installed: bool,
    pub hooks: Vec<HookInstallResult>,
    pub index: IndexReport,
}

#[derive(Debug, Clone)]
struct BlobRef {
    oid: String,
    path: String,
    language: &'static str,
}

struct ParsedBlobsState {
    blobs_parsed: usize,
    blobs_cached: usize,
    parse_errors: usize,
    symbols_by_oid: HashMap<String, Vec<StoredSymbol>>,
    ephemeral_edges: HashMap<String, Vec<StoredEdge>>,
    ephemeral_imports: HashMap<String, Vec<String>>,
    embed_texts: HashMap<String, String>,
    local_vecs: Vec<(String, QuantizedVec)>,
}

struct ParsedWorkerOutput {
    is_dirty: bool,
    entry: BlobWriteEntry,
    stored_syms: Vec<StoredSymbol>,
    ephemeral_edges: Vec<StoredEdge>,
    local_vecs: Vec<(String, QuantizedVec)>,
    embed_texts: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct SymOcc {
    path: String,
    oid: String,
    sym: StoredSymbol,
}

#[inline]
fn adjust_test_score(raw_score: f32, is_test: bool, include_tests: bool) -> f32 {
    if is_test && !include_tests {
        if raw_score > 0.0 {
            raw_score * 0.85
        } else {
            raw_score * 1.15
        }
    } else {
        raw_score
    }
}

fn normalize_path_prefix(prefix: &str) -> String {
    let p = prefix.trim().replace('\\', "/");
    p.strip_prefix("./").unwrap_or(&p).trim_end_matches('/').to_string()
}

pub(crate) fn matches_path_prefix(path: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let clean = normalize_path_prefix(raw);
    if clean.is_empty() {
        return true;
    }
    path == clean || path.starts_with(&format!("{clean}/")) || path.starts_with(&clean)
}

pub(crate) fn matches_kind_filter(kind: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let wanted: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.is_empty() {
        return true;
    }
    let k = kind.to_ascii_lowercase();
    wanted.iter().any(|w| w == &k)
}

#[inline]
pub(crate) fn estimate_tokens(text: &str) -> usize {
    (text.len() + 3) / 4
}

fn read_cached_blob<'a>(
    repo: &GitRepo,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    cache: &'a mut HashMap<String, Vec<u8>>,
    oid: &str,
) -> Option<&'a [u8]> {
    if !cache.contains_key(oid) {
        if let Some(bytes) = dirty_blobs.get(oid) {
            cache.insert(oid.to_string(), bytes.clone());
        } else if let Ok(bytes) = repo.read_blob(oid) {
            cache.insert(oid.to_string(), bytes);
        }
    }
    cache.get(oid).map(Vec::as_slice)
}

fn extract_source_with_budget(
    repo: &GitRepo,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    cache: &mut HashMap<String, Vec<u8>>,
    oid: &str,
    start_line: usize,
    end_line: usize,
    tokens_used: &mut usize,
    max_tokens: usize,
) -> Option<String> {
    if max_tokens > 0 && *tokens_used >= max_tokens {
        return None;
    }
    let bytes = read_cached_blob(repo, dirty_blobs, cache, oid)?;
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || start_line == 0 {
        return None;
    }
    let idx0 = start_line.saturating_sub(1).min(lines.len());
    let idx1 = end_line.max(start_line).min(lines.len());
    if idx0 >= idx1 {
        return None;
    }
    let snippet = lines[idx0..idx1].join("\n");
    let toks = estimate_tokens(&snippet);
    if max_tokens == 0 || *tokens_used + toks <= max_tokens {
        *tokens_used += toks;
        return Some(snippet);
    }
    let remaining_toks = max_tokens.saturating_sub(*tokens_used);
    if remaining_toks < 16 {
        return None;
    }
    let max_bytes = remaining_toks * 4;
    let mut truncated = String::new();
    for line in &lines[idx0..idx1] {
        if truncated.len() + line.len() + 24 > max_bytes {
            break;
        }
        if !truncated.is_empty() {
            truncated.push('\n');
        }
        truncated.push_str(line);
    }
    if truncated.is_empty() {
        return None;
    }
    truncated.push_str("\n// ... [truncated at --max-tokens budget]");
    *tokens_used += estimate_tokens(&truncated);
    Some(truncated)
}

fn ensure_blobs_parsed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[BlobRef],
    dirty_blobs: &HashMap<String, Vec<u8>>,
    fused_local_embedder: Option<&dyn Embedder>,
    keep_embed_texts: bool,
) -> Result<ParsedBlobsState> {
    let mut unique_by_oid: HashMap<String, (String, &'static str)> =
        HashMap::with_capacity(blob_refs.len());
    for b in blob_refs {
        unique_by_oid
            .entry(b.oid.clone())
            .or_insert_with(|| (b.path.clone(), b.language));
    }

    let all_oids: Vec<String> = unique_by_oid.keys().cloned().collect();
    let cached_set = store.get_parsed_blob_set(&all_oids)?;

    let uncached: Vec<(String, String, &'static str)> = unique_by_oid
        .iter()
        .filter(|(oid, _)| !cached_set.contains(*oid))
        .map(|(oid, (path, lang))| (oid.clone(), path.clone(), *lang))
        .collect();
    let cached_oids: Vec<String> = unique_by_oid
        .keys()
        .filter(|oid| cached_set.contains(*oid))
        .cloned()
        .collect();

    let blobs_cached = cached_oids.len();
    let blobs_parsed = uncached.len();
    let mut parse_errors = 0usize;

    let mut symbols_by_oid = if !cached_oids.is_empty() {
        store.get_symbols_for_blobs(&cached_oids)?
    } else {
        HashMap::new()
    };
    let mut ephemeral_edges: HashMap<String, Vec<StoredEdge>> = HashMap::new();
    let mut ephemeral_imports: HashMap<String, Vec<String>> = HashMap::new();

    let mut local_vecs: Vec<(String, QuantizedVec)> = Vec::new();
    let mut seen_new_norms: HashSet<String> = HashSet::new();
    let mut embed_texts: HashMap<String, String> = HashMap::new();

    if !uncached.is_empty() {
        let sync_repo = repo.to_sync();
        for chunk in uncached.chunks(1024) {
            let parsed_results: Vec<Result<ParsedWorkerOutput>> = chunk
                .par_iter()
                .map_init(
                    || sync_repo.to_thread_local(),
                    |local_repo, (oid, path, lang)| {
                        let (is_dirty, bytes) = if let Some(b) = dirty_blobs.get(oid) {
                            (true, b.clone())
                        } else {
                            (false, GitRepo::read_blob_from(local_repo, oid)?)
                        };
                        let parsed = parse_blob_thread_local_with_path(lang, path, &bytes)?;
                        let had_errors = parsed.had_errors;

                        let stored_syms: Vec<StoredSymbol> = parsed
                            .symbols
                            .iter()
                            .map(|s| StoredSymbol {
                                blob_oid: oid.clone(),
                                symbol_name: s.symbol_name.clone(),
                                kind: s.kind.clone(),
                                start_line: s.start_line,
                                end_line: s.end_line,
                                raw_hash: s.raw_hash.clone(),
                                norm_hash: s.norm_hash.clone(),
                                is_test: s.is_test,
                            })
                            .collect();

                        let ephemeral_edges = if is_dirty {
                            parsed
                                .edges
                                .iter()
                                .map(|e| StoredEdge {
                                    blob_oid: oid.clone(),
                                    src_symbol: e.src_symbol.clone(),
                                    src_start_line: e.src_start_line,
                                    dst_symbol: e.dst_symbol.clone(),
                                    edge_kind: e.edge_kind.clone(),
                                    confidence: e.confidence,
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };

                        let mut worker_vecs = Vec::new();
                        let mut worker_texts = Vec::new();

                        if let Some(emb) = fused_local_embedder {
                            let mut seen = HashSet::new();
                            for s in &parsed.symbols {
                                if seen.insert(s.norm_hash.clone()) {
                                    let qv = emb.embed_text_quantized(&s.embed_text)?;
                                    worker_vecs.push((s.norm_hash.clone(), qv));
                                }
                            }
                        }
                        if keep_embed_texts {
                            for s in &parsed.symbols {
                                worker_texts.push((s.norm_hash.clone(), s.embed_text.clone()));
                            }
                        }

                        let mut entry = BlobWriteEntry {
                            blob_oid: oid.clone(),
                            language: (*lang).to_string(),
                            had_errors,
                            symbols: parsed.symbols,
                            imports: parsed.imports,
                            edges: parsed.edges,
                        };
                        for sym in &mut entry.symbols {
                            sym.embed_text = String::new();
                        }

                        Ok(ParsedWorkerOutput {
                            is_dirty,
                            entry,
                            stored_syms,
                            ephemeral_edges,
                            local_vecs: worker_vecs,
                            embed_texts: worker_texts,
                        })
                    },
                )
                .collect();

            let mut write_entries = Vec::with_capacity(parsed_results.len());
            for res in parsed_results {
                let out = res?;
                if out.entry.had_errors {
                    parse_errors += 1;
                }
                symbols_by_oid.insert(out.entry.blob_oid.clone(), out.stored_syms);
                for (nh, qv) in out.local_vecs {
                    if seen_new_norms.insert(nh.clone()) {
                        local_vecs.push((nh, qv));
                    }
                }
                for (nh, txt) in out.embed_texts {
                    embed_texts.entry(nh).or_insert(txt);
                }
                if out.is_dirty {
                    ephemeral_edges.insert(out.entry.blob_oid.clone(), out.ephemeral_edges);
                    ephemeral_imports.insert(out.entry.blob_oid.clone(), out.entry.imports);
                } else {
                    write_entries.push(out.entry);
                }
            }

            write_entries.sort_by(|a, b| a.blob_oid.cmp(&b.blob_oid));
            store.put_parsed_blobs_batch(&write_entries)?;
        }
    }

    Ok(ParsedBlobsState {
        blobs_parsed,
        blobs_cached,
        parse_errors,
        symbols_by_oid,
        ephemeral_edges,
        ephemeral_imports,
        embed_texts,
        local_vecs,
    })
}

fn hydrate_missing_embed_texts(
    repo: &GitRepo,
    missing_norms: &[String],
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    embed_texts: &mut HashMap<String, String>,
) -> Result<()> {
    let mut blobs_to_reparse: HashMap<String, (String, &'static str)> = HashMap::new();
    for nh in missing_norms {
        if !embed_texts.contains_key(nh) {
            if let Some((oid, path, lang)) = norm_to_blob.get(nh) {
                blobs_to_reparse
                    .entry(oid.clone())
                    .or_insert_with(|| (path.clone(), *lang));
            }
        }
    }
    if blobs_to_reparse.is_empty() {
        return Ok(());
    }

    let sync_repo = repo.to_sync();
    let to_parse: Vec<(String, String, &'static str)> = blobs_to_reparse
        .into_iter()
        .map(|(oid, (path, lang))| (oid, path, lang))
        .collect();
    let extra: Vec<Result<Vec<(String, String)>>> = to_parse
        .into_par_iter()
        .map_init(
            || sync_repo.to_thread_local(),
            |local_repo, (oid, path, lang)| {
                let bytes = if let Some(b) = dirty_blobs.get(&oid) {
                    b.clone()
                } else {
                    GitRepo::read_blob_from(local_repo, &oid)?
                };
                let parsed = parse_blob_thread_local_with_path(lang, &path, &bytes)?;
                Ok(parsed
                    .symbols
                    .into_iter()
                    .map(|s| (s.norm_hash, s.embed_text))
                    .collect())
            },
        )
        .collect();

    for item in extra {
        for (nh, txt) in item? {
            embed_texts.entry(nh).or_insert(txt);
        }
    }
    Ok(())
}

/// Ensure all requested `norm_hashes` have quantized vectors for a fast local embedder.
/// Vectors whose `norm_hash` only exists in dirty worktree blobs are kept in memory without writing to SQLite.
fn ensure_local_vectors(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    committed_norms: &HashSet<String>,
    mut in_mem_vecs: Vec<(String, QuantizedVec)>,
    embed_texts: &mut HashMap<String, String>,
) -> Result<FlatQuantizedVectors> {
    let mem_set: HashSet<String> = in_mem_vecs.iter().map(|(nh, _)| nh.clone()).collect();
    let cached_norms: Vec<String> = norm_to_blob
        .keys()
        .filter(|nh| !mem_set.contains(*nh))
        .cloned()
        .collect();

    let mut vectors = if cached_norms.is_empty() {
        FlatQuantizedVectors::with_capacity(embedder.dims(), in_mem_vecs.len())
    } else {
        store.get_quantized_vectors(&cached_norms, embedder.model_id(), Some(embedder.dims()))?
    };

    if !in_mem_vecs.is_empty() {
        in_mem_vecs.sort_by(|a, b| a.0.cmp(&b.0));
        let dims = in_mem_vecs[0].1.data.len();
        let persist: Vec<(String, QuantizedVec)> = in_mem_vecs
            .iter()
            .filter(|(nh, _)| committed_norms.contains(nh))
            .cloned()
            .collect();
        if !persist.is_empty() {
            store.put_quantized_vectors_batch(embedder.model_id(), dims, &persist)?;
        }
        for (nh, qv) in in_mem_vecs {
            vectors.insert_owned(nh, qv);
        }
    }

    let missing_norms: Vec<String> = norm_to_blob
        .keys()
        .filter(|nh| !vectors.contains_key(nh))
        .cloned()
        .collect();

    if !missing_norms.is_empty() {
        hydrate_missing_embed_texts(repo, &missing_norms, norm_to_blob, dirty_blobs, embed_texts)?;
        let mut new_qvecs: Vec<(String, QuantizedVec)> = missing_norms
            .into_par_iter()
            .map(|nh| {
                let txt = embed_texts.get(&nh).map(String::as_str).unwrap_or("");
                let qv = embedder.embed_text_quantized(txt)?;
                Ok((nh, qv))
            })
            .collect::<Result<Vec<_>>>()?;
        new_qvecs.sort_by(|a, b| a.0.cmp(&b.0));
        let dims = new_qvecs[0].1.data.len();
        let persist: Vec<(String, QuantizedVec)> = new_qvecs
            .iter()
            .filter(|(nh, _)| committed_norms.contains(nh))
            .cloned()
            .collect();
        if !persist.is_empty() {
            store.put_quantized_vectors_batch(embedder.model_id(), dims, &persist)?;
        }
        for (nh, qv) in new_qvecs {
            vectors.insert_owned(nh, qv);
        }
    }

    Ok(vectors)
}

/// Incrementally embed missing `norm_hashes` in chunks of 64, committing committed norms to SQLite
/// while keeping dirty-only worktree norms strictly in memory.
fn embed_missing_incrementally(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    missing_norms: &[String],
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    committed_norms: &HashSet<String>,
    embed_texts: &mut HashMap<String, String>,
    verbose: bool,
    mut collect_into: Option<&mut FlatQuantizedVectors>,
) -> Result<(usize, usize)> {
    if missing_norms.is_empty() {
        return Ok((0, embedder.dims()));
    }

    hydrate_missing_embed_texts(repo, missing_norms, norm_to_blob, dirty_blobs, embed_texts)?;

    let total = missing_norms.len();
    let show_progress = total > 128 && (verbose || std::io::stderr().is_terminal());
    let mut done = 0usize;
    let mut active_dims = embedder.configured_dims().unwrap_or(embedder.dims());

    for chunk in missing_norms.chunks(HTTP_BATCH_SIZE) {
        let texts: Vec<&str> = chunk
            .iter()
            .map(|nh| embed_texts.get(nh).map(String::as_str).unwrap_or(""))
            .collect();
        let embedded = embedder.embed_documents(&texts)?;
        if embedded.is_empty() {
            continue;
        }
        active_dims = embedded[0].len();
        let mut batch_qvecs: Vec<(String, QuantizedVec)> = Vec::with_capacity(chunk.len());
        let mut persist_qvecs: Vec<(String, QuantizedVec)> = Vec::with_capacity(chunk.len());
        for (nh, vec) in chunk.iter().zip(embedded.into_iter()) {
            let qv = quantize_f32_to_i8(&vec);
            if committed_norms.contains(nh) {
                persist_qvecs.push((nh.clone(), qv.clone()));
            }
            batch_qvecs.push((nh.clone(), qv));
        }

        if !persist_qvecs.is_empty() {
            store.put_quantized_vectors_batch(embedder.model_id(), active_dims, &persist_qvecs)?;
        }
        if let Some(ref mut out) = collect_into {
            for (nh, qv) in batch_qvecs {
                out.insert_owned(nh, qv);
            }
        }
        done += chunk.len();
        if show_progress {
            eprintln!("[lattice] embedded {done}/{total} symbols...");
        }
    }

    Ok((done, active_dims))
}

fn build_norm_to_blob_and_committed(
    tree_blobs: &[TreeBlob],
    symbols_by_oid: &HashMap<String, Vec<StoredSymbol>>,
    dirty_blobs: &HashMap<String, Vec<u8>>,
) -> (
    HashMap<String, (String, String, &'static str)>,
    HashSet<String>,
) {
    let mut norm_to_blob: HashMap<String, (String, String, &'static str)> = HashMap::new();
    let mut committed_norms: HashSet<String> = HashSet::new();
    for b in tree_blobs {
        let is_dirty = dirty_blobs.contains_key(&b.oid);
        if let Some(syms) = symbols_by_oid.get(&b.oid) {
            for s in syms {
                if !is_dirty {
                    committed_norms.insert(s.norm_hash.clone());
                }
                norm_to_blob
                    .entry(s.norm_hash.clone())
                    .or_insert_with(|| (b.oid.clone(), b.path.clone(), b.language));
            }
        }
    }
    (norm_to_blob, committed_norms)
}

/// Initialize `.lattice/`, update `<common_git_dir>/info/exclude`, eagerly warm `.lattice/index.db`,
/// and optionally install non-blocking background auto-index Git hooks.
pub fn run_init(
    repo: &GitRepo,
    embedder: &dyn Embedder,
    rev: &str,
    no_hooks: bool,
    verbose: bool,
) -> Result<InitReport> {
    let (db_path, exclude_updated) = repo.ensure_lattice_dir_with_status()?;
    let exclude_path = repo.common_git_dir().join("info").join("exclude");
    let mut store = Store::open(&db_path)?;
    let index = run_index(repo, &mut store, embedder, rev, verbose)?;

    let embedding_backend = embedder.backend_name().to_string();
    let install_tip = if embedding_backend == "DeterministicFeatureHasherEmbedder" {
        Some(
            "No local neural model installed and EMBEDDING_URL is unset. Run `lat model install bge-small` for local neural semantic search."
                .to_string(),
        )
    } else {
        None
    };

    let (hooks_installed, hooks) = if no_hooks {
        let skipped = ["post-commit", "post-checkout"]
            .into_iter()
            .map(|name| HookInstallResult {
                name: name.to_string(),
                path: repo.common_git_dir().join("hooks").join(name).display().to_string(),
                status: "skipped".to_string(),
            })
            .collect();
        (false, skipped)
    } else {
        (true, repo.install_auto_index_hooks()?)
    };

    Ok(InitReport {
        repo_root: repo.root_dir().display().to_string(),
        db_path: db_path.display().to_string(),
        exclude_path: exclude_path.display().to_string(),
        exclude_updated,
        embedding_backend,
        model_id: embedder.model_id().to_string(),
        install_tip,
        hooks_installed,
        hooks,
        index,
    })
}

/// Eagerly parse and embed all symbols in `<rev>` into `.lattice/index.db`.
pub fn run_index(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    rev: &str,
    verbose: bool,
) -> Result<IndexReport> {
    run_index_with_options(repo, store, embedder, Some(rev), false, true, verbose)
}

/// Eagerly parse and embed committed symbols into `.lattice/index.db`; when `worktree` is active,
/// dirty worktree files are parsed/embedded in memory without writing orphan dirty rows to SQLite.
pub fn run_index_with_options(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    rev: Option<&str>,
    worktree: bool,
    no_worktree: bool,
    verbose: bool,
) -> Result<IndexReport> {
    // When `rev` is omitted on `lat index`, keep indexing committed `HEAD` unless `--worktree` is explicitly requested.
    let use_worktree = !no_worktree && worktree;
    let snapshot = repo.resolve_snapshot(rev, use_worktree, !use_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let total_files = tree_blobs.len();
    let blob_refs: Vec<BlobRef> = tree_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let is_local = embedder.is_local_fast();
    let mut parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &snapshot.dirty_blobs,
        is_local.then_some(embedder),
        !is_local,
    )?;
    ensure_blob_edges_indexed(repo, store, &blob_refs, &snapshot.dirty_blobs)?;

    let total_symbols: usize = tree_blobs
        .iter()
        .filter_map(|b| parsed.symbols_by_oid.get(&b.oid))
        .map(Vec::len)
        .sum();
    let (norm_to_blob, committed_norms) = build_norm_to_blob_and_committed(
        tree_blobs,
        &parsed.symbols_by_oid,
        &snapshot.dirty_blobs,
    );
    let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();

    let (vectors_embedded, vectors_cached, dims) = if is_local {
        let vecs = ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
            &snapshot.dirty_blobs,
            &committed_norms,
            parsed.local_vecs,
            &mut parsed.embed_texts,
        )?;
        let count = vecs.len();
        let d = vecs.dims.max(embedder.dims());
        let _ = vecs.data.len();
        (count, all_norms.len().saturating_sub(count), d)
    } else {
        let active_dims = match embedder.configured_dims() {
            Some(d) => Some(d),
            None => {
                // Probe 1 short snippet so we check `symbol_vectors` with exact dims.
                let probe = embedder.embed_documents(&["fn probe() {}"])?;
                probe.first().map(Vec::len)
            }
        };
        let existing_keys =
            store.get_vector_key_set(&all_norms, embedder.model_id(), active_dims)?;
        let missing_norms: Vec<String> = all_norms
            .iter()
            .filter(|nh| !existing_keys.contains(*nh))
            .cloned()
            .collect();
        let vectors_cached = existing_keys.len();
        let (embedded, actual_dims) = embed_missing_incrementally(
            repo,
            store,
            embedder,
            &missing_norms,
            &norm_to_blob,
            &snapshot.dirty_blobs,
            &committed_norms,
            &mut parsed.embed_texts,
            verbose,
            None,
        )?;
        (embedded, vectors_cached, active_dims.unwrap_or(actual_dims))
    };

    store.checkpoint();

    Ok(IndexReport {
        rev: snapshot.label,
        model_id: embedder.model_id().to_string(),
        dims,
        total_files,
        total_symbols,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        vectors_embedded,
        vectors_cached,
        parse_errors: parsed.parse_errors,
    })
}

/// Execute a read-only SQL query against `.lattice/index.db` with `TEMP.rev_files`
/// populated from the resolved snapshot (`--rev` / `--worktree`).
pub fn run_raw_query(
    repo: &GitRepo,
    db_path: &Path,
    sql: &str,
    rev: &str,
) -> Result<RawQueryResult> {
    run_raw_query_with_options(repo, db_path, sql, Some(rev), false, true)
}

pub fn run_raw_query_with_options(
    repo: &GitRepo,
    db_path: &Path,
    sql: &str,
    rev: Option<&str>,
    worktree: bool,
    no_worktree: bool,
) -> Result<RawQueryResult> {
    let snapshot = repo.resolve_snapshot(rev, worktree, no_worktree)?;
    let rev_files: Vec<(String, String, &'static str)> = snapshot
        .blobs
        .into_iter()
        .map(|b| (b.path, b.oid, b.language))
        .collect();
    Store::execute_readonly_raw_sql(db_path, &rev_files, sql)
}

/// Semantically query symbols in `opts.rev` and return top-K matches plus 1-hop `imports` neighbors.
pub fn run_query(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    query: &str,
    opts: &QueryOptions,
) -> Result<QueryReport> {
    let query_hash = blake3::hash(query.as_bytes());
    let (q_dims, q_quant) = if let Some((dims, qv)) = store.get_query_vector(
        query_hash.as_bytes(),
        embedder.model_id(),
        embedder.configured_dims(),
    )? {
        (dims, qv)
    } else {
        let q_vec = embedder.embed_query(query)?;
        let dims = q_vec.len();
        let qv = quantize_f32_to_i8(&q_vec);
        store.put_query_vector(query_hash.as_bytes(), embedder.model_id(), dims, &qv)?;
        (dims, qv)
    };

    let rev_arg = if opts.explicit_rev || opts.rev != "HEAD" {
        Some(opts.rev.as_str())
    } else {
        None
    };
    let snapshot = repo.resolve_snapshot(rev_arg, opts.worktree, opts.no_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let total_files = tree_blobs.len();
    let blob_refs: Vec<BlobRef> = tree_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let is_local = embedder.is_local_fast();
    let lex_fallback = (!is_local).then(|| DeterministicFeatureHasherEmbedder::new(256));
    let fused_embedder: Option<&dyn Embedder> = if is_local {
        Some(embedder)
    } else {
        lex_fallback.as_ref().map(|e| e as &dyn Embedder)
    };

    let mut parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &snapshot.dirty_blobs,
        fused_embedder,
        !is_local && opts.full_index,
    )?;

    let mut total_symbols = 0usize;
    for b in tree_blobs {
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            total_symbols += syms.len();
        }
    }
    let (norm_to_blob, committed_norms) = build_norm_to_blob_and_committed(
        tree_blobs,
        &parsed.symbols_by_oid,
        &snapshot.dirty_blobs,
    );

    struct Candidate<'a> {
        score: f32,
        is_test: bool,
        blob: &'a TreeBlob,
        sym: &'a StoredSymbol,
    }

    let (retrieval_mode, mut candidates) = if is_local {
        let vectors = ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
            &snapshot.dirty_blobs,
            &committed_norms,
            parsed.local_vecs,
            &mut parsed.embed_texts,
        )?;
        let norm_scores: HashMap<&str, f32> = vectors
            .index
            .par_iter()
            .map(|(nh, &idx)| {
                let start = idx * vectors.dims;
                let vec_slice = &vectors.data[start..start + vectors.dims];
                let scale = vectors.scales[idx];
                (
                    nh.as_str(),
                    cosine_similarity_i8(&q_quant.data, q_quant.scale, vec_slice, scale),
                )
            })
            .collect();

        let mut cands = Vec::with_capacity(total_symbols);
        for b in tree_blobs {
            if !matches_path_prefix(&b.path, opts.path.as_deref()) {
                continue;
            }
            let path_test = is_test_path(&b.path);
            if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                for s in syms {
                    if !matches_kind_filter(&s.kind, opts.kind.as_deref()) {
                        continue;
                    }
                    let sym_is_test = s.is_test || path_test;
                    if opts.no_tests && sym_is_test {
                        continue;
                    }
                    let raw = norm_scores.get(s.norm_hash.as_str()).copied().unwrap_or(0.0);
                    let score = adjust_test_score(raw, sym_is_test, opts.include_tests);
                    cands.push(Candidate {
                        score,
                        is_test: sym_is_test,
                        blob: b,
                        sym: s,
                    });
                }
            }
        }
        ("lexical".to_string(), cands)
    } else {
        let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();
        let existing_keys =
            store.get_vector_key_set(&all_norms, embedder.model_id(), Some(q_dims))?;
        let missing_norms: Vec<String> = all_norms
            .iter()
            .filter(|nh| !existing_keys.contains(*nh))
            .cloned()
            .collect();

        if missing_norms.len() <= TWO_STAGE_CANDIDATE_LIMIT || opts.full_index {
            let existing_list: Vec<String> = existing_keys.into_iter().collect();
            let mut vectors =
                store.get_quantized_vectors(&existing_list, embedder.model_id(), Some(q_dims))?;
            if !missing_norms.is_empty() {
                embed_missing_incrementally(
                    repo,
                    store,
                    embedder,
                    &missing_norms,
                    &norm_to_blob,
                    &snapshot.dirty_blobs,
                    &committed_norms,
                    &mut parsed.embed_texts,
                    opts.verbose,
                    Some(&mut vectors),
                )?;
            }

            let norm_scores: HashMap<&str, f32> = vectors
                .index
                .par_iter()
                .map(|(nh, &idx)| {
                    let start = idx * vectors.dims;
                    let vec_slice = &vectors.data[start..start + vectors.dims];
                    let scale = vectors.scales[idx];
                    (
                        nh.as_str(),
                        cosine_similarity_i8(&q_quant.data, q_quant.scale, vec_slice, scale),
                    )
                })
                .collect();

            let mut cands = Vec::with_capacity(total_symbols);
            for b in tree_blobs {
                if !matches_path_prefix(&b.path, opts.path.as_deref()) {
                    continue;
                }
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
                        if !matches_kind_filter(&s.kind, opts.kind.as_deref()) {
                            continue;
                        }
                        let sym_is_test = s.is_test || path_test;
                        if opts.no_tests && sym_is_test {
                            continue;
                        }
                        let raw = norm_scores.get(s.norm_hash.as_str()).copied().unwrap_or(0.0);
                        let score = adjust_test_score(raw, sym_is_test, opts.include_tests);
                        cands.push(Candidate {
                            score,
                            is_test: sym_is_test,
                            blob: b,
                            sym: s,
                        });
                    }
                }
            }
            ("exact_neural".to_string(), cands)
        } else {
            // Stage 1: Fast local lexical pre-filter using `det-fhash-v2-256` -> top 256 distinct norms.
            let lex = lex_fallback.as_ref().unwrap();
            let lex_q = quantize_f32_to_i8(&lex.embed_query(query)?);
            let lex_vectors = ensure_local_vectors(
                repo,
                store,
                lex,
                &norm_to_blob,
                &snapshot.dirty_blobs,
                &committed_norms,
                parsed.local_vecs,
                &mut parsed.embed_texts,
            )?;

            let mut norm_best: Vec<(&str, f32)> = lex_vectors
                .index
                .par_iter()
                .map(|(nh, &idx)| {
                    let start = idx * lex_vectors.dims;
                    let vec_slice = &lex_vectors.data[start..start + lex_vectors.dims];
                    let scale = lex_vectors.scales[idx];
                    (
                        nh.as_str(),
                        cosine_similarity_i8(&lex_q.data, lex_q.scale, vec_slice, scale),
                    )
                })
                .collect();

            // Weight down test-only norms in Stage 1 so production symbols enter the 256-candidate pool.
            let mut norm_eligible: HashSet<&str> = HashSet::new();
            let mut norm_is_prod: HashSet<&str> = HashSet::new();
            for b in tree_blobs {
                if !matches_path_prefix(&b.path, opts.path.as_deref()) {
                    continue;
                }
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
                        if !matches_kind_filter(&s.kind, opts.kind.as_deref()) {
                            continue;
                        }
                        norm_eligible.insert(s.norm_hash.as_str());
                        if !(s.is_test || path_test) {
                            norm_is_prod.insert(s.norm_hash.as_str());
                        }
                    }
                }
            }
            norm_best.retain(|(nh, _)| norm_eligible.contains(nh));
            if opts.no_tests {
                norm_best.retain(|(nh, _)| norm_is_prod.contains(nh));
            } else if !opts.include_tests {
                for (nh, sc) in &mut norm_best {
                    if !norm_is_prod.contains(nh) {
                        *sc = adjust_test_score(*sc, true, false);
                    }
                }
            }

            let cand_k = TWO_STAGE_CANDIDATE_LIMIT.min(norm_best.len());
            if cand_k > 0 && cand_k < norm_best.len() {
                norm_best.select_nth_unstable_by(cand_k - 1, |a, b| b.1.total_cmp(&a.1));
                norm_best.truncate(cand_k);
            }
            let cand_norms: Vec<String> =
                norm_best.iter().map(|(nh, _)| (*nh).to_string()).collect();

            // Stage 2: Embed only missing candidates (<= 256 -> <= 4 HTTP batches) and rerank.
            let cand_existing: Vec<String> = cand_norms
                .iter()
                .filter(|nh| existing_keys.contains(*nh))
                .cloned()
                .collect();
            let cand_missing: Vec<String> = cand_norms
                .iter()
                .filter(|nh| !existing_keys.contains(*nh))
                .cloned()
                .collect();

            let mut neural_vecs =
                store.get_quantized_vectors(&cand_existing, embedder.model_id(), Some(q_dims))?;
            if !cand_missing.is_empty() {
                embed_missing_incrementally(
                    repo,
                    store,
                    embedder,
                    &cand_missing,
                    &norm_to_blob,
                    &snapshot.dirty_blobs,
                    &committed_norms,
                    &mut parsed.embed_texts,
                    opts.verbose,
                    Some(&mut neural_vecs),
                )?;
            }

            let cand_set: HashSet<&str> = cand_norms.iter().map(String::as_str).collect();
            let mut cands = Vec::new();
            for b in tree_blobs {
                if !matches_path_prefix(&b.path, opts.path.as_deref()) {
                    continue;
                }
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
                        if !matches_kind_filter(&s.kind, opts.kind.as_deref()) {
                            continue;
                        }
                        if !cand_set.contains(s.norm_hash.as_str()) {
                            continue;
                        }
                        let sym_is_test = s.is_test || path_test;
                        if opts.no_tests && sym_is_test {
                            continue;
                        }
                        let raw = match neural_vecs.get(&s.norm_hash) {
                            Some((sc, vec_slice)) => {
                                cosine_similarity_i8(&q_quant.data, q_quant.scale, vec_slice, sc)
                            }
                            None => 0.0,
                        };
                        let score = adjust_test_score(raw, sym_is_test, opts.include_tests);
                        cands.push(Candidate {
                            score,
                            is_test: sym_is_test,
                            blob: b,
                            sym: s,
                        });
                    }
                }
            }
            ("two_stage_neural".to_string(), cands)
        }
    };

    store.checkpoint();

    let k = opts.top_k.min(candidates.len());
    if k > 0 && k < candidates.len() {
        candidates.select_nth_unstable_by(k - 1, |a, b| b.score.total_cmp(&a.score));
        candidates.truncate(k);
    }
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.blob.path.cmp(&b.blob.path))
            .then_with(|| a.sym.start_line.cmp(&b.sym.start_line))
    });
    candidates.truncate(k);

    let hit_oids: Vec<String> = candidates.iter().map(|c| c.blob.oid.clone()).collect();
    let mut imports_by_oid = store.get_imports_for_blobs(&hit_oids)?;
    for (oid, imps) in parsed.ephemeral_imports {
        imports_by_oid.entry(oid).or_insert(imps);
    }
    let path_index = build_module_path_index(tree_blobs);

    let mut blob_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let mut tokens_used = 0usize;
    let max_tokens = if opts.max_tokens == 0 {
        4000
    } else {
        opts.max_tokens
    };

    let mut results = Vec::with_capacity(candidates.len());
    for (idx, c) in candidates.into_iter().enumerate() {
        let imports = imports_by_oid
            .get(&c.blob.oid)
            .cloned()
            .unwrap_or_default();
        let neighbor_files = resolve_neighbor_files(&c.blob.path, &imports, &path_index);
        let source = if opts.include_source {
            extract_source_with_budget(
                repo,
                &snapshot.dirty_blobs,
                &mut blob_cache,
                &c.blob.oid,
                c.sym.start_line,
                c.sym.end_line,
                &mut tokens_used,
                max_tokens,
            )
        } else {
            None
        };
        results.push(QueryHit {
            rank: idx + 1,
            score: c.score,
            path: c.blob.path.clone(),
            symbol_name: c.sym.symbol_name.clone(),
            kind: c.sym.kind.clone(),
            start_line: c.sym.start_line,
            end_line: c.sym.end_line,
            norm_hash: c.sym.norm_hash.clone(),
            is_test: c.is_test,
            imports,
            neighbor_files,
            source,
        });
    }

    Ok(QueryReport {
        query: query.to_string(),
        rev: snapshot.label,
        model_id: embedder.model_id().to_string(),
        retrieval_mode,
        total_files,
        total_symbols,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        parse_errors: parsed.parse_errors,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        results,
    })
}

/// Compute AST-level semantic drift between two revisions `<revA>..<revB>` using
/// global bipartite matching across deleted and added symbols.
pub fn run_drift(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    rev_range: &str,
) -> Result<DriftReport> {
    run_drift_with_options(repo, store, embedder, Some(rev_range), false, true)
}

/// Compute AST-level semantic drift with optional revision range and `--worktree` support.
/// When `rev_range` is `None`: uses `HEAD..WORKTREE` when dirty (unless `no_worktree`), else `HEAD~1..HEAD`.
pub fn run_drift_with_options(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    rev_range: Option<&str>,
    worktree: bool,
    no_worktree: bool,
) -> Result<DriftReport> {
    let (rev_a, rev_b) = match rev_range {
        None => {
            if !no_worktree && (worktree || repo.has_dirty_worktree()?) {
                ("HEAD".to_string(), "WORKTREE".to_string())
            } else {
                ("HEAD~1".to_string(), "HEAD".to_string())
            }
        }
        Some(spec) => {
            if !no_worktree && worktree && !spec.contains("..") {
                (spec.to_string(), "WORKTREE".to_string())
            } else {
                GitRepo::parse_rev_range(spec)
            }
        }
    };

    let mut dirty_blobs: HashMap<String, Vec<u8>> = HashMap::new();
    let changes = if !no_worktree && rev_b.eq_ignore_ascii_case("WORKTREE") {
        let base_blobs = repo.list_source_blobs(&rev_a)?;
        let snapshot = repo.resolve_snapshot(Some("HEAD"), true, false)?;
        dirty_blobs = snapshot.dirty_blobs;

        let mut old_map: HashMap<String, TreeBlob> = HashMap::with_capacity(base_blobs.len());
        for b in base_blobs {
            old_map.insert(b.path.clone(), b);
        }
        let mut new_map: HashMap<String, TreeBlob> = HashMap::with_capacity(snapshot.blobs.len());
        for b in snapshot.blobs {
            new_map.insert(b.path.clone(), b);
        }

        let mut all_paths: Vec<String> = old_map
            .keys()
            .chain(new_map.keys())
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        all_paths.sort();

        let mut diff_changes = Vec::new();
        for p in all_paths {
            match (old_map.get(&p), new_map.get(&p)) {
                (Some(old_b), Some(new_b)) => {
                    if old_b.oid != new_b.oid {
                        diff_changes.push(SourceChange::Modified {
                            path: p,
                            old_oid: old_b.oid.clone(),
                            new_oid: new_b.oid.clone(),
                        });
                    }
                }
                (None, Some(new_b)) => diff_changes.push(SourceChange::Added {
                    path: p,
                    new_oid: new_b.oid.clone(),
                }),
                (Some(old_b), None) => diff_changes.push(SourceChange::Deleted {
                    path: p,
                    old_oid: old_b.oid.clone(),
                }),
                (None, None) => {}
            }
        }
        diff_changes
    } else {
        repo.diff_revs(&rev_a, &rev_b)?
    };
    let files_changed = changes.len();

    let mut blob_refs = Vec::new();
    for ch in &changes {
        match ch {
            SourceChange::Added { path, new_oid } => {
                if let Some(lang) = GitRepo::language_for_path(path) {
                    blob_refs.push(BlobRef {
                        oid: new_oid.clone(),
                        path: path.clone(),
                        language: lang,
                    });
                }
            }
            SourceChange::Deleted { path, old_oid } => {
                if let Some(lang) = GitRepo::language_for_path(path) {
                    blob_refs.push(BlobRef {
                        oid: old_oid.clone(),
                        path: path.clone(),
                        language: lang,
                    });
                }
            }
            SourceChange::Modified {
                path,
                old_oid,
                new_oid,
            } => {
                if let Some(lang) = GitRepo::language_for_path(path) {
                    blob_refs.push(BlobRef {
                        oid: old_oid.clone(),
                        path: path.clone(),
                        language: lang,
                    });
                    blob_refs.push(BlobRef {
                        oid: new_oid.clone(),
                        path: path.clone(),
                        language: lang,
                    });
                }
            }
            SourceChange::Renamed {
                old_path,
                new_path,
                old_oid,
                new_oid,
            } => {
                if let Some(lang) = GitRepo::language_for_path(old_path) {
                    blob_refs.push(BlobRef {
                        oid: old_oid.clone(),
                        path: old_path.clone(),
                        language: lang,
                    });
                }
                if let Some(lang) = GitRepo::language_for_path(new_path) {
                    blob_refs.push(BlobRef {
                        oid: new_oid.clone(),
                        path: new_path.clone(),
                        language: lang,
                    });
                }
            }
        }
    }

    let is_local = embedder.is_local_fast();
    let mut parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &dirty_blobs,
        is_local.then_some(embedder),
        !is_local,
    )?;
    ensure_blob_edges_indexed(repo, store, &blob_refs, &dirty_blobs)?;

    let mut old_syms: Vec<SymOcc> = Vec::new();
    let mut new_syms: Vec<SymOcc> = Vec::new();
    let mut renamed_paths: HashMap<String, String> = HashMap::new();

    for ch in &changes {
        match ch {
            SourceChange::Added { path, new_oid } => {
                if let Some(syms) = parsed.symbols_by_oid.get(new_oid) {
                    for s in syms {
                        new_syms.push(SymOcc {
                            path: path.clone(),
                            oid: new_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
            }
            SourceChange::Deleted { path, old_oid } => {
                if let Some(syms) = parsed.symbols_by_oid.get(old_oid) {
                    for s in syms {
                        old_syms.push(SymOcc {
                            path: path.clone(),
                            oid: old_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
            }
            SourceChange::Modified {
                path,
                old_oid,
                new_oid,
            } => {
                if let Some(syms) = parsed.symbols_by_oid.get(old_oid) {
                    for s in syms {
                        old_syms.push(SymOcc {
                            path: path.clone(),
                            oid: old_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
                if let Some(syms) = parsed.symbols_by_oid.get(new_oid) {
                    for s in syms {
                        new_syms.push(SymOcc {
                            path: path.clone(),
                            oid: new_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
            }
            SourceChange::Renamed {
                old_path,
                new_path,
                old_oid,
                new_oid,
            } => {
                renamed_paths.insert(old_path.clone(), new_path.clone());
                if let Some(syms) = parsed.symbols_by_oid.get(old_oid) {
                    for s in syms {
                        old_syms.push(SymOcc {
                            path: old_path.clone(),
                            oid: old_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
                if let Some(syms) = parsed.symbols_by_oid.get(new_oid) {
                    for s in syms {
                        new_syms.push(SymOcc {
                            path: new_path.clone(),
                            oid: new_oid.clone(),
                            sym: s.clone(),
                        });
                    }
                }
            }
        }
    }

    let mut norm_to_blob: HashMap<String, (String, String, &'static str)> = HashMap::new();
    let mut committed_norms: HashSet<String> = HashSet::new();
    for occ in old_syms.iter().chain(new_syms.iter()) {
        if !dirty_blobs.contains_key(&occ.oid) {
            committed_norms.insert(occ.sym.norm_hash.clone());
        }
        if let Some(lang) = GitRepo::language_for_path(&occ.path) {
            norm_to_blob
                .entry(occ.sym.norm_hash.clone())
                .or_insert_with(|| (occ.oid.clone(), occ.path.clone(), lang));
        }
    }

    let vectors = if is_local {
        ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
            &dirty_blobs,
            &committed_norms,
            parsed.local_vecs,
            &mut parsed.embed_texts,
        )?
    } else {
        let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();
        let mut vecs = store.get_quantized_vectors(
            &all_norms,
            embedder.model_id(),
            embedder.configured_dims(),
        )?;
        let missing: Vec<String> = all_norms
            .into_iter()
            .filter(|nh| !vecs.contains_key(nh))
            .collect();
        if !missing.is_empty() {
            embed_missing_incrementally(
                repo,
                store,
                embedder,
                &missing,
                &norm_to_blob,
                &dirty_blobs,
                &committed_norms,
                &mut parsed.embed_texts,
                false,
                Some(&mut vecs),
            )?;
        }
        vecs
    };

    store.checkpoint();

    let mut blob_cache: HashMap<String, Vec<u8>> = dirty_blobs;
    let mut old_matched = vec![false; old_syms.len()];
    let mut new_matched = vec![false; new_syms.len()];

    let mut unchanged_symbols = 0usize;
    let mut formatting_only_symbols = 0usize;
    let mut moved_symbols = 0usize;
    let mut entries: Vec<DriftEntry> = Vec::new();

    // Step 0: Eliminate unchanged same-file symbols (identical path, symbol_name, kind, raw_hash).
    let mut new_by_same_key: HashMap<(&str, &str, &str), Vec<usize>> = HashMap::new();
    for (ni, n) in new_syms.iter().enumerate() {
        new_by_same_key
            .entry((&n.path, &n.sym.symbol_name, &n.sym.kind))
            .or_default()
            .push(ni);
    }
    for (oi, o) in old_syms.iter().enumerate() {
        let Some(cands) =
            new_by_same_key.get(&(o.path.as_str(), o.sym.symbol_name.as_str(), o.sym.kind.as_str()))
        else {
            continue;
        };
        if let Some(ni) = cands
            .iter()
            .copied()
            .filter(|&ni| !new_matched[ni] && new_syms[ni].sym.raw_hash == o.sym.raw_hash)
            .min_by_key(|&ni| o.sym.start_line.abs_diff(new_syms[ni].sym.start_line))
        {
            old_matched[oi] = true;
            new_matched[ni] = true;
            unchanged_symbols += 1;
        }
    }

    // Pass 1: Global exact structural matching by `norm_hash`.
    let mut new_by_norm: HashMap<&str, Vec<usize>> = HashMap::new();
    for (ni, n) in new_syms.iter().enumerate() {
        if !new_matched[ni] {
            new_by_norm
                .entry(n.sym.norm_hash.as_str())
                .or_default()
                .push(ni);
        }
    }

    // Pass 1a: Same-file formatting-only by norm_hash.
    for (oi, o) in old_syms.iter().enumerate() {
        if old_matched[oi] {
            continue;
        }
        let Some(cands) = new_by_norm.get(o.sym.norm_hash.as_str()) else {
            continue;
        };
        let best_ni = cands
            .iter()
            .copied()
            .filter(|&ni| !new_matched[ni] && new_syms[ni].path == o.path)
            .min_by_key(|&ni| {
                let n = &new_syms[ni];
                (
                    usize::from(n.sym.symbol_name != o.sym.symbol_name),
                    usize::from(n.sym.kind != o.sym.kind),
                    o.sym.start_line.abs_diff(n.sym.start_line),
                )
            });
        if let Some(ni) = best_ni {
            old_matched[oi] = true;
            new_matched[ni] = true;
            formatting_only_symbols += 1;
            let n = &new_syms[ni];
            let (lines_added, lines_removed) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            entries.push(DriftEntry {
                symbol_name: n.sym.symbol_name.clone(),
                kind: n.sym.kind.clone(),
                status: DriftStatus::FormattingOnly,
                path: n.path.clone(),
                old_path: None,
                old_start_line: Some(o.sym.start_line),
                old_end_line: Some(o.sym.end_line),
                new_start_line: Some(n.sym.start_line),
                new_end_line: Some(n.sym.end_line),
                semantic_drift: 0.0,
                lines_added,
                lines_removed,
                old_norm_hash: Some(o.sym.norm_hash.clone()),
                new_norm_hash: Some(n.sym.norm_hash.clone()),
            });
        }
    }

    // Pass 1b: Global cross-file exact move by norm_hash (independent of symbol_name collisions!).
    for (oi, o) in old_syms.iter().enumerate() {
        if old_matched[oi] {
            continue;
        }
        let Some(cands) = new_by_norm.get(o.sym.norm_hash.as_str()) else {
            continue;
        };
        let best_ni = cands
            .iter()
            .copied()
            .filter(|&ni| !new_matched[ni])
            .min_by_key(|&ni| {
                let n = &new_syms[ni];
                (
                    usize::from(n.sym.symbol_name != o.sym.symbol_name),
                    usize::from(n.sym.kind != o.sym.kind),
                    o.sym.start_line.abs_diff(n.sym.start_line),
                )
            });
        if let Some(ni) = best_ni {
            old_matched[oi] = true;
            new_matched[ni] = true;
            moved_symbols += 1;
            let n = &new_syms[ni];
            let (lines_added, lines_removed) = if o.sym.raw_hash == n.sym.raw_hash {
                (0, 0)
            } else {
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?
            };
            entries.push(DriftEntry {
                symbol_name: n.sym.symbol_name.clone(),
                kind: n.sym.kind.clone(),
                status: DriftStatus::Moved,
                path: n.path.clone(),
                old_path: Some(o.path.clone()),
                old_start_line: Some(o.sym.start_line),
                old_end_line: Some(o.sym.end_line),
                new_start_line: Some(n.sym.start_line),
                new_end_line: Some(n.sym.end_line),
                semantic_drift: 0.0,
                lines_added,
                lines_removed,
                old_norm_hash: Some(o.sym.norm_hash.clone()),
                new_norm_hash: Some(n.sym.norm_hash.clone()),
            });
        }
    }

    // Pass 2a: Remaining same-file (or git-renamed) symbols matched by `(kind, symbol_name)`.
    let mut new_by_target_key: HashMap<(&str, &str, &str), Vec<usize>> = HashMap::new();
    for (ni, n) in new_syms.iter().enumerate() {
        if !new_matched[ni] {
            new_by_target_key
                .entry((&n.path, &n.sym.kind, &n.sym.symbol_name))
                .or_default()
                .push(ni);
        }
    }
    for (oi, o) in old_syms.iter().enumerate() {
        if old_matched[oi] {
            continue;
        }
        let target_path = renamed_paths
            .get(&o.path)
            .map(String::as_str)
            .unwrap_or(o.path.as_str());
        let Some(cands) =
            new_by_target_key.get(&(target_path, o.sym.kind.as_str(), o.sym.symbol_name.as_str()))
        else {
            continue;
        };
        let best_ni = cands
            .iter()
            .copied()
            .filter(|&ni| !new_matched[ni])
            .min_by_key(|&ni| o.sym.start_line.abs_diff(new_syms[ni].sym.start_line));
        if let Some(ni) = best_ni {
            old_matched[oi] = true;
            new_matched[ni] = true;
            let n = &new_syms[ni];
            let moved = o.path != n.path;
            if moved {
                moved_symbols += 1;
            }
            let drift = vector_drift(&vectors, &o.sym.norm_hash, &n.sym.norm_hash);
            let (lines_added, lines_removed) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            entries.push(DriftEntry {
                symbol_name: n.sym.symbol_name.clone(),
                kind: n.sym.kind.clone(),
                status: if moved {
                    DriftStatus::MovedAndModified
                } else {
                    DriftStatus::Modified
                },
                path: n.path.clone(),
                old_path: moved.then(|| o.path.clone()),
                old_start_line: Some(o.sym.start_line),
                old_end_line: Some(o.sym.end_line),
                new_start_line: Some(n.sym.start_line),
                new_end_line: Some(n.sym.end_line),
                semantic_drift: drift,
                lines_added,
                lines_removed,
                old_norm_hash: Some(o.sym.norm_hash.clone()),
                new_norm_hash: Some(n.sym.norm_hash.clone()),
            });
        }
    }

    // Pass 2b: Global bipartite greedy maximum cosine similarity matching across files (`sim >= 0.75`).
    let unmatched_old: Vec<usize> = (0..old_syms.len()).filter(|&i| !old_matched[i]).collect();
    let unmatched_new: Vec<usize> = (0..new_syms.len()).filter(|&i| !new_matched[i]).collect();

    if !unmatched_old.is_empty() && !unmatched_new.is_empty() {
        let large_refactor = unmatched_old.len() * unmatched_new.len() > 200_000;
        let mut new_by_kind: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut new_by_kind_name: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
        for &ni in &unmatched_new {
            let n = &new_syms[ni];
            new_by_kind.entry(&n.sym.kind).or_default().push(ni);
            new_by_kind_name
                .entry((&n.sym.kind, &n.sym.symbol_name))
                .or_default()
                .push(ni);
        }

        let mut pair_scores: Vec<(f32, bool, usize, usize)> = Vec::new();
        for &oi in &unmatched_old {
            let o = &old_syms[oi];
            let cands = if large_refactor {
                new_by_kind_name.get(&(o.sym.kind.as_str(), o.sym.symbol_name.as_str()))
            } else {
                new_by_kind.get(o.sym.kind.as_str())
            };
            let Some(cands) = cands else {
                continue;
            };
            for &ni in cands {
                let n = &new_syms[ni];
                let sim = vector_similarity(&vectors, &o.sym.norm_hash, &n.sym.norm_hash);
                if sim >= CROSS_FILE_MOVE_EDIT_THRESHOLD {
                    pair_scores.push((sim, o.sym.symbol_name == n.sym.symbol_name, oi, ni));
                }
            }
        }

        pair_scores.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        for (sim, _, oi, ni) in pair_scores {
            if old_matched[oi] || new_matched[ni] {
                continue;
            }
            old_matched[oi] = true;
            new_matched[ni] = true;
            let o = &old_syms[oi];
            let n = &new_syms[ni];
            let moved = o.path != n.path;
            if moved {
                moved_symbols += 1;
            }
            let (lines_added, lines_removed) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            entries.push(DriftEntry {
                symbol_name: n.sym.symbol_name.clone(),
                kind: n.sym.kind.clone(),
                status: if moved {
                    DriftStatus::MovedAndModified
                } else {
                    DriftStatus::Modified
                },
                path: n.path.clone(),
                old_path: moved.then(|| o.path.clone()),
                old_start_line: Some(o.sym.start_line),
                old_end_line: Some(o.sym.end_line),
                new_start_line: Some(n.sym.start_line),
                new_end_line: Some(n.sym.end_line),
                semantic_drift: (1.0 - sim).clamp(0.0, 2.0),
                lines_added,
                lines_removed,
                old_norm_hash: Some(o.sym.norm_hash.clone()),
                new_norm_hash: Some(n.sym.norm_hash.clone()),
            });
        }
    }

    // Pass 3: Remaining unmatched symbols are Added or Removed.
    for (ni, n) in new_syms.iter().enumerate() {
        if new_matched[ni] {
            continue;
        }
        let span = n.sym.end_line.saturating_sub(n.sym.start_line) + 1;
        entries.push(DriftEntry {
            symbol_name: n.sym.symbol_name.clone(),
            kind: n.sym.kind.clone(),
            status: DriftStatus::Added,
            path: n.path.clone(),
            old_path: None,
            old_start_line: None,
            old_end_line: None,
            new_start_line: Some(n.sym.start_line),
            new_end_line: Some(n.sym.end_line),
            semantic_drift: 1.0,
            lines_added: span,
            lines_removed: 0,
            old_norm_hash: None,
            new_norm_hash: Some(n.sym.norm_hash.clone()),
        });
    }

    for (oi, o) in old_syms.iter().enumerate() {
        if old_matched[oi] {
            continue;
        }
        let span = o.sym.end_line.saturating_sub(o.sym.start_line) + 1;
        entries.push(DriftEntry {
            symbol_name: o.sym.symbol_name.clone(),
            kind: o.sym.kind.clone(),
            status: DriftStatus::Removed,
            path: o.path.clone(),
            old_path: Some(o.path.clone()),
            old_start_line: Some(o.sym.start_line),
            old_end_line: Some(o.sym.end_line),
            new_start_line: None,
            new_end_line: None,
            semantic_drift: 1.0,
            lines_added: 0,
            lines_removed: span,
            old_norm_hash: Some(o.sym.norm_hash.clone()),
            new_norm_hash: None,
        });
    }

    entries.sort_by(|a, b| {
        b.semantic_drift
            .total_cmp(&a.semantic_drift)
            .then_with(|| (b.lines_added + b.lines_removed).cmp(&(a.lines_added + a.lines_removed)))
            .then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });

    Ok(DriftReport {
        rev_a,
        rev_b,
        model_id: embedder.model_id().to_string(),
        files_changed,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        parse_errors: parsed.parse_errors,
        unchanged_symbols,
        formatting_only_symbols,
        moved_symbols,
        entries,
    })
}

#[inline]
fn vector_similarity(vectors: &FlatQuantizedVectors, old_norm: &str, new_norm: &str) -> f32 {
    if old_norm == new_norm {
        return 1.0;
    }
    match (vectors.get(old_norm), vectors.get(new_norm)) {
        (Some((sa, va)), Some((sb, vb))) => cosine_similarity_i8(va, sa, vb, sb),
        _ => 0.0,
    }
}

#[inline]
fn vector_drift(vectors: &FlatQuantizedVectors, old_norm: &str, new_norm: &str) -> f32 {
    (1.0 - vector_similarity(vectors, old_norm, new_norm)).clamp(0.0, 2.0)
}

fn compute_symbol_line_delta(
    repo: &GitRepo,
    blob_cache: &mut HashMap<String, Vec<u8>>,
    old_oid: &str,
    old_sym: &StoredSymbol,
    new_oid: &str,
    new_sym: &StoredSymbol,
) -> Result<(usize, usize)> {
    if !blob_cache.contains_key(old_oid) {
        blob_cache.insert(old_oid.to_string(), repo.read_blob(old_oid)?);
    }
    if !blob_cache.contains_key(new_oid) {
        blob_cache.insert(new_oid.to_string(), repo.read_blob(new_oid)?);
    }
    let old_lines = extract_line_hashes(
        blob_cache.get(old_oid).map(Vec::as_slice).unwrap_or(&[]),
        old_sym.start_line,
        old_sym.end_line,
    );
    let new_lines = extract_line_hashes(
        blob_cache.get(new_oid).map(Vec::as_slice).unwrap_or(&[]),
        new_sym.start_line,
        new_sym.end_line,
    );
    Ok(lcs_line_delta(&old_lines, &new_lines))
}

fn extract_line_hashes(bytes: &[u8], start_line: usize, end_line: usize) -> Vec<[u8; 32]> {
    let text = String::from_utf8_lossy(bytes);
    let start_idx = start_line.saturating_sub(1);
    let end_idx = end_line;
    text.lines()
        .enumerate()
        .filter(|(i, _)| *i >= start_idx && *i < end_idx)
        .map(|(_, line)| *blake3::hash(line.as_bytes()).as_bytes())
        .collect()
}

fn lcs_line_delta(old_lines: &[[u8; 32]], new_lines: &[[u8; 32]]) -> (usize, usize) {
    let m = old_lines.len();
    let n = new_lines.len();
    if m == 0 {
        return (n, 0);
    }
    if n == 0 {
        return (0, m);
    }

    if m * n <= 160_000 {
        let mut dp = vec![0usize; (m + 1) * (n + 1)];
        let stride = n + 1;
        for i in 1..=m {
            for j in 1..=n {
                if old_lines[i - 1] == new_lines[j - 1] {
                    dp[i * stride + j] = dp[(i - 1) * stride + (j - 1)] + 1;
                } else {
                    let up = dp[(i - 1) * stride + j];
                    let left = dp[i * stride + (j - 1)];
                    dp[i * stride + j] = up.max(left);
                }
            }
        }
        let lcs = dp[m * stride + n];
        return (n - lcs, m - lcs);
    }

    let mut counts: HashMap<[u8; 32], usize> = HashMap::new();
    for h in old_lines {
        *counts.entry(*h).or_insert(0) += 1;
    }
    let mut common = 0usize;
    for h in new_lines {
        if let Some(c) = counts.get_mut(h) {
            if *c > 0 {
                *c -= 1;
                common += 1;
            }
        }
    }
    (n - common, m - common)
}

const KNOWN_EXTS: &[&str] = &[
    ".rs", ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".go",
    ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".java", ".cs", ".kt", ".kts",
    ".swift", ".scala", ".sc", ".php", ".phtml", ".dart", ".rb", ".rake", ".sh", ".bash", ".zsh",
    ".sql", ".proto", ".graphql", ".gql", ".tf", ".tfvars", ".hcl", ".yaml", ".yml", ".tpl",
    ".json", ".jsonc", ".toml", ".dockerfile", ".md", ".mdx", ".markdown",
];

fn strip_known_ext(path: &str) -> &str {
    for ext in KNOWN_EXTS {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path
}

fn normalize_rel_path(base_dir: &str, rel: &str) -> String {
    let mut parts: Vec<&str> = if rel.starts_with('/') {
        Vec::new()
    } else if base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').filter(|s| !s.is_empty()).collect()
    };
    for seg in rel.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn build_module_path_index(blobs: &[TreeBlob]) -> HashMap<String, Vec<String>> {
    let mut index: HashMap<String, Vec<String>> = HashMap::new();
    for b in blobs {
        let p = &b.path;
        index.entry(p.clone()).or_default().push(p.clone());

        let stem = strip_known_ext(p);
        index.entry(stem.to_string()).or_default().push(p.clone());

        let dotted = stem.replace('/', ".");
        let coloned = stem.replace('/', "::");

        for key in [dotted.as_str(), coloned.as_str()] {
            index.entry(key.to_string()).or_default().push(p.clone());
        }
        if let Some(stripped) = stem.strip_prefix("src/") {
            index
                .entry(stripped.replace('/', "::"))
                .or_default()
                .push(p.clone());
            index
                .entry(format!("crate::{}", stripped.replace('/', "::")))
                .or_default()
                .push(p.clone());
            index
                .entry(stripped.replace('/', "."))
                .or_default()
                .push(p.clone());
        }
        if let Some((dir, file_name)) = p.rsplit_once('/') {
            let file_stem = strip_known_ext(file_name);
            if matches!(file_stem, "mod" | "__init__" | "index" | "main") {
                index.entry(dir.to_string()).or_default().push(p.clone());
            }
        }
        if let Some(file_stem) = stem.rsplit('/').next() {
            if file_stem != "mod"
                && file_stem != "lib"
                && file_stem != "main"
                && file_stem != "__init__"
                && file_stem != "index"
            {
                index
                    .entry(file_stem.to_string())
                    .or_default()
                    .push(p.clone());
            }
        }
    }
    index
}

fn insert_path_matches(
    key: &str,
    source_path: &str,
    path_index: &HashMap<String, Vec<String>>,
    neighbors: &mut HashSet<String>,
) {
    if let Some(paths) = path_index.get(key) {
        for p in paths {
            if p != source_path {
                neighbors.insert(p.clone());
            }
        }
    }
}

fn resolve_neighbor_files(
    source_path: &str,
    imports: &[String],
    path_index: &HashMap<String, Vec<String>>,
) -> Vec<String> {
    let mut neighbors = HashSet::new();
    let source_dir = source_path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");

    for imp in imports {
        insert_path_matches(imp, source_path, path_index, &mut neighbors);
        let slash_norm = imp.replace('\\', "/");
        insert_path_matches(&slash_norm, source_path, path_index, &mut neighbors);

        if imp.starts_with("./") || imp.starts_with("../") || imp.contains('/') {
            let resolved = normalize_rel_path(source_dir, &slash_norm);
            insert_path_matches(&resolved, source_path, path_index, &mut neighbors);
            let stripped = strip_known_ext(&resolved);
            insert_path_matches(stripped, source_path, path_index, &mut neighbors);
            if let Some(alt) = slash_norm.strip_prefix("./") {
                insert_path_matches(alt, source_path, path_index, &mut neighbors);
                insert_path_matches(strip_known_ext(alt), source_path, path_index, &mut neighbors);
            }
        }

        if let Some((prefix, _)) = imp.rsplit_once("::") {
            insert_path_matches(prefix, source_path, path_index, &mut neighbors);
        }
        if let Some((prefix, _)) = imp.rsplit_once('.') {
            if !imp.starts_with('.') {
                insert_path_matches(prefix, source_path, path_index, &mut neighbors);
            }
        }
        let clean = imp.trim_start_matches('.');
        if !clean.contains("::") && !clean.contains('.') && !clean.contains('/') {
            let candidates = if source_dir.is_empty() {
                vec![format!("{clean}.rs"), format!("{clean}.py")]
            } else {
                vec![
                    format!("{source_dir}/{clean}.rs"),
                    format!("{source_dir}/{clean}/mod.rs"),
                    format!("{source_dir}/{clean}.py"),
                    format!("{source_dir}/{clean}/__init__.py"),
                ]
            };
            for cand in candidates {
                if let Some(paths) = path_index.get(&cand) {
                    for p in paths {
                        if p != source_path && *p == cand {
                            neighbors.insert(p.clone());
                        }
                    }
                }
            }
        }
    }

    let mut out: Vec<String> = neighbors.into_iter().collect();
    out.sort();
    out
}

#[derive(Debug, Clone)]
pub struct BlastOptions {
    pub rev: String,
    pub explicit_rev: bool,
    pub worktree: bool,
    pub no_worktree: bool,
    pub hops: usize,
    pub min_confidence: f32,
    pub path: Option<String>,
    pub kind: Option<String>,
    pub include_source: bool,
    pub max_tokens: usize,
}

impl Default for BlastOptions {
    fn default() -> Self {
        Self {
            rev: "HEAD".to_string(),
            explicit_rev: false,
            worktree: false,
            no_worktree: false,
            hops: 2,
            min_confidence: 0.7,
            path: None,
            kind: None,
            include_source: false,
            max_tokens: 4000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastTargetSymbol {
    pub symbol_name: String,
    pub kind: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
    pub is_test: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastEdgeHit {
    pub symbol_name: String,
    pub kind: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub edge_kind: String,
    pub hop: usize,
    pub confidence: f32,
    pub is_test: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastReport {
    pub symbol: String,
    pub rev: String,
    pub hops: usize,
    pub min_confidence: f32,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_tokens_used: Option<usize>,
    pub target_symbols: Vec<BlastTargetSymbol>,
    pub upstream_callers: Vec<BlastEdgeHit>,
    pub downstream_callees: Vec<BlastEdgeHit>,
    pub implementations: Vec<BlastEdgeHit>,
    pub covering_tests: Vec<BlastEdgeHit>,
    pub config_links: Vec<BlastEdgeHit>,
}

#[derive(Debug, Clone)]
pub struct StatusOptions {
    pub rev: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub no_ping: bool,
}

impl Default for StatusOptions {
    fn default() -> Self {
        Self {
            rev: None,
            worktree: false,
            no_worktree: false,
            no_ping: false,
        }
    }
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

#[derive(Debug, Clone)]
pub struct MapOptions {
    pub rev: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub top: usize,
    pub path: Option<String>,
    pub kind: Option<String>,
}

impl Default for MapOptions {
    fn default() -> Self {
        Self {
            rev: None,
            worktree: false,
            no_worktree: false,
            top: 15,
            path: None,
            kind: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapModuleSummary {
    pub module: String,
    pub files: usize,
    pub symbols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapHubSymbol {
    pub symbol_name: String,
    pub kind: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub in_degree: usize,
    pub caller_files: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapSymbolEntry {
    pub symbol_name: String,
    pub kind: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub line_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapReport {
    pub rev: String,
    pub elapsed_ms: f64,
    pub total_files: usize,
    pub total_symbols: usize,
    pub total_edges: usize,
    pub languages: BTreeMap<String, usize>,
    pub top_modules: Vec<MapModuleSummary>,
    pub hub_symbols: Vec<MapHubSymbol>,
    pub entrypoints: Vec<MapSymbolEntry>,
    pub largest_untested: Vec<MapSymbolEntry>,
}

#[derive(Debug, Clone)]
pub struct TracePathOptions {
    pub rev: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub max_hops: usize,
    pub min_confidence: f32,
    pub path: Option<String>,
    pub kind: Option<String>,
    pub include_source: bool,
    pub max_tokens: usize,
}

impl Default for TracePathOptions {
    fn default() -> Self {
        Self {
            rev: None,
            worktree: false,
            no_worktree: false,
            max_hops: 6,
            min_confidence: 0.7,
            path: None,
            kind: None,
            include_source: false,
            max_tokens: 4000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TracePathHop {
    pub step: usize,
    pub from_symbol: String,
    pub from_path: String,
    pub from_start_line: usize,
    pub from_end_line: usize,
    pub edge_kind: String,
    pub confidence: f32,
    pub to_symbol: String,
    pub to_path: String,
    pub to_start_line: usize,
    pub to_end_line: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TracePathReport {
    pub from_symbol: String,
    pub to_symbol: String,
    pub rev: String,
    pub max_hops: usize,
    pub min_confidence: f32,
    pub found: bool,
    pub hop_count: usize,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_tokens_used: Option<usize>,
    pub hops: Vec<TracePathHop>,
}

fn ensure_blob_edges_indexed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[BlobRef],
    dirty_blobs: &HashMap<String, Vec<u8>>,
) -> Result<bool> {
    let mut unique_by_oid: HashMap<String, (String, &'static str)> =
        HashMap::with_capacity(blob_refs.len());
    for b in blob_refs {
        if dirty_blobs.contains_key(&b.oid) {
            continue;
        }
        unique_by_oid
            .entry(b.oid.clone())
            .or_insert_with(|| (b.path.clone(), b.language));
    }
    let all_oids: Vec<String> = unique_by_oid.keys().cloned().collect();
    let indexed_set = store.get_edge_indexed_blob_set(&all_oids)?;
    let missing: Vec<(String, String, &'static str)> = unique_by_oid
        .into_iter()
        .filter(|(oid, _)| !indexed_set.contains(oid))
        .map(|(oid, (path, lang))| (oid, path, lang))
        .collect();
    if missing.is_empty() {
        return Ok(false);
    }

    let sync_repo = repo.to_sync();
    for chunk in missing.chunks(1024) {
        let edge_results: Vec<Result<(String, Vec<crate::ast::ExtractedEdge>)>> = chunk
            .par_iter()
            .map_init(
                || sync_repo.to_thread_local(),
                |local_repo, (oid, path, lang)| {
                    let bytes = GitRepo::read_blob_from(local_repo, oid)?;
                    let parsed = parse_blob_thread_local_with_path(lang, path, &bytes)?;
                    Ok((oid.clone(), parsed.edges))
                },
            )
            .collect();
        let mut batch = Vec::with_capacity(edge_results.len());
        for res in edge_results {
            batch.push(res?);
        }
        store.put_blob_edges_batch(&batch)?;
    }
    Ok(true)
}

fn bare_symbol_name(name: &str) -> &str {
    let no_gen = match name.find('<') {
        Some(idx) => name[..idx].trim(),
        None => name,
    };
    no_gen
        .rsplit("::")
        .next()
        .unwrap_or(no_gen)
        .rsplit('.')
        .next()
        .unwrap_or(no_gen)
}

fn read_symbol_signature(
    repo: &GitRepo,
    blob_cache: &mut HashMap<String, Vec<u8>>,
    oid: &str,
    start_line: usize,
    end_line: usize,
) -> String {
    if !blob_cache.contains_key(oid) {
        if let Ok(bytes) = repo.read_blob(oid) {
            blob_cache.insert(oid.to_string(), bytes);
        }
    }
    let Some(bytes) = blob_cache.get(oid) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    let idx0 = start_line.saturating_sub(1);
    let idx1 = end_line.min(lines.len());
    for line in &lines[idx0.min(lines.len())..idx1] {
        let trimmed = line.trim();
        if !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && !trimmed.starts_with("//")
            && !trimmed.starts_with("///")
            && !trimmed.starts_with('@')
        {
            return trimmed.chars().take(200).collect();
        }
    }
    lines
        .get(idx0)
        .map(|s| s.trim().chars().take(200).collect())
        .unwrap_or_default()
}

/// Backwards-compatible wrapper around `run_trace_radial`.
pub fn run_blast(
    repo: &GitRepo,
    store: &mut Store,
    symbol: &str,
    opts: &BlastOptions,
) -> Result<BlastReport> {
    run_trace_radial(repo, store, symbol, opts)
}

/// Trace 1-to-3 hop upstream callers, downstream callees, implementations, covering tests,
/// and config links for `symbol` using the resolved snapshot (`--rev` / `--worktree`).
pub fn run_trace_radial(
    repo: &GitRepo,
    store: &mut Store,
    symbol: &str,
    opts: &BlastOptions,
) -> Result<BlastReport> {
    let t0 = Instant::now();
    let hops = opts.hops.clamp(1, 3);
    let rev_arg = if opts.explicit_rev || opts.rev != "HEAD" {
        Some(opts.rev.as_str())
    } else {
        None
    };
    let snapshot = repo.resolve_snapshot(rev_arg, opts.worktree, opts.no_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let blob_refs: Vec<BlobRef> = tree_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &snapshot.dirty_blobs,
        None,
        false,
    )?;
    let edges_backfilled =
        ensure_blob_edges_indexed(repo, store, &blob_refs, &snapshot.dirty_blobs)?;

    let mut allowed_oids: HashSet<String> = HashSet::with_capacity(tree_blobs.len());
    let mut oid_to_path: HashMap<&str, &str> = HashMap::with_capacity(tree_blobs.len());
    for b in tree_blobs {
        allowed_oids.insert(b.oid.clone());
        oid_to_path.insert(b.oid.as_str(), b.path.as_str());
    }
    let committed_oids: HashSet<String> = allowed_oids
        .iter()
        .filter(|oid| !snapshot.dirty_blobs.contains_key(*oid))
        .cloned()
        .collect();

    #[derive(Clone, Copy)]
    struct SymEntry<'a> {
        oid: &'a str,
        path: &'a str,
        sym: &'a StoredSymbol,
        is_test: bool,
    }

    let mut by_exact: HashMap<String, Vec<SymEntry<'_>>> = HashMap::new();
    let mut by_bare: HashMap<String, Vec<SymEntry<'_>>> = HashMap::new();
    let mut all_entries: Vec<SymEntry<'_>> = Vec::new();

    for b in tree_blobs {
        let path_test = is_test_path(&b.path);
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            for s in syms {
                let entry = SymEntry {
                    oid: b.oid.as_str(),
                    path: b.path.as_str(),
                    sym: s,
                    is_test: s.is_test || path_test,
                };
                all_entries.push(entry);
                by_exact
                    .entry(s.symbol_name.clone())
                    .or_default()
                    .push(entry);
                let stripped = strip_generic_args(&s.symbol_name);
                if stripped != s.symbol_name {
                    by_exact.entry(stripped).or_default().push(entry);
                }
                let bare = bare_symbol_name(&s.symbol_name).to_string();
                by_bare.entry(bare).or_default().push(entry);
            }
        }
    }

    let sym_query = symbol.trim();
    let mut targets: Vec<SymEntry<'_>> = by_exact.get(sym_query).cloned().unwrap_or_default();
    if targets.is_empty() {
        let stripped_q = strip_generic_args(sym_query);
        if let Some(hits) = by_exact.get(&stripped_q) {
            targets = hits.clone();
        }
    }
    if targets.is_empty() {
        let suffix_colon = format!("::{sym_query}");
        let suffix_dot = format!(".{sym_query}");
        targets = all_entries
            .iter()
            .copied()
            .filter(|e| {
                e.sym.symbol_name.ends_with(&suffix_colon)
                    || e.sym.symbol_name.ends_with(&suffix_dot)
            })
            .collect();
        if targets.len() > 1 && targets.iter().any(|e| e.sym.kind != "impl") {
            targets.retain(|e| e.sym.kind != "impl");
        }
    }
    if targets.is_empty() {
        if let Some(hits) = by_bare.get(bare_symbol_name(sym_query)) {
            targets = hits.clone();
        }
    }

    let mut blob_cache: HashMap<String, Vec<u8>> = snapshot.dirty_blobs.clone();
    let max_tokens = if opts.max_tokens == 0 {
        4000
    } else {
        opts.max_tokens
    };
    let mut tokens_used = 0usize;

    let mut target_symbols: Vec<BlastTargetSymbol> = targets
        .iter()
        .map(|t| BlastTargetSymbol {
            symbol_name: t.sym.symbol_name.clone(),
            kind: t.sym.kind.clone(),
            path: t.path.to_string(),
            start_line: t.sym.start_line,
            end_line: t.sym.end_line,
            signature: read_symbol_signature(
                repo,
                &mut blob_cache,
                t.oid,
                t.sym.start_line,
                t.sym.end_line,
            ),
            is_test: t.is_test,
            source: None,
        })
        .collect();
    target_symbols.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.start_line.cmp(&b.start_line)));

    let all_oids_vec: Vec<String> = allowed_oids.iter().cloned().collect();
    let mut imports_by_oid = store.get_imports_for_blobs(&all_oids_vec)?;
    for (oid, imps) in &parsed.ephemeral_imports {
        imports_by_oid.entry(oid.clone()).or_insert_with(|| imps.clone());
    }
    let path_index = build_module_path_index(tree_blobs);

    let caller_imports_target = |src_oid: &str, src_path: &str, target_path: &str| -> bool {
        if src_oid == target_path || src_path == target_path {
            return true;
        }
        if let Some(imps) = imports_by_oid.get(src_oid) {
            let nbrs = resolve_neighbor_files(src_path, imps, &path_index);
            if nbrs.iter().any(|n| n == target_path) {
                return true;
            }
        }
        false
    };

    let target_key_set: HashSet<(String, String, usize)> = targets
        .iter()
        .map(|t| (t.oid.to_string(), t.sym.symbol_name.clone(), t.sym.start_line))
        .collect();

    let mut upstream_callers: Vec<BlastEdgeHit> = Vec::new();
    let mut downstream_callees: Vec<BlastEdgeHit> = Vec::new();
    let mut implementations: Vec<BlastEdgeHit> = Vec::new();
    let mut covering_tests: Vec<BlastEdgeHit> = Vec::new();
    let mut config_links: Vec<BlastEdgeHit> = Vec::new();

    // Upstream BFS (callers, implementors, configuring resources)
    let mut up_visited: HashSet<String> = HashSet::new();
    let mut up_queue: VecDeque<(String, Vec<SymEntry<'_>>)> = VecDeque::new();
    up_queue.push_back((sym_query.to_string(), targets.clone()));
    up_visited.insert(sym_query.to_string());

    for hop in 1..=hops {
        if up_queue.is_empty() {
            break;
        }
        let level_items: Vec<(String, Vec<SymEntry<'_>>)> = up_queue.drain(..).collect();
        let mut dst_names: Vec<String> = Vec::new();
        let mut dst_to_targets: HashMap<String, Vec<SymEntry<'_>>> = HashMap::new();
        for (qname, qtargets) in &level_items {
            let mut aliases = vec![qname.clone(), strip_generic_args(qname)];
            let bare = bare_symbol_name(qname).to_string();
            if !bare.is_empty() {
                aliases.push(bare);
            }
            for qt in qtargets {
                aliases.push(qt.sym.symbol_name.clone());
                aliases.push(strip_generic_args(&qt.sym.symbol_name));
                let qbare = bare_symbol_name(&qt.sym.symbol_name).to_string();
                if !qbare.is_empty() {
                    aliases.push(qbare);
                }
            }
            for a in aliases {
                if !a.is_empty() {
                    dst_names.push(a.clone());
                    dst_to_targets
                        .entry(a)
                        .or_default()
                        .extend(qtargets.iter().copied());
                }
            }
        }
        dst_names.sort();
        dst_names.dedup();
        let dst_set: HashSet<&str> = dst_names.iter().map(String::as_str).collect();

        let mut incoming = store.get_edges_by_dst(&dst_names, &committed_oids)?;
        for edges in parsed.ephemeral_edges.values() {
            for e in edges {
                if dst_set.contains(e.dst_symbol.as_str()) {
                    incoming.push(e.clone());
                }
            }
        }

        for edge in incoming {
            let Some(src_path) = oid_to_path.get(edge.blob_oid.as_str()).copied() else {
                continue;
            };
            let src_entry = parsed
                .symbols_by_oid
                .get(&edge.blob_oid)
                .and_then(|syms| {
                    syms.iter()
                        .find(|s| {
                            s.symbol_name == edge.src_symbol && s.start_line == edge.src_start_line
                        })
                        .or_else(|| syms.iter().find(|s| s.symbol_name == edge.src_symbol))
                });
            let (src_kind, src_start, src_end, src_is_test) = match src_entry {
                Some(s) => (
                    s.kind.clone(),
                    s.start_line,
                    s.end_line,
                    s.is_test || is_test_path(src_path),
                ),
                None => (
                    "symbol".to_string(),
                    edge.src_start_line,
                    edge.src_start_line,
                    is_test_path(src_path),
                ),
            };

            if target_key_set.contains(&(edge.blob_oid.clone(), edge.src_symbol.clone(), src_start))
            {
                continue;
            }

            let matching_targets = dst_to_targets
                .get(&edge.dst_symbol)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let bare_dst = bare_symbol_name(&edge.dst_symbol);
            let bare_unique = by_bare.get(bare_dst).is_some_and(|v| v.len() == 1);
            let exact_match = matching_targets.iter().any(|t| {
                t.sym.symbol_name == edge.dst_symbol
                    || strip_generic_args(&t.sym.symbol_name) == edge.dst_symbol
            });
            let imported_match = matching_targets
                .iter()
                .any(|t| caller_imports_target(&edge.blob_oid, src_path, t.path));

            let conf = if edge.edge_kind != "calls" {
                edge.confidence
            } else if exact_match || bare_unique || imported_match {
                1.0_f32.min(edge.confidence)
            } else {
                0.75_f32.min(edge.confidence)
            };

            if conf < opts.min_confidence {
                continue;
            }

            let target_has_prod = matching_targets.is_empty()
                || matching_targets.iter().any(|t| !t.is_test);

            match edge.edge_kind.as_str() {
                "calls" => {
                    if src_is_test && target_has_prod {
                        covering_tests.push(BlastEdgeHit {
                            symbol_name: edge.src_symbol.clone(),
                            kind: src_kind,
                            path: src_path.to_string(),
                            start_line: src_start,
                            end_line: src_end,
                            edge_kind: "tested_by".to_string(),
                            hop,
                            confidence: conf,
                            is_test: true,
                            source: None,
                        });
                    } else {
                        upstream_callers.push(BlastEdgeHit {
                            symbol_name: edge.src_symbol.clone(),
                            kind: src_kind,
                            path: src_path.to_string(),
                            start_line: src_start,
                            end_line: src_end,
                            edge_kind: "calls".to_string(),
                            hop,
                            confidence: conf,
                            is_test: src_is_test,
                            source: None,
                        });
                        if hop < hops && up_visited.insert(edge.src_symbol.clone()) {
                            let next_entries = by_exact
                                .get(&edge.src_symbol)
                                .cloned()
                                .unwrap_or_default();
                            up_queue.push_back((edge.src_symbol, next_entries));
                        }
                    }
                }
                "implements" => {
                    implementations.push(BlastEdgeHit {
                        symbol_name: edge.src_symbol,
                        kind: src_kind,
                        path: src_path.to_string(),
                        start_line: src_start,
                        end_line: src_end,
                        edge_kind: "implemented_by".to_string(),
                        hop,
                        confidence: conf,
                        is_test: src_is_test,
                        source: None,
                    });
                }
                "configures" => {
                    config_links.push(BlastEdgeHit {
                        symbol_name: edge.src_symbol,
                        kind: src_kind,
                        path: src_path.to_string(),
                        start_line: src_start,
                        end_line: src_end,
                        edge_kind: "configured_by".to_string(),
                        hop,
                        confidence: conf,
                        is_test: src_is_test,
                        source: None,
                    });
                }
                _ => {}
            }
        }
    }

    // Downstream BFS (callees, implemented traits/bases, configured keys)
    let mut down_visited: HashSet<(String, String)> = HashSet::new();
    let mut down_queue: VecDeque<SymEntry<'_>> = VecDeque::new();
    for t in &targets {
        let key = (t.oid.to_string(), t.sym.symbol_name.clone());
        if down_visited.insert(key) {
            down_queue.push_back(*t);
        }
    }

    for hop in 1..=hops {
        if down_queue.is_empty() {
            break;
        }
        let level_entries: Vec<SymEntry<'_>> = down_queue.drain(..).collect();
        let mut committed_src_keys: Vec<(String, String)> = Vec::new();
        let mut dirty_src_set: HashMap<&str, HashSet<&str>> = HashMap::new();
        for e in &level_entries {
            if snapshot.dirty_blobs.contains_key(e.oid) {
                dirty_src_set
                    .entry(e.oid)
                    .or_default()
                    .insert(e.sym.symbol_name.as_str());
            } else {
                committed_src_keys.push((e.oid.to_string(), e.sym.symbol_name.clone()));
            }
        }
        let src_lookup: HashMap<(String, String), SymEntry<'_>> = level_entries
            .iter()
            .map(|e| ((e.oid.to_string(), e.sym.symbol_name.clone()), *e))
            .collect();

        let mut outgoing = store.get_edges_by_src(&committed_src_keys)?;
        for (oid, syms) in dirty_src_set {
            if let Some(edges) = parsed.ephemeral_edges.get(oid) {
                for e in edges {
                    if syms.contains(e.src_symbol.as_str()) {
                        outgoing.push(e.clone());
                    }
                }
            }
        }

        for edge in outgoing {
            let src_entry = src_lookup.get(&(edge.blob_oid.clone(), edge.src_symbol.clone()));
            let src_path = src_entry.map(|e| e.path).unwrap_or("");
            let exact_cands = by_exact.get(&edge.dst_symbol);
            let bare_cands = by_bare.get(bare_symbol_name(&edge.dst_symbol));

            match edge.edge_kind.as_str() {
                "calls" => {
                    let resolved: Vec<(SymEntry<'_>, f32)> = if let Some(cands) = exact_cands {
                        cands.iter().map(|c| (*c, 1.0)).collect()
                    } else if let Some(cands) = bare_cands {
                        if cands.len() == 1 {
                            vec![(cands[0], 1.0)]
                        } else {
                            cands
                                .iter()
                                .map(|c| {
                                    let imported = caller_imports_target(
                                        &edge.blob_oid,
                                        src_path,
                                        c.path,
                                    );
                                    (*c, if imported { 1.0 } else { 0.75 })
                                })
                                .collect()
                        }
                    } else {
                        Vec::new()
                    };

                    for (dst_entry, conf) in resolved {
                        if conf < opts.min_confidence {
                            continue;
                        }
                        if target_key_set.contains(&(
                            dst_entry.oid.to_string(),
                            dst_entry.sym.symbol_name.clone(),
                            dst_entry.sym.start_line,
                        )) {
                            continue;
                        }
                        downstream_callees.push(BlastEdgeHit {
                            symbol_name: dst_entry.sym.symbol_name.clone(),
                            kind: dst_entry.sym.kind.clone(),
                            path: dst_entry.path.to_string(),
                            start_line: dst_entry.sym.start_line,
                            end_line: dst_entry.sym.end_line,
                            edge_kind: "calls".to_string(),
                            hop,
                            confidence: conf,
                            is_test: dst_entry.is_test,
                            source: None,
                        });
                        if hop < hops
                            && down_visited.insert((
                                dst_entry.oid.to_string(),
                                dst_entry.sym.symbol_name.clone(),
                            ))
                        {
                            down_queue.push_back(dst_entry);
                        }
                    }
                }
                "implements" => {
                    let resolved = exact_cands
                        .or(bare_cands)
                        .and_then(|v| v.first())
                        .copied();
                    let (kind, path, sl, el, is_t) = match resolved {
                        Some(d) => (
                            d.sym.kind.clone(),
                            d.path.to_string(),
                            d.sym.start_line,
                            d.sym.end_line,
                            d.is_test,
                        ),
                        None => ("trait".to_string(), String::new(), 0, 0, false),
                    };
                    if edge.confidence >= opts.min_confidence {
                        implementations.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol,
                            kind,
                            path,
                            start_line: sl,
                            end_line: el,
                            edge_kind: "implements".to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: is_t,
                            source: None,
                        });
                    }
                }
                "configures" => {
                    let resolved = exact_cands
                        .or(bare_cands)
                        .and_then(|v| v.first())
                        .copied();
                    let (kind, path, sl, el, is_t) = match resolved {
                        Some(d) => (
                            d.sym.kind.clone(),
                            d.path.to_string(),
                            d.sym.start_line,
                            d.sym.end_line,
                            d.is_test,
                        ),
                        None => ("config_key".to_string(), String::new(), 0, 0, false),
                    };
                    if edge.confidence >= opts.min_confidence {
                        config_links.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol,
                            kind,
                            path,
                            start_line: sl,
                            end_line: el,
                            edge_kind: "configures".to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: is_t,
                            source: None,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    dedup_and_sort_blast_hits(&mut upstream_callers);
    dedup_and_sort_blast_hits(&mut downstream_callees);
    dedup_and_sort_blast_hits(&mut implementations);
    dedup_and_sort_blast_hits(&mut covering_tests);
    dedup_and_sort_blast_hits(&mut config_links);

    // Apply optional `--path` and `--kind` scoping filters.
    let filter_hits = |hits: &mut Vec<BlastEdgeHit>| {
        hits.retain(|h| {
            matches_path_prefix(&h.path, opts.path.as_deref())
                && matches_kind_filter(&h.kind, opts.kind.as_deref())
        });
    };
    filter_hits(&mut upstream_callers);
    filter_hits(&mut downstream_callees);
    filter_hits(&mut implementations);
    filter_hits(&mut covering_tests);
    filter_hits(&mut config_links);

    if opts.include_source {
        let mut path_to_oid: HashMap<&str, &str> = HashMap::with_capacity(tree_blobs.len());
        for b in tree_blobs {
            path_to_oid.insert(b.path.as_str(), b.oid.as_str());
        }
        for t in &mut target_symbols {
            if let Some(&oid) = path_to_oid.get(t.path.as_str()) {
                t.source = extract_source_with_budget(
                    repo,
                    &snapshot.dirty_blobs,
                    &mut blob_cache,
                    oid,
                    t.start_line,
                    t.end_line,
                    &mut tokens_used,
                    max_tokens,
                );
            }
        }
        for group in [
            &mut upstream_callers,
            &mut downstream_callees,
            &mut implementations,
            &mut covering_tests,
            &mut config_links,
        ] {
            for h in group.iter_mut() {
                if h.path.is_empty() || h.start_line == 0 {
                    continue;
                }
                if let Some(&oid) = path_to_oid.get(h.path.as_str()) {
                    h.source = extract_source_with_budget(
                        repo,
                        &snapshot.dirty_blobs,
                        &mut blob_cache,
                        oid,
                        h.start_line,
                        h.end_line,
                        &mut tokens_used,
                        max_tokens,
                    );
                }
            }
        }
    }

    if parsed.blobs_parsed > 0 || edges_backfilled {
        store.checkpoint();
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(BlastReport {
        symbol: symbol.to_string(),
        rev: snapshot.label,
        hops,
        min_confidence: opts.min_confidence,
        elapsed_ms,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        target_symbols,
        upstream_callers,
        downstream_callees,
        implementations,
        covering_tests,
        config_links,
    })
}

fn dedup_and_sort_blast_hits(hits: &mut Vec<BlastEdgeHit>) {
    let mut best: HashMap<(String, String, usize, String), BlastEdgeHit> =
        HashMap::with_capacity(hits.len());
    for h in hits.drain(..) {
        let key = (
            h.symbol_name.clone(),
            h.path.clone(),
            h.start_line,
            h.edge_kind.clone(),
        );
        best.entry(key)
            .and_modify(|cur| {
                if h.hop < cur.hop || (h.hop == cur.hop && h.confidence > cur.confidence) {
                    *cur = h.clone();
                }
            })
            .or_insert(h);
    }
    hits.extend(best.into_values());
    hits.sort_by(|a, b| {
        a.hop
            .cmp(&b.hop)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.start_line.cmp(&b.start_line))
            .then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });
}

/// Shortest directed path BFS between `from_symbol` and `to_symbol` over typed `blob_edges`
/// (with `file_imports` bridge fallback if no direct symbol-edge path exists).
pub fn run_trace_path(
    repo: &GitRepo,
    store: &mut Store,
    from_symbol: &str,
    to_symbol: &str,
    opts: &TracePathOptions,
) -> Result<TracePathReport> {
    let t0 = Instant::now();
    let max_hops = opts.max_hops.clamp(1, 10);
    let snapshot = repo.resolve_snapshot(opts.rev.as_deref(), opts.worktree, opts.no_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let blob_refs: Vec<BlobRef> = tree_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &snapshot.dirty_blobs,
        None,
        false,
    )?;
    let edges_backfilled =
        ensure_blob_edges_indexed(repo, store, &blob_refs, &snapshot.dirty_blobs)?;

    #[derive(Clone)]
    struct NodeInfo<'a> {
        id: usize,
        oid: &'a str,
        path: &'a str,
        sym: &'a StoredSymbol,
    }

    let mut nodes: Vec<NodeInfo<'_>> = Vec::new();
    let mut by_exact: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_bare: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_oid_sym: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    let mut by_path_nodes: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut committed_oids: Vec<String> = Vec::new();

    for b in tree_blobs {
        if !snapshot.dirty_blobs.contains_key(&b.oid) {
            committed_oids.push(b.oid.clone());
        }
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            for s in syms {
                let id = nodes.len();
                nodes.push(NodeInfo {
                    id,
                    oid: b.oid.as_str(),
                    path: b.path.as_str(),
                    sym: s,
                });
                by_exact.entry(s.symbol_name.clone()).or_default().push(id);
                let stripped = strip_generic_args(&s.symbol_name);
                if stripped != s.symbol_name {
                    by_exact.entry(stripped).or_default().push(id);
                }
                let bare = bare_symbol_name(&s.symbol_name).to_string();
                by_bare.entry(bare).or_default().push(id);
                by_oid_sym
                    .entry((b.oid.as_str(), s.symbol_name.as_str()))
                    .or_default()
                    .push(id);
                by_path_nodes.entry(b.path.as_str()).or_default().push(id);
            }
        }
    }

    let resolve_query_nodes = |q: &str| -> Vec<usize> {
        let q = q.trim();
        if let Some(v) = by_exact.get(q) {
            if !v.is_empty() {
                return v.clone();
            }
        }
        let stripped = strip_generic_args(q);
        if let Some(v) = by_exact.get(&stripped) {
            if !v.is_empty() {
                return v.clone();
            }
        }
        let suffix_colon = format!("::{q}");
        let suffix_dot = format!(".{q}");
        let suffix_hits: Vec<usize> = nodes
            .iter()
            .filter(|n| {
                n.sym.symbol_name.ends_with(&suffix_colon)
                    || n.sym.symbol_name.ends_with(&suffix_dot)
            })
            .map(|n| n.id)
            .collect();
        if !suffix_hits.is_empty() {
            return suffix_hits;
        }
        by_bare
            .get(bare_symbol_name(q))
            .cloned()
            .unwrap_or_default()
    };

    let start_ids = resolve_query_nodes(from_symbol);
    let end_ids: HashSet<usize> = resolve_query_nodes(to_symbol).into_iter().collect();

    #[derive(Clone)]
    struct GraphStep {
        to: usize,
        edge_kind: String,
        confidence: f32,
    }

    let mut all_edges = store.get_edges_for_blobs(&committed_oids)?;
    for edges in parsed.ephemeral_edges.values() {
        all_edges.extend(edges.iter().cloned());
    }

    let mut adj: Vec<Vec<GraphStep>> = vec![Vec::new(); nodes.len()];
    let mut impls_by_trait: HashMap<String, Vec<usize>> = HashMap::new();

    for edge in &all_edges {
        if edge.confidence < opts.min_confidence {
            continue;
        }
        if !matches!(
            edge.edge_kind.as_str(),
            "calls" | "implements" | "configures"
        ) {
            continue;
        }
        let Some(src_ids) = by_oid_sym.get(&(edge.blob_oid.as_str(), edge.src_symbol.as_str()))
        else {
            continue;
        };
        let src_id = src_ids
            .iter()
            .copied()
            .find(|&id| nodes[id].sym.start_line == edge.src_start_line)
            .unwrap_or(src_ids[0]);

        if !matches_path_prefix(nodes[src_id].path, opts.path.as_deref()) {
            continue;
        }

        if edge.edge_kind == "implements" {
            impls_by_trait
                .entry(edge.dst_symbol.clone())
                .or_default()
                .push(src_id);
        }

        let dst_ids = by_exact
            .get(&edge.dst_symbol)
            .or_else(|| by_bare.get(bare_symbol_name(&edge.dst_symbol)))
            .cloned()
            .unwrap_or_default();

        for dst_id in dst_ids {
            if dst_id == src_id {
                continue;
            }
            if !matches_path_prefix(nodes[dst_id].path, opts.path.as_deref())
                || !matches_kind_filter(&nodes[dst_id].sym.kind, opts.kind.as_deref())
            {
                if !end_ids.contains(&dst_id) {
                    continue;
                }
            }
            adj[src_id].push(GraphStep {
                to: dst_id,
                edge_kind: edge.edge_kind.clone(),
                confidence: edge.confidence,
            });
        }
    }

    // Allow trait -> concrete implementor traversal so dynamic dispatch chains can cross traits.
    for (trait_name, impl_ids) in impls_by_trait {
        if let Some(trait_nodes) = by_exact
            .get(&trait_name)
            .or_else(|| by_bare.get(bare_symbol_name(&trait_name)))
        {
            for &tid in trait_nodes {
                for &imp_id in &impl_ids {
                    if tid != imp_id {
                        adj[tid].push(GraphStep {
                            to: imp_id,
                            edge_kind: "implemented_by".to_string(),
                            confidence: 0.75_f32.max(opts.min_confidence),
                        });
                    }
                }
            }
        }
    }

    let bfs_path = |adj_list: &[Vec<GraphStep>]| -> Option<Vec<(usize, GraphStep)>> {
        if start_ids.is_empty() || end_ids.is_empty() {
            return None;
        }
        let mut parent: Vec<Option<(usize, GraphStep)>> = vec![None; nodes.len()];
        let mut depth = vec![usize::MAX; nodes.len()];
        let mut q = VecDeque::new();
        for &sid in &start_ids {
            if depth[sid] == usize::MAX {
                depth[sid] = 0;
                q.push_back(sid);
            }
            if end_ids.contains(&sid) {
                return Some(Vec::new());
            }
        }
        let mut found_end: Option<usize> = None;
        while let Some(u) = q.pop_front() {
            let d = depth[u];
            if d >= max_hops {
                continue;
            }
            for step in &adj_list[u] {
                if step.confidence < opts.min_confidence {
                    continue;
                }
                if depth[step.to] == usize::MAX {
                    depth[step.to] = d + 1;
                    parent[step.to] = Some((u, step.clone()));
                    if end_ids.contains(&step.to) {
                        found_end = Some(step.to);
                        break;
                    }
                    q.push_back(step.to);
                }
            }
            if found_end.is_some() {
                break;
            }
        }
        let mut cur = found_end?;
        let mut rev_chain = Vec::new();
        while let Some((prev, step)) = parent[cur].clone() {
            rev_chain.push((prev, step));
            cur = prev;
        }
        rev_chain.reverse();
        Some(rev_chain)
    };

    let mut path_steps = bfs_path(&adj);

    // Phase 2: Fallback adding `file_imports` bridge edges if Phase 1 found no direct path.
    if path_steps.is_none() && !start_ids.is_empty() && !end_ids.is_empty() {
        let mut imports_by_oid = store.get_imports_for_blobs(&committed_oids)?;
        for (oid, imps) in &parsed.ephemeral_imports {
            imports_by_oid.entry(oid.clone()).or_insert_with(|| imps.clone());
        }
        let path_index = build_module_path_index(tree_blobs);
        for b in tree_blobs {
            let Some(imps) = imports_by_oid.get(&b.oid) else {
                continue;
            };
            let nbr_files = resolve_neighbor_files(&b.path, imps, &path_index);
            let Some(src_file_nodes) = by_path_nodes.get(b.path.as_str()) else {
                continue;
            };
            let Some(&rep_src) = src_file_nodes.first() else {
                continue;
            };
            for nbr_path in nbr_files {
                if let Some(dst_file_nodes) = by_path_nodes.get(nbr_path.as_str()) {
                    for &dst_id in dst_file_nodes.iter().take(4) {
                        adj[rep_src].push(GraphStep {
                            to: dst_id,
                            edge_kind: "imports".to_string(),
                            confidence: 0.75,
                        });
                    }
                }
            }
        }
        path_steps = bfs_path(&adj);
    }

    let mut blob_cache: HashMap<String, Vec<u8>> = snapshot.dirty_blobs.clone();
    let max_tokens = if opts.max_tokens == 0 {
        4000
    } else {
        opts.max_tokens
    };
    let mut tokens_used = 0usize;

    let (found, hops) = match path_steps {
        Some(chain) => {
            let mut out = Vec::with_capacity(chain.len());
            for (idx, (from_id, step)) in chain.into_iter().enumerate() {
                let u = &nodes[from_id];
                let v = &nodes[step.to];
                let from_source = if opts.include_source {
                    extract_source_with_budget(
                        repo,
                        &snapshot.dirty_blobs,
                        &mut blob_cache,
                        u.oid,
                        u.sym.start_line,
                        u.sym.end_line,
                        &mut tokens_used,
                        max_tokens,
                    )
                } else {
                    None
                };
                let to_source = if opts.include_source {
                    extract_source_with_budget(
                        repo,
                        &snapshot.dirty_blobs,
                        &mut blob_cache,
                        v.oid,
                        v.sym.start_line,
                        v.sym.end_line,
                        &mut tokens_used,
                        max_tokens,
                    )
                } else {
                    None
                };
                out.push(TracePathHop {
                    step: idx + 1,
                    from_symbol: u.sym.symbol_name.clone(),
                    from_path: u.path.to_string(),
                    from_start_line: u.sym.start_line,
                    from_end_line: u.sym.end_line,
                    edge_kind: step.edge_kind,
                    confidence: step.confidence,
                    to_symbol: v.sym.symbol_name.clone(),
                    to_path: v.path.to_string(),
                    to_start_line: v.sym.start_line,
                    to_end_line: v.sym.end_line,
                    from_source,
                    to_source,
                });
            }
            (true, out)
        }
        None => (false, Vec::new()),
    };

    if parsed.blobs_parsed > 0 || edges_backfilled {
        store.checkpoint();
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(TracePathReport {
        from_symbol: from_symbol.to_string(),
        to_symbol: to_symbol.to_string(),
        rev: snapshot.label,
        max_hops,
        min_confidence: opts.min_confidence,
        found,
        hop_count: hops.len(),
        elapsed_ms,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        hops,
    })
}

/// Produce a compact architectural overview of the repository in `< 15 ms`.
pub fn run_map(repo: &GitRepo, store: &mut Store, opts: &MapOptions) -> Result<MapReport> {
    let t0 = Instant::now();
    let top_n = opts.top.clamp(1, 50);
    let snapshot = repo.resolve_snapshot(opts.rev.as_deref(), opts.worktree, opts.no_worktree)?;
    let filtered_blobs: Vec<TreeBlob> = snapshot
        .blobs
        .iter()
        .filter(|b| matches_path_prefix(&b.path, opts.path.as_deref()))
        .cloned()
        .collect();
    let blob_refs: Vec<BlobRef> = filtered_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let parsed = ensure_blobs_parsed(
        repo,
        store,
        &blob_refs,
        &snapshot.dirty_blobs,
        None,
        false,
    )?;
    let edges_backfilled =
        ensure_blob_edges_indexed(repo, store, &blob_refs, &snapshot.dirty_blobs)?;

    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut mod_counts: HashMap<String, (usize, usize)> = HashMap::new();
    let mut total_symbols = 0usize;
    let mut committed_oids: Vec<String> = Vec::new();
    let mut sym_by_exact: HashMap<String, Vec<(String, String, usize, usize, bool)>> =
        HashMap::new();
    let mut test_src_keys: HashSet<(String, String, usize)> = HashSet::new();
    let mut prod_fns: Vec<MapSymbolEntry> = Vec::new();
    let mut entrypoints: Vec<MapSymbolEntry> = Vec::new();

    for b in &filtered_blobs {
        *languages.entry(b.language.to_string()).or_insert(0) += 1;
        if !snapshot.dirty_blobs.contains_key(&b.oid) {
            committed_oids.push(b.oid.clone());
        }
        let mod_name = module_bucket_for_path(&b.path);
        let mod_entry = mod_counts.entry(mod_name).or_insert((0, 0));
        mod_entry.0 += 1;

        let path_test = is_test_path(&b.path);
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            for s in syms {
                let is_t = s.is_test || path_test;
                if is_t {
                    test_src_keys.insert((b.oid.clone(), s.symbol_name.clone(), s.start_line));
                }
                if !matches_kind_filter(&s.kind, opts.kind.as_deref()) {
                    continue;
                }
                total_symbols += 1;
                mod_entry.1 += 1;
                let line_count = s.end_line.saturating_sub(s.start_line) + 1;
                sym_by_exact
                    .entry(s.symbol_name.clone())
                    .or_default()
                    .push((
                        s.kind.clone(),
                        b.path.clone(),
                        s.start_line,
                        s.end_line,
                        is_t,
                    ));
                if !is_t && matches!(s.kind.as_str(), "function" | "method") {
                    prod_fns.push(MapSymbolEntry {
                        symbol_name: s.symbol_name.clone(),
                        kind: s.kind.clone(),
                        path: b.path.clone(),
                        start_line: s.start_line,
                        end_line: s.end_line,
                        line_count,
                    });
                    let bare = bare_symbol_name(&s.symbol_name);
                    if matches!(
                        bare,
                        "main" | "run" | "serve" | "handler" | "cli" | "execute" | "handle_request"
                    ) || s.symbol_name.starts_with("Commands::")
                    {
                        entrypoints.push(MapSymbolEntry {
                            symbol_name: s.symbol_name.clone(),
                            kind: s.kind.clone(),
                            path: b.path.clone(),
                            start_line: s.start_line,
                            end_line: s.end_line,
                            line_count,
                        });
                    }
                }
            }
        }
    }

    let mut all_edges = store.get_edges_for_blobs(&committed_oids)?;
    for edges in parsed.ephemeral_edges.values() {
        all_edges.extend(edges.iter().cloned());
    }
    let total_edges = all_edges.len();

    let mut oid_to_path: HashMap<&str, &str> = HashMap::with_capacity(filtered_blobs.len());
    for b in &filtered_blobs {
        oid_to_path.insert(b.oid.as_str(), b.path.as_str());
    }

    let mut in_deg: HashMap<String, (usize, HashSet<String>)> = HashMap::new();
    let mut test_called: HashSet<String> = HashSet::new();

    for e in &all_edges {
        if matches!(e.edge_kind.as_str(), "calls" | "implements")
            && sym_by_exact.contains_key(&e.dst_symbol)
        {
            let entry = in_deg
                .entry(e.dst_symbol.clone())
                .or_insert_with(|| (0, HashSet::new()));
            entry.0 += 1;
            if let Some(&p) = oid_to_path.get(e.blob_oid.as_str()) {
                entry.1.insert(p.to_string());
            }
        }
        if e.edge_kind == "calls"
            && test_src_keys.contains(&(e.blob_oid.clone(), e.src_symbol.clone(), e.src_start_line))
        {
            test_called.insert(e.dst_symbol.clone());
        }
    }

    let mut top_modules: Vec<MapModuleSummary> = mod_counts
        .into_iter()
        .map(|(module, (files, symbols))| MapModuleSummary {
            module,
            files,
            symbols,
        })
        .collect();
    top_modules.sort_by(|a, b| b.symbols.cmp(&a.symbols).then_with(|| a.module.cmp(&b.module)));
    top_modules.truncate(top_n);

    let mut hub_symbols: Vec<MapHubSymbol> = in_deg
        .into_iter()
        .filter_map(|(name, (deg, files))| {
            let defs = sym_by_exact.get(&name)?;
            let (kind, path, sl, el, _) = defs.first()?;
            Some(MapHubSymbol {
                symbol_name: name,
                kind: kind.clone(),
                path: path.clone(),
                start_line: *sl,
                end_line: *el,
                in_degree: deg,
                caller_files: files.len(),
            })
        })
        .collect();
    hub_symbols.sort_by(|a, b| {
        b.in_degree
            .cmp(&a.in_degree)
            .then_with(|| b.caller_files.cmp(&a.caller_files))
            .then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });
    hub_symbols.truncate(top_n);

    entrypoints.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.start_line.cmp(&b.start_line)));
    entrypoints.truncate(top_n);

    let mut largest_untested: Vec<MapSymbolEntry> = prod_fns
        .into_iter()
        .filter(|f| {
            let bare = bare_symbol_name(&f.symbol_name);
            !test_called.contains(&f.symbol_name) && !test_called.contains(bare)
        })
        .collect();
    largest_untested.sort_by(|a, b| {
        b.line_count
            .cmp(&a.line_count)
            .then_with(|| a.path.cmp(&b.path))
    });
    largest_untested.truncate(top_n);

    if parsed.blobs_parsed > 0 || edges_backfilled {
        store.checkpoint();
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(MapReport {
        rev: snapshot.label,
        elapsed_ms,
        total_files: filtered_blobs.len(),
        total_symbols,
        total_edges,
        languages,
        top_modules,
        hub_symbols,
        entrypoints,
        largest_untested,
    })
}

fn module_bucket_for_path(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').collect();
    match parts.as_slice() {
        [single] => (*single).to_string(),
        [a, _b] => (*a).to_string(),
        [a, b, ..] => format!("{a}/{b}"),
        [] => ".".to_string(),
    }
}

/// Inspect Git health, `.lattice/index.db` coverage, active embedder status, live model ping,
/// and actionable usability tips.
pub fn run_status(
    repo: &GitRepo,
    embedder: &dyn Embedder,
    opts: &StatusOptions,
) -> Result<StatusReport> {
    let git = repo.git_health()?;
    let snapshot = repo.resolve_snapshot(opts.rev.as_deref(), opts.worktree, opts.no_worktree)?;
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
        let store = Store::open(&db_path)?;
        let parsed_set = store.get_parsed_blob_set(&all_oids)?;
        parsed_blobs = parsed_set.len();
        let cached_oids: Vec<String> = all_oids
            .iter()
            .filter(|oid| parsed_set.contains(*oid))
            .cloned()
            .collect();
        let syms_by_oid = store.get_symbols_for_blobs(&cached_oids)?;
        for syms in syms_by_oid.values() {
            total_symbols += syms.len();
            for s in syms {
                unique_norms.insert(s.norm_hash.clone());
            }
        }
        blob_edges = store.count_edges_for_blobs(&cached_oids)?;
        if !unique_norms.is_empty() {
            let norm_list: Vec<String> = unique_norms.iter().cloned().collect();
            let vec_keys = store.get_vector_key_set(
                &norm_list,
                embedder.model_id(),
                embedder.configured_dims(),
            )?;
            embedded_symbols = vec_keys.len();
        }
    }

    // Include dirty worktree symbols in counts without modifying SQLite.
    for b in &snapshot.blobs {
        if let Some(dirty_bytes) = snapshot.dirty_blobs.get(&b.oid) {
            if let Ok(parsed) = parse_blob_thread_local_with_path(b.language, &b.path, dirty_bytes)
            {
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
        tips.push("Using lexical fallback embedder: run `lat model install bge-small` (or set EMBEDDING_URL) for neural search.".to_string());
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
