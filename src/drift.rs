use std::collections::{HashMap, HashSet, VecDeque};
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
use crate::git::{GitRepo, HookInstallResult, SourceChange, TreeBlob};
use crate::store::{BlobWriteEntry, FlatQuantizedVectors, RawQueryResult, Store, StoredSymbol};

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
    pub top_k: usize,
    pub full_index: bool,
    pub no_tests: bool,
    pub include_tests: bool,
    pub verbose: bool,
}

impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            rev: "HEAD".to_string(),
            top_k: 10,
            full_index: false,
            no_tests: false,
            include_tests: false,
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
    embed_texts: HashMap<String, String>,
    local_vecs: Vec<(String, QuantizedVec)>,
}

struct ParsedWorkerOutput {
    entry: BlobWriteEntry,
    stored_syms: Vec<StoredSymbol>,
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

fn ensure_blobs_parsed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[BlobRef],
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
                        let bytes = GitRepo::read_blob_from(local_repo, oid)?;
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
                            entry,
                            stored_syms,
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
                write_entries.push(out.entry);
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
        embed_texts,
        local_vecs,
    })
}

fn hydrate_missing_embed_texts(
    repo: &GitRepo,
    missing_norms: &[String],
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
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
                let bytes = GitRepo::read_blob_from(local_repo, &oid)?;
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
fn ensure_local_vectors(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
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
        store.put_quantized_vectors_batch(embedder.model_id(), dims, &in_mem_vecs)?;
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
        hydrate_missing_embed_texts(repo, &missing_norms, norm_to_blob, embed_texts)?;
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
        store.put_quantized_vectors_batch(embedder.model_id(), dims, &new_qvecs)?;
        for (nh, qv) in new_qvecs {
            vectors.insert_owned(nh, qv);
        }
    }

    Ok(vectors)
}

/// Incrementally embed missing `norm_hashes` in chunks of 64, committing each batch immediately to SQLite.
fn embed_missing_incrementally(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    missing_norms: &[String],
    norm_to_blob: &HashMap<String, (String, String, &'static str)>,
    embed_texts: &mut HashMap<String, String>,
    verbose: bool,
    mut collect_into: Option<&mut FlatQuantizedVectors>,
) -> Result<(usize, usize)> {
    if missing_norms.is_empty() {
        return Ok((0, embedder.dims()));
    }

    hydrate_missing_embed_texts(repo, missing_norms, norm_to_blob, embed_texts)?;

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
        for (nh, vec) in chunk.iter().zip(embedded.into_iter()) {
            batch_qvecs.push((nh.clone(), quantize_f32_to_i8(&vec)));
        }

        store.put_quantized_vectors_batch(embedder.model_id(), active_dims, &batch_qvecs)?;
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

fn build_norm_to_blob(
    tree_blobs: &[TreeBlob],
    symbols_by_oid: &HashMap<String, Vec<StoredSymbol>>,
) -> HashMap<String, (String, String, &'static str)> {
    let mut norm_to_blob: HashMap<String, (String, String, &'static str)> = HashMap::new();
    for b in tree_blobs {
        if let Some(syms) = symbols_by_oid.get(&b.oid) {
            for s in syms {
                norm_to_blob
                    .entry(s.norm_hash.clone())
                    .or_insert_with(|| (b.oid.clone(), b.path.clone(), b.language));
            }
        }
    }
    norm_to_blob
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
    let tree_blobs = repo.list_source_blobs(rev)?;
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
        is_local.then_some(embedder),
        !is_local,
    )?;
    ensure_blob_edges_indexed(repo, store, &blob_refs)?;

    let total_symbols: usize = tree_blobs
        .iter()
        .filter_map(|b| parsed.symbols_by_oid.get(&b.oid))
        .map(Vec::len)
        .sum();
    let norm_to_blob = build_norm_to_blob(&tree_blobs, &parsed.symbols_by_oid);
    let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();

    let (vectors_embedded, vectors_cached, dims) = if is_local {
        let vecs = ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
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
            &mut parsed.embed_texts,
            verbose,
            None,
        )?;
        (embedded, vectors_cached, active_dims.unwrap_or(actual_dims))
    };

    store.checkpoint();

    Ok(IndexReport {
        rev: rev.to_string(),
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
/// populated for `<rev>`.
pub fn run_raw_query(
    repo: &GitRepo,
    db_path: &Path,
    sql: &str,
    rev: &str,
) -> Result<RawQueryResult> {
    let blobs = repo.list_source_blobs(rev)?;
    let rev_files: Vec<(String, String, &'static str)> = blobs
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

    let tree_blobs = repo.list_source_blobs(&opts.rev)?;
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
        fused_embedder,
        !is_local && opts.full_index,
    )?;

    let mut total_symbols = 0usize;
    for b in &tree_blobs {
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            total_symbols += syms.len();
        }
    }
    let norm_to_blob = build_norm_to_blob(&tree_blobs, &parsed.symbols_by_oid);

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
        for b in &tree_blobs {
            let path_test = is_test_path(&b.path);
            if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                for s in syms {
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
            for b in &tree_blobs {
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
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
            let mut norm_is_prod: HashSet<&str> = HashSet::new();
            for b in &tree_blobs {
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
                        if !(s.is_test || path_test) {
                            norm_is_prod.insert(s.norm_hash.as_str());
                        }
                    }
                }
            }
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
                    &mut parsed.embed_texts,
                    opts.verbose,
                    Some(&mut neural_vecs),
                )?;
            }

            let cand_set: HashSet<&str> = cand_norms.iter().map(String::as_str).collect();
            let mut cands = Vec::new();
            for b in &tree_blobs {
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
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
    let imports_by_oid = store.get_imports_for_blobs(&hit_oids)?;
    let path_index = build_module_path_index(&tree_blobs);

    let mut results = Vec::with_capacity(candidates.len());
    for (idx, c) in candidates.into_iter().enumerate() {
        let imports = imports_by_oid
            .get(&c.blob.oid)
            .cloned()
            .unwrap_or_default();
        let neighbor_files = resolve_neighbor_files(&c.blob.path, &imports, &path_index);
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
        });
    }

    Ok(QueryReport {
        query: query.to_string(),
        rev: opts.rev.clone(),
        model_id: embedder.model_id().to_string(),
        retrieval_mode,
        total_files,
        total_symbols,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        parse_errors: parsed.parse_errors,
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
    let (rev_a, rev_b) = GitRepo::parse_rev_range(rev_range);
    let changes = repo.diff_revs(&rev_a, &rev_b)?;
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
        is_local.then_some(embedder),
        !is_local,
    )?;
    ensure_blob_edges_indexed(repo, store, &blob_refs)?;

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
    for occ in old_syms.iter().chain(new_syms.iter()) {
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
                &mut parsed.embed_texts,
                false,
                Some(&mut vecs),
            )?;
        }
        vecs
    };

    store.checkpoint();

    let mut blob_cache: HashMap<String, Vec<u8>> = HashMap::new();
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
    pub hops: usize,
    pub min_confidence: f32,
}

impl Default for BlastOptions {
    fn default() -> Self {
        Self {
            rev: "HEAD".to_string(),
            hops: 2,
            min_confidence: 0.7,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastReport {
    pub symbol: String,
    pub rev: String,
    pub hops: usize,
    pub min_confidence: f32,
    pub elapsed_ms: f64,
    pub target_symbols: Vec<BlastTargetSymbol>,
    pub upstream_callers: Vec<BlastEdgeHit>,
    pub downstream_callees: Vec<BlastEdgeHit>,
    pub implementations: Vec<BlastEdgeHit>,
    pub covering_tests: Vec<BlastEdgeHit>,
    pub config_links: Vec<BlastEdgeHit>,
}

fn ensure_blob_edges_indexed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[BlobRef],
) -> Result<bool> {
    let mut unique_by_oid: HashMap<String, (String, &'static str)> =
        HashMap::with_capacity(blob_refs.len());
    for b in blob_refs {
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

/// Trace 1-to-3 hop upstream callers, downstream callees, implementations, covering tests,
/// and config links for `symbol` in `opts.rev` using the indexed `blob_edges` graph.
pub fn run_blast(
    repo: &GitRepo,
    store: &mut Store,
    symbol: &str,
    opts: &BlastOptions,
) -> Result<BlastReport> {
    let t0 = Instant::now();
    let hops = opts.hops.clamp(1, 3);
    let tree_blobs = repo.list_source_blobs(&opts.rev)?;
    let blob_refs: Vec<BlobRef> = tree_blobs
        .iter()
        .map(|b| BlobRef {
            oid: b.oid.clone(),
            path: b.path.clone(),
            language: b.language,
        })
        .collect();

    let parsed = ensure_blobs_parsed(repo, store, &blob_refs, None, false)?;
    let edges_backfilled = ensure_blob_edges_indexed(repo, store, &blob_refs)?;

    let mut allowed_oids: HashSet<String> = HashSet::with_capacity(tree_blobs.len());
    let mut oid_to_path: HashMap<&str, &str> = HashMap::with_capacity(tree_blobs.len());
    for b in &tree_blobs {
        allowed_oids.insert(b.oid.clone());
        oid_to_path.insert(b.oid.as_str(), b.path.as_str());
    }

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

    for b in &tree_blobs {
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

    let mut blob_cache: HashMap<String, Vec<u8>> = HashMap::new();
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
        })
        .collect();
    target_symbols.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.start_line.cmp(&b.start_line)));

    let all_oids_vec: Vec<String> = allowed_oids.iter().cloned().collect();
    let imports_by_oid = store.get_imports_for_blobs(&all_oids_vec)?;
    let path_index = build_module_path_index(&tree_blobs);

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

        let incoming = store.get_edges_by_dst(&dst_names, &allowed_oids)?;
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
            } else if !matching_targets.is_empty() {
                0.75_f32.min(edge.confidence)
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
        let src_keys: Vec<(String, String)> = level_entries
            .iter()
            .map(|e| (e.oid.to_string(), e.sym.symbol_name.clone()))
            .collect();
        let src_lookup: HashMap<(String, String), SymEntry<'_>> = level_entries
            .iter()
            .map(|e| ((e.oid.to_string(), e.sym.symbol_name.clone()), *e))
            .collect();

        let outgoing = store.get_edges_by_src(&src_keys)?;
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

    if parsed.blobs_parsed > 0 || edges_backfilled {
        store.checkpoint();
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(BlastReport {
        symbol: symbol.to_string(),
        rev: opts.rev.clone(),
        hops,
        min_confidence: opts.min_confidence,
        elapsed_ms,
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
