use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, Result};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::ast::{is_test_path, parse_blob};
use crate::embed::{
    cosine_similarity_i8, quantize_f32_to_i8, DeterministicFeatureHasherEmbedder, Embedder,
    QuantizedVec,
};
use crate::git::{GitRepo, TreeBlob};
use crate::store::{FlatQuantizedVectors, Store, StoredSymbol};

use super::graph::{compute_batch_1hop_traces, CompactEdgeRef};
use super::imports::{build_module_path_index, resolve_neighbor_files};
use super::pipeline::{
    build_norm_to_blob_and_committed, embed_missing_incrementally, ensure_blob_edges_indexed,
    ensure_blobs_parsed, ensure_local_vectors,
};
use super::{extract_source_with_budget, KindFilter, PathFilter};

const TWO_STAGE_CANDIDATE_LIMIT: usize = 256;
const MAX_LITERAL_FILE_BYTES: usize = 2 * 1024 * 1024;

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
    pub max_source_lines: usize,
    pub full_body: bool,
    pub include_trace: bool,
    pub literal: bool,
    pub regex: bool,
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
            max_source_lines: 60,
            full_body: false,
            include_trace: false,
            literal: false,
            regex: false,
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
    pub line_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callers: Option<Vec<CompactEdgeRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callees: Option<Vec<CompactEdgeRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub implementations: Option<Vec<CompactEdgeRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covering_tests: Option<Vec<CompactEdgeRef>>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_matches: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    pub results: Vec<QueryHit>,
}

struct Candidate<'a> {
    score: f32,
    is_test: bool,
    blob: &'a TreeBlob,
    sym: &'a StoredSymbol,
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

fn score_vectors_par<'a>(
    vectors: &'a FlatQuantizedVectors,
    q_quant: &QuantizedVec,
) -> HashMap<&'a str, f32> {
    vectors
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
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn collect_candidates<'a>(
    tree_blobs: &'a [TreeBlob],
    symbols_by_oid: &'a HashMap<String, Vec<StoredSymbol>>,
    path_filter: Option<&PathFilter>,
    kind_filter: Option<&KindFilter>,
    opts: &QueryOptions,
    allowed_norms: Option<&HashSet<&str>>,
    score_for: impl Fn(&str) -> f32,
) -> Vec<Candidate<'a>> {
    let mut cands = Vec::new();
    for b in tree_blobs {
        if let Some(pf) = path_filter {
            if !pf.matches(&b.path) {
                continue;
            }
        }
        let path_test = is_test_path(&b.path);
        let Some(syms) = symbols_by_oid.get(&b.oid) else {
            continue;
        };
        for s in syms {
            if let Some(kf) = kind_filter {
                if !kf.matches(&s.kind) {
                    continue;
                }
            }
            if let Some(allowed) = allowed_norms {
                if !allowed.contains(s.norm_hash.as_str()) {
                    continue;
                }
            }
            let sym_is_test = s.is_test || path_test;
            if opts.no_tests && sym_is_test {
                continue;
            }
            let raw = score_for(s.norm_hash.as_str());
            cands.push(Candidate {
                score: adjust_test_score(raw, sym_is_test, opts.include_tests),
                is_test: sym_is_test,
                blob: b,
                sym: s,
            });
        }
    }
    cands
}

/// Semantically query symbols in `opts.rev` (or scan files with `--literal`/`--regex`)
/// and return top-K matches plus optional 1-hop `imports` and trace neighbors.
pub fn run_query(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    query: &str,
    opts: &QueryOptions,
) -> Result<QueryReport> {
    if opts.literal || opts.regex {
        return run_literal_or_regex_query(repo, store, query, opts);
    }
    let query_hash = blake3::hash(query.as_bytes());
    let cache_key = embedder.vector_cache_key();
    let (q_dims, q_quant) = if let Some((dims, qv)) = store.get_query_vector(
        query_hash.as_bytes(),
        &cache_key,
        embedder.configured_dims(),
    )? {
        (dims, qv)
    } else {
        let q_vec = embedder.embed_query(query)?;
        let dims = q_vec.len();
        let qv = quantize_f32_to_i8(&q_vec);
        store.put_query_vector(query_hash.as_bytes(), &cache_key, dims, &qv)?;
        (dims, qv)
    };

    let rev_arg = (opts.explicit_rev || opts.rev != "HEAD").then_some(opts.rev.as_str());
    let snapshot = repo.resolve_snapshot(rev_arg, opts.worktree, opts.no_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let total_files = tree_blobs.len();
    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());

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
        tree_blobs,
        &snapshot.dirty_blobs,
        fused_embedder,
        !is_local && opts.full_index,
    )?;

    let total_symbols: usize = tree_blobs
        .iter()
        .filter_map(|b| parsed.symbols_by_oid.get(&b.oid))
        .map(Vec::len)
        .sum();
    let (norm_to_blob, committed_norms) =
        build_norm_to_blob_and_committed(tree_blobs, &parsed.symbols_by_oid, &snapshot.dirty_blobs);

    let (retrieval_mode, mut candidates) = if is_local {
        let (vectors, _) = ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
            &snapshot.dirty_blobs,
            &committed_norms,
            parsed.local_vecs,
            &mut parsed.embed_texts,
        )?;
        let norm_scores = score_vectors_par(&vectors, &q_quant);
        let cands = collect_candidates(
            tree_blobs,
            &parsed.symbols_by_oid,
            path_filter.as_ref(),
            kind_filter.as_ref(),
            opts,
            None,
            |nh| norm_scores.get(nh).copied().unwrap_or(0.0),
        );
        ("lexical", cands)
    } else {
        let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();
        let existing_keys =
            store.get_vector_key_set(&all_norms, &cache_key, Some(q_dims))?;
        let missing_norms: Vec<String> = all_norms
            .iter()
            .filter(|nh| !existing_keys.contains(*nh))
            .cloned()
            .collect();

        if missing_norms.len() <= TWO_STAGE_CANDIDATE_LIMIT || opts.full_index {
            let existing_list: Vec<String> = existing_keys.into_iter().collect();
            let mut vectors =
                store.get_quantized_vectors(&existing_list, &cache_key, Some(q_dims))?;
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
            let norm_scores = score_vectors_par(&vectors, &q_quant);
            let cands = collect_candidates(
                tree_blobs,
                &parsed.symbols_by_oid,
                path_filter.as_ref(),
                kind_filter.as_ref(),
                opts,
                None,
                |nh| norm_scores.get(nh).copied().unwrap_or(0.0),
            );
            ("exact_neural", cands)
        } else {
            // Stage 1: Fast local lexical pre-filter using `det-fhash-v2-256` -> top 256 distinct norms.
            let lex = lex_fallback.as_ref().unwrap();
            let lex_q = quantize_f32_to_i8(&lex.embed_query(query)?);
            let (lex_vectors, _) = ensure_local_vectors(
                repo,
                store,
                lex,
                &norm_to_blob,
                &snapshot.dirty_blobs,
                &committed_norms,
                parsed.local_vecs,
                &mut parsed.embed_texts,
            )?;

            let lex_scores = score_vectors_par(&lex_vectors, &lex_q);
            let mut norm_eligible: HashSet<&str> = HashSet::new();
            let mut norm_is_prod: HashSet<&str> = HashSet::new();
            for b in tree_blobs {
                if let Some(ref pf) = path_filter {
                    if !pf.matches(&b.path) {
                        continue;
                    }
                }
                let path_test = is_test_path(&b.path);
                if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
                    for s in syms {
                        if let Some(ref kf) = kind_filter {
                            if !kf.matches(&s.kind) {
                                continue;
                            }
                        }
                        norm_eligible.insert(s.norm_hash.as_str());
                        if !(s.is_test || path_test) {
                            norm_is_prod.insert(s.norm_hash.as_str());
                        }
                    }
                }
            }
            let mut norm_best: Vec<(&str, f32)> = lex_scores
                .into_iter()
                .filter(|(nh, _)| {
                    norm_eligible.contains(nh) && (!opts.no_tests || norm_is_prod.contains(nh))
                })
                .map(|(nh, sc)| {
                    let adjusted = if !opts.include_tests && !norm_is_prod.contains(nh) {
                        adjust_test_score(sc, true, false)
                    } else {
                        sc
                    };
                    (nh, adjusted)
                })
                .collect();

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
                store.get_quantized_vectors(&cand_existing, &cache_key, Some(q_dims))?;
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
            let cands = collect_candidates(
                tree_blobs,
                &parsed.symbols_by_oid,
                path_filter.as_ref(),
                kind_filter.as_ref(),
                opts,
                Some(&cand_set),
                |nh| match neural_vecs.get(nh) {
                    Some((sc, vec_slice)) => {
                        cosine_similarity_i8(&q_quant.data, q_quant.scale, vec_slice, sc)
                    }
                    None => 0.0,
                },
            );
            ("two_stage_neural", cands)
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

    let rev_arg = (opts.explicit_rev || opts.rev != "HEAD").then_some(opts.rev.as_str());
    let mut results = Vec::with_capacity(candidates.len());
    for (idx, c) in candidates.into_iter().enumerate() {
        let imports = imports_by_oid.get(&c.blob.oid).cloned().unwrap_or_default();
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
                opts.max_source_lines,
                opts.full_body,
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
            line_text: None,
            source,
            callers: None,
            callees: None,
            implementations: None,
            covering_tests: None,
        });
    }

    if opts.include_trace && !results.is_empty() {
        ensure_blob_edges_indexed(repo, store, tree_blobs, &snapshot.dirty_blobs)?;
        let targets: Vec<(String, String, usize)> = results
            .iter()
            .map(|r| (r.path.clone(), r.symbol_name.clone(), r.start_line))
            .collect();
        let traces = compute_batch_1hop_traces(
            repo,
            store,
            rev_arg,
            opts.worktree,
            opts.no_worktree,
            &targets,
            5,
        )?;
        for (hit, tr) in results.iter_mut().zip(traces) {
            hit.callers = Some(tr.callers);
            hit.callees = Some(tr.callees);
            hit.implementations = Some(tr.implementations);
            hit.covering_tests = Some(tr.covering_tests);
        }
    }

    Ok(QueryReport {
        query: query.to_string(),
        rev: snapshot.label,
        model_id: embedder.model_id().to_string(),
        retrieval_mode: retrieval_mode.to_string(),
        total_files,
        total_symbols,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        parse_errors: parsed.parse_errors,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        total_matches: None,
        truncated: None,
        results,
    })
}

fn find_enclosing_stored_symbol(syms: &[StoredSymbol], line_no: usize) -> Option<&StoredSymbol> {
    syms.iter()
        .filter(|s| s.start_line <= line_no && line_no <= s.end_line)
        .min_by_key(|s| {
            let span = s.end_line.saturating_sub(s.start_line);
            let is_container = matches!(
                s.kind.as_str(),
                "impl" | "class" | "struct" | "trait" | "interface" | "module" | "namespace" | "file"
            );
            (span, usize::from(is_container))
        })
}

fn run_literal_or_regex_query(
    repo: &GitRepo,
    store: &mut Store,
    pattern: &str,
    opts: &QueryOptions,
) -> Result<QueryReport> {
    if pattern.is_empty() {
        return Err(anyhow!("literal/regex search pattern cannot be empty"));
    }
    let compiled_re = if opts.regex {
        Some(
            Regex::new(pattern)
                .map_err(|e| anyhow!("invalid --regex pattern '{pattern}': {e}"))?,
        )
    } else {
        None
    };

    let rev_arg = (opts.explicit_rev || opts.rev != "HEAD").then_some(opts.rev.as_str());
    let (rev_label, all_files) =
        repo.list_all_searchable_files(rev_arg, opts.worktree, opts.no_worktree)?;
    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());

    let filtered_files: Vec<(String, Option<String>)> = all_files
        .into_iter()
        .filter(|(p, _)| {
            if let Some(ref pf) = path_filter {
                if !pf.matches(p) {
                    return false;
                }
            }
            !(opts.no_tests && is_test_path(p))
        })
        .collect();
    let total_files = filtered_files.len();

    struct FileLineMatch {
        path: String,
        oid: String,
        bytes: Vec<u8>,
        line_no: usize,
        line_text: String,
    }

    let sync_repo = repo.to_sync();
    let root_dir = repo.root_dir().to_path_buf();
    let use_worktree = !opts.no_worktree && (opts.worktree || rev_arg.is_none());

    let per_file_hits: Vec<Vec<FileLineMatch>> = filtered_files
        .par_iter()
        .map_init(
            || sync_repo.to_thread_local(),
            |local_repo, (path, maybe_oid)| {
                let bytes = if use_worktree {
                    let abs = root_dir.join(path);
                    let Ok(meta) = std::fs::metadata(&abs) else {
                        return Vec::new();
                    };
                    if meta.len() as usize > MAX_LITERAL_FILE_BYTES {
                        return Vec::new();
                    }
                    let Ok(b) = std::fs::read(&abs) else {
                        return Vec::new();
                    };
                    b
                } else if let Some(ref oid) = maybe_oid {
                    let Ok(b) = GitRepo::read_blob_from(local_repo, oid) else {
                        return Vec::new();
                    };
                    if b.len() > MAX_LITERAL_FILE_BYTES {
                        return Vec::new();
                    }
                    b
                } else {
                    return Vec::new();
                };

                let probe_len = bytes.len().min(8192);
                if bytes[..probe_len].contains(&0) {
                    return Vec::new();
                }

                let text = String::from_utf8_lossy(&bytes);
                let mut matches = Vec::new();
                for (idx, line) in text.lines().enumerate() {
                    let matched = match &compiled_re {
                        Some(re) => re.is_match(line),
                        None => line.contains(pattern),
                    };
                    if matched {
                        matches.push((
                            idx + 1,
                            line.trim().chars().take(240).collect::<String>(),
                        ));
                    }
                }
                if matches.is_empty() {
                    return Vec::new();
                }
                let oid = maybe_oid
                    .clone()
                    .unwrap_or_else(|| GitRepo::compute_git_blob_oid(&bytes));
                matches
                    .into_iter()
                    .map(|(line_no, line_text)| FileLineMatch {
                        path: path.clone(),
                        oid: oid.clone(),
                        bytes: bytes.clone(),
                        line_no,
                        line_text,
                    })
                    .collect()
            },
        )
        .collect();

    let mut raw_matches: Vec<FileLineMatch> = per_file_hits.into_iter().flatten().collect();
    raw_matches.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.line_no.cmp(&b.line_no)));

    // Resolve enclosing AST symbols only for matched files with a compiled language extractor.
    let mut syms_by_path: HashMap<String, Vec<StoredSymbol>> = HashMap::new();
    let mut dirty_blobs_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut committed_oids_to_query: Vec<String> = Vec::new();
    let mut seen_matched_paths: HashSet<String> = HashSet::new();
    for m in &raw_matches {
        if !seen_matched_paths.insert(m.path.clone()) {
            continue;
        }
        if GitRepo::language_for_path(&m.path).is_some() {
            committed_oids_to_query.push(m.oid.clone());
            dirty_blobs_map.insert(m.oid.clone(), m.bytes.clone());
        }
    }
    let cached_syms = store
        .get_symbols_for_blobs(&committed_oids_to_query)
        .unwrap_or_default();

    for m in &raw_matches {
        if syms_by_path.contains_key(&m.path) {
            continue;
        }
        if let Some(lang) = GitRepo::language_for_path(&m.path) {
            if let Some(syms) = cached_syms.get(&m.oid) {
                syms_by_path.insert(m.path.clone(), syms.clone());
            } else if let Ok(parsed) = parse_blob(lang, &m.path, &m.bytes) {
                let converted: Vec<StoredSymbol> = parsed
                    .symbols
                    .into_iter()
                    .map(|s| StoredSymbol {
                        blob_oid: m.oid.clone(),
                        symbol_name: s.symbol_name,
                        kind: s.kind,
                        start_line: s.start_line,
                        end_line: s.end_line,
                        raw_hash: s.raw_hash,
                        norm_hash: s.norm_hash,
                        is_test: s.is_test,
                    })
                    .collect();
                syms_by_path.insert(m.path.clone(), converted);
            }
        }
    }

    struct AnnotatedMatch {
        path: String,
        oid: String,
        line_no: usize,
        line_text: String,
        symbol_name: String,
        kind: String,
        start_line: usize,
        end_line: usize,
        norm_hash: String,
        is_test: bool,
        has_ast_symbol: bool,
    }

    let mut annotated = Vec::new();
    for m in raw_matches {
        let path_test = is_test_path(&m.path);
        let enc = syms_by_path
            .get(&m.path)
            .and_then(|syms| find_enclosing_stored_symbol(syms, m.line_no));
        let (symbol_name, kind, start_line, end_line, norm_hash, is_test, has_ast_symbol) =
            match enc {
                Some(s) => (
                    s.symbol_name.clone(),
                    s.kind.clone(),
                    s.start_line,
                    s.end_line,
                    s.norm_hash.clone(),
                    s.is_test || path_test,
                    true,
                ),
                None => (
                    "(top-level)".to_string(),
                    "file".to_string(),
                    m.line_no,
                    m.line_no,
                    String::new(),
                    path_test,
                    false,
                ),
            };
        if opts.no_tests && is_test {
            continue;
        }
        if let Some(ref kf) = kind_filter {
            if !kf.matches(&kind) {
                continue;
            }
        }
        annotated.push(AnnotatedMatch {
            path: m.path,
            oid: m.oid,
            line_no: m.line_no,
            line_text: m.line_text,
            symbol_name,
            kind,
            start_line,
            end_line,
            norm_hash,
            is_test,
            has_ast_symbol,
        });
    }

    let total_matches = annotated.len();
    let k = opts.top_k.max(1);
    let truncated = total_matches > k;
    annotated.truncate(k);

    let mut blob_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let mut tokens_used = 0usize;
    let max_tokens = if opts.max_tokens == 0 {
        4000
    } else {
        opts.max_tokens
    };

    let mut results = Vec::with_capacity(annotated.len());
    let mut ast_targets = Vec::new();
    let mut ast_indices = Vec::new();
    for (idx, m) in annotated.into_iter().enumerate() {
        let source = if opts.include_source {
            let (s_line, e_line) = if m.has_ast_symbol {
                (m.start_line, m.end_line)
            } else {
                (m.line_no.saturating_sub(2).max(1), m.line_no + 2)
            };
            extract_source_with_budget(
                repo,
                &dirty_blobs_map,
                &mut blob_cache,
                &m.oid,
                s_line,
                e_line,
                &mut tokens_used,
                max_tokens,
                opts.max_source_lines,
                opts.full_body,
            )
        } else {
            None
        };
        if m.has_ast_symbol {
            ast_targets.push((m.path.clone(), m.symbol_name.clone(), m.start_line));
            ast_indices.push(idx);
        }
        results.push(QueryHit {
            rank: idx + 1,
            score: 1.0,
            path: m.path,
            symbol_name: m.symbol_name,
            kind: m.kind,
            start_line: m.line_no,
            end_line: m.end_line,
            norm_hash: m.norm_hash,
            is_test: m.is_test,
            imports: Vec::new(),
            neighbor_files: Vec::new(),
            line_text: Some(m.line_text),
            source,
            callers: None,
            callees: None,
            implementations: None,
            covering_tests: None,
        });
    }

    if opts.include_trace && !ast_targets.is_empty() {
        if let Ok(traces) = compute_batch_1hop_traces(
            repo,
            store,
            rev_arg,
            opts.worktree,
            opts.no_worktree,
            &ast_targets,
            5,
        ) {
            for (hit_idx, tr) in ast_indices.into_iter().zip(traces) {
                results[hit_idx].callers = Some(tr.callers);
                results[hit_idx].callees = Some(tr.callees);
                results[hit_idx].implementations = Some(tr.implementations);
                results[hit_idx].covering_tests = Some(tr.covering_tests);
            }
        }
    }

    Ok(QueryReport {
        query: pattern.to_string(),
        rev: rev_label,
        model_id: if opts.regex {
            "regex".to_string()
        } else {
            "literal".to_string()
        },
        retrieval_mode: if opts.regex {
            "regex".to_string()
        } else {
            "literal".to_string()
        },
        total_files,
        total_symbols: total_matches,
        blobs_parsed: 0,
        blobs_cached: 0,
        parse_errors: 0,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        total_matches: Some(total_matches),
        truncated: Some(truncated),
        results,
    })
}
