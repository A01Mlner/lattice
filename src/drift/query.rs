use std::collections::{HashMap, HashSet};

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ast::is_test_path;
use crate::embed::{
    DeterministicFeatureHasherEmbedder, Embedder, QuantizedVec, cosine_similarity_i8,
    quantize_f32_to_i8,
};
use crate::git::{GitRepo, TreeBlob};
use crate::store::{FlatQuantizedVectors, Store, StoredSymbol};

use super::imports::{build_module_path_index, resolve_neighbor_files};
use super::pipeline::{
    build_norm_to_blob_and_committed, embed_missing_incrementally, ensure_blobs_parsed,
    ensure_local_vectors,
};
use super::{KindFilter, PathFilter, extract_source_with_budget};

const TWO_STAGE_CANDIDATE_LIMIT: usize = 256;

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
    let (norm_to_blob, committed_norms) = build_norm_to_blob_and_committed(
        tree_blobs,
        &parsed.symbols_by_oid,
        &snapshot.dirty_blobs,
    );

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
                opts.max_source_lines,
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
        retrieval_mode: retrieval_mode.to_string(),
        total_files,
        total_symbols,
        blobs_parsed: parsed.blobs_parsed,
        blobs_cached: parsed.blobs_cached,
        parse_errors: parsed.parse_errors,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        results,
    })
}
