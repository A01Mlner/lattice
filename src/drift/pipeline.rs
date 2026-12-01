use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::IsTerminal;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ast::parse_blob;
use crate::embed::{
    default_embedder_with_config, quantize_f32_to_i8, EmbedConfig, Embedder, QuantizedVec,
};
use crate::git::{GitRepo, HookInfo, TreeBlob};
use crate::init_ai::{run_init_ai_with_options, InitAiOptions, InitAiReport};
use crate::model_registry::{
    install_model_with_options, list_models, parse_hf_install_target, use_model,
    InstallModelOptions, DEFAULT_MODEL_ALIAS,
};
use crate::store::{
    BlobWriteEntry, DirtyBlobPayload, DirtyCacheRow, DirtyCachedSymbol, FlatQuantizedVectors,
    RawQueryResult, Store, StoredEdge, StoredSymbol,
};

use super::status::{run_status, StatusOptions, StatusReport};

pub(crate) const HTTP_BATCH_SIZE: usize = 64;

pub(crate) type NormBlobMap = HashMap<String, (String, String, &'static str)>;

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
    pub hooks: Vec<HookInfo>,
    pub index: IndexReport,
}

pub(crate) struct ParsedBlobsState {
    pub blobs_parsed: usize,
    pub blobs_cached: usize,
    pub parse_errors: usize,
    pub symbols_by_oid: HashMap<String, Vec<StoredSymbol>>,
    pub ephemeral_edges: HashMap<String, Vec<StoredEdge>>,
    pub ephemeral_imports: HashMap<String, Vec<String>>,
    pub embed_texts: HashMap<String, String>,
    pub local_vecs: Vec<(String, QuantizedVec)>,
}

/// Lazily bootstrap `.lattice/index.db` and `<common_git_dir>/info/exclude` on first read,
/// synchronously populating AST symbols, `blob_edges`, and `file_imports` for `HEAD` without
/// blocking on Hugging Face downloads or neural embeddings.
pub fn ensure_bootstrapped_store(repo: &GitRepo) -> Result<(Store, bool)> {
    let raw_db_path = repo.root_dir().join(".lattice").join("index.db");
    let cold = !raw_db_path.exists()
        || std::fs::metadata(&raw_db_path)
            .map(|m| m.len() == 0)
            .unwrap_or(true);
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    if cold {
        if let Ok(head_blobs) = repo.list_source_blobs("HEAD") {
            if !head_blobs.is_empty() {
                let empty_dirty = HashMap::new();
                ensure_blobs_parsed(repo, &mut store, &head_blobs, &empty_dirty, None, false)?;
                store.checkpoint();
            }
        }
    }
    Ok((store, cold))
}

fn stat_worktree_file(root: &Path, rel_path: &str) -> Option<(i64, i64)> {
    let meta = std::fs::metadata(root.join(rel_path)).ok()?;
    let byte_len = i64::try_from(meta.len()).ok()?;
    let modified = meta.modified().ok()?;
    let dur = modified.duration_since(UNIX_EPOCH).ok()?;
    let mtime_ns = i64::try_from(dur.as_nanos()).ok()?;
    Some((mtime_ns, byte_len))
}

struct ParsedWorkerOutput {
    is_dirty: bool,
    path: String,
    dirty_stat: Option<(i64, i64)>,
    dirty_cache_payload: Option<String>,
    entry: BlobWriteEntry,
    stored_syms: Vec<StoredSymbol>,
    ephemeral_edges: Vec<StoredEdge>,
    local_vecs: Vec<(String, QuantizedVec)>,
    embed_texts: Vec<(String, String)>,
}

pub(crate) fn ensure_blobs_parsed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[TreeBlob],
    dirty_blobs: &HashMap<String, Vec<u8>>,
    fused_local_embedder: Option<&dyn Embedder>,
    keep_embed_texts: bool,
) -> Result<ParsedBlobsState> {
    let mut unique_by_oid: HashMap<&str, (&str, &'static str)> =
        HashMap::with_capacity(blob_refs.len());
    for b in blob_refs {
        unique_by_oid
            .entry(b.oid.as_str())
            .or_insert((b.path.as_str(), b.language));
    }

    let all_oids: Vec<String> = unique_by_oid.keys().map(|s| (*s).to_string()).collect();
    let cached_set = store.get_parsed_blob_set(&all_oids)?;

    let uncached_all: Vec<(&str, &str, &'static str)> = unique_by_oid
        .iter()
        .filter(|(oid, _)| !cached_set.contains(**oid))
        .map(|(&oid, &(path, lang))| (oid, path, lang))
        .collect();
    let cached_oids: Vec<String> = unique_by_oid
        .keys()
        .filter(|oid| cached_set.contains(**oid))
        .map(|s| (*s).to_string())
        .collect();

    let mut blobs_cached = cached_oids.len();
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

    let dirty_paths: Vec<String> = uncached_all
        .iter()
        .filter(|(oid, _, _)| dirty_blobs.contains_key(*oid))
        .map(|(_, path, _)| (*path).to_string())
        .collect();
    let dirty_cache_map = if dirty_paths.is_empty() {
        HashMap::new()
    } else {
        store.get_dirty_blob_cache(&dirty_paths).unwrap_or_default()
    };

    struct UncachedBlob<'a> {
        oid: &'a str,
        path: &'a str,
        lang: &'static str,
        dirty_stat: Option<(i64, i64)>,
    }

    let mut uncached: Vec<UncachedBlob<'_>> = Vec::new();
    for (oid, path, lang) in uncached_all {
        if dirty_blobs.contains_key(oid) {
            let st = stat_worktree_file(repo.root_dir(), path);
            if let (Some((mtime_ns, byte_len)), Some(cached_row)) =
                (st, dirty_cache_map.get(path))
            {
                if cached_row.mtime_ns == mtime_ns
                    && cached_row.byte_len == byte_len
                    && cached_row.blob_oid == oid
                    && cached_row.language == lang
                {
                    if let Ok(payload) =
                        serde_json::from_str::<DirtyBlobPayload>(&cached_row.payload_json)
                    {
                        let missing_texts = (keep_embed_texts || fused_local_embedder.is_some())
                            && payload.symbols.iter().any(|s| s.embed_text.is_empty());
                        if !missing_texts {
                            blobs_cached += 1;
                            if cached_row.had_errors {
                                parse_errors += 1;
                            }
                            let mut stored_syms = Vec::with_capacity(payload.symbols.len());
                            for s in payload.symbols {
                                if let Some(emb) = fused_local_embedder {
                                    if seen_new_norms.insert(s.norm_hash.clone()) {
                                        let qv = emb.embed_text_quantized(&s.embed_text)?;
                                        local_vecs.push((s.norm_hash.clone(), qv));
                                    }
                                }
                                if keep_embed_texts {
                                    embed_texts
                                        .entry(s.norm_hash.clone())
                                        .or_insert_with(|| s.embed_text.clone());
                                }
                                stored_syms.push(StoredSymbol {
                                    blob_oid: oid.to_string(),
                                    symbol_name: s.symbol_name,
                                    kind: s.kind,
                                    start_line: s.start_line,
                                    end_line: s.end_line,
                                    raw_hash: s.raw_hash,
                                    norm_hash: s.norm_hash,
                                    is_test: s.is_test,
                                });
                            }
                            symbols_by_oid.insert(oid.to_string(), stored_syms);
                            let edges: Vec<StoredEdge> = payload
                                .edges
                                .into_iter()
                                .map(|e| StoredEdge {
                                    blob_oid: oid.to_string(),
                                    src_symbol: e.src_symbol,
                                    src_start_line: e.src_start_line,
                                    dst_symbol: e.dst_symbol,
                                    edge_kind: e.edge_kind,
                                    confidence: e.confidence,
                                })
                                .collect();
                            ephemeral_edges.insert(oid.to_string(), edges);
                            ephemeral_imports.insert(oid.to_string(), payload.imports);
                            continue;
                        }
                    }
                }
            }
            uncached.push(UncachedBlob {
                oid,
                path,
                lang,
                dirty_stat: st,
            });
        } else {
            uncached.push(UncachedBlob {
                oid,
                path,
                lang,
                dirty_stat: None,
            });
        }
    }

    let blobs_parsed = uncached.len();

    if !uncached.is_empty() {
        let sync_repo = repo.to_sync();
        for chunk in uncached.chunks(1024) {
            let parsed_results: Vec<Result<ParsedWorkerOutput>> = chunk
                .par_iter()
                .map_init(
                    || sync_repo.to_thread_local(),
                    |local_repo, item| {
                        let (oid, path, lang, dirty_stat) =
                            (item.oid, item.path, item.lang, item.dirty_stat);
                        let (is_dirty, bytes): (bool, Cow<'_, [u8]>) =
                            if let Some(b) = dirty_blobs.get(oid) {
                                (true, Cow::Borrowed(b.as_slice()))
                            } else {
                                (false, Cow::Owned(GitRepo::read_blob_from(local_repo, oid)?))
                            };
                        let parsed = parse_blob(lang, path, &bytes)?;
                        let had_errors = parsed.had_errors;

                        let stored_syms: Vec<StoredSymbol> = parsed
                            .symbols
                            .iter()
                            .map(|s| StoredSymbol {
                                blob_oid: oid.to_string(),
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
                                    blob_oid: oid.to_string(),
                                    src_symbol: e.src_symbol.clone(),
                                    src_start_line: e.src_start_line,
                                    dst_symbol: e.dst_symbol.clone(),
                                    edge_kind: e.edge_kind,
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

                        let dirty_cache_payload = if is_dirty && dirty_stat.is_some() {
                            let payload = DirtyBlobPayload {
                                symbols: parsed
                                    .symbols
                                    .iter()
                                    .map(|s| DirtyCachedSymbol {
                                        symbol_name: s.symbol_name.clone(),
                                        kind: s.kind.clone(),
                                        start_line: s.start_line,
                                        end_line: s.end_line,
                                        raw_hash: s.raw_hash.clone(),
                                        norm_hash: s.norm_hash.clone(),
                                        is_test: s.is_test,
                                        embed_text: s.embed_text.clone(),
                                    })
                                    .collect(),
                                imports: parsed.imports.clone(),
                                edges: parsed.edges.clone(),
                            };
                            serde_json::to_string(&payload).ok()
                        } else {
                            None
                        };

                        let mut entry = BlobWriteEntry {
                            blob_oid: oid.to_string(),
                            language: lang.to_string(),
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
                            path: path.to_string(),
                            dirty_stat,
                            dirty_cache_payload,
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
            let mut dirty_cache_rows = Vec::new();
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
                    if let (Some((mtime_ns, byte_len)), Some(payload_json)) =
                        (out.dirty_stat, out.dirty_cache_payload)
                    {
                        dirty_cache_rows.push(DirtyCacheRow {
                            path: out.path,
                            mtime_ns,
                            byte_len,
                            blob_oid: out.entry.blob_oid.clone(),
                            language: out.entry.language.clone(),
                            had_errors: out.entry.had_errors,
                            payload_json,
                        });
                    }
                    ephemeral_edges.insert(out.entry.blob_oid.clone(), out.ephemeral_edges);
                    ephemeral_imports.insert(out.entry.blob_oid.clone(), out.entry.imports);
                } else {
                    write_entries.push(out.entry);
                }
            }

            write_entries.sort_by(|a, b| a.blob_oid.cmp(&b.blob_oid));
            store.put_parsed_blobs_batch(&write_entries)?;
            if !dirty_cache_rows.is_empty() {
                let _ = store.put_dirty_blob_cache_batch(&dirty_cache_rows);
            }
        }
    }

    if !cached_oids.is_empty() {
        let _ = store.prune_committed_dirty_cache();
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

pub(crate) fn ensure_blob_edges_indexed(
    repo: &GitRepo,
    store: &mut Store,
    blob_refs: &[TreeBlob],
    dirty_blobs: &HashMap<String, Vec<u8>>,
) -> Result<bool> {
    let mut unique_by_oid: HashMap<&str, (&str, &'static str)> =
        HashMap::with_capacity(blob_refs.len());
    for b in blob_refs {
        if dirty_blobs.contains_key(&b.oid) {
            continue;
        }
        unique_by_oid
            .entry(b.oid.as_str())
            .or_insert((b.path.as_str(), b.language));
    }
    let all_oids: Vec<String> = unique_by_oid.keys().map(|s| (*s).to_string()).collect();
    let indexed_set = store.get_edge_indexed_blob_set(&all_oids)?;
    let missing: Vec<(&str, &str, &'static str)> = unique_by_oid
        .into_iter()
        .filter(|(oid, _)| !indexed_set.contains(*oid))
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
                |local_repo, &(oid, path, lang)| {
                    let bytes = GitRepo::read_blob_from(local_repo, oid)?;
                    let parsed = parse_blob(lang, path, &bytes)?;
                    Ok((oid.to_string(), parsed.edges))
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

pub(crate) fn hydrate_missing_embed_texts(
    repo: &GitRepo,
    missing_norms: &[String],
    norm_to_blob: &NormBlobMap,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    embed_texts: &mut HashMap<String, String>,
) -> Result<()> {
    let mut blobs_to_reparse: HashMap<&str, (&str, &'static str)> = HashMap::new();
    for nh in missing_norms {
        if !embed_texts.contains_key(nh) {
            if let Some((oid, path, lang)) = norm_to_blob.get(nh) {
                blobs_to_reparse
                    .entry(oid.as_str())
                    .or_insert((path.as_str(), *lang));
            }
        }
    }
    if blobs_to_reparse.is_empty() {
        return Ok(());
    }

    let sync_repo = repo.to_sync();
    let to_parse: Vec<(&str, &str, &'static str)> = blobs_to_reparse
        .into_iter()
        .map(|(oid, (path, lang))| (oid, path, lang))
        .collect();
    let extra: Vec<Result<Vec<(String, String)>>> = to_parse
        .into_par_iter()
        .map_init(
            || sync_repo.to_thread_local(),
            |local_repo, (oid, path, lang)| {
                let bytes: Cow<'_, [u8]> = if let Some(b) = dirty_blobs.get(oid) {
                    Cow::Borrowed(b.as_slice())
                } else {
                    Cow::Owned(GitRepo::read_blob_from(local_repo, oid)?)
                };
                let parsed = parse_blob(lang, path, &bytes)?;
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
/// Returns `(vectors, newly_embedded_count)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_local_vectors(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    norm_to_blob: &NormBlobMap,
    dirty_blobs: &HashMap<String, Vec<u8>>,
    committed_norms: &HashSet<String>,
    mut in_mem_vecs: Vec<(String, QuantizedVec)>,
    embed_texts: &mut HashMap<String, String>,
) -> Result<(FlatQuantizedVectors, usize)> {
    let mem_set: HashSet<&str> = in_mem_vecs.iter().map(|(nh, _)| nh.as_str()).collect();
    let cached_norms: Vec<String> = norm_to_blob
        .keys()
        .filter(|nh| !mem_set.contains(nh.as_str()))
        .cloned()
        .collect();

    let mut vectors = if cached_norms.is_empty() {
        FlatQuantizedVectors::with_capacity(embedder.dims(), in_mem_vecs.len())
    } else {
        store.get_quantized_vectors(
            &cached_norms,
            &embedder.vector_cache_key(),
            Some(embedder.dims()),
        )?
    };

    let mut newly_embedded = 0usize;
    if !in_mem_vecs.is_empty() {
        in_mem_vecs.sort_by(|a, b| a.0.cmp(&b.0));
        let dims = in_mem_vecs[0].1.data.len();
        let persist: Vec<(&str, &QuantizedVec)> = in_mem_vecs
            .iter()
            .filter(|(nh, _)| committed_norms.contains(nh))
            .map(|(nh, qv)| (nh.as_str(), qv))
            .collect();
        if !persist.is_empty() {
            store.put_quantized_vectors_refs(&embedder.vector_cache_key(), dims, &persist)?;
        }
        newly_embedded += in_mem_vecs.len();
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
        let persist: Vec<(&str, &QuantizedVec)> = new_qvecs
            .iter()
            .filter(|(nh, _)| committed_norms.contains(nh))
            .map(|(nh, qv)| (nh.as_str(), qv))
            .collect();
        if !persist.is_empty() {
            store.put_quantized_vectors_refs(&embedder.vector_cache_key(), dims, &persist)?;
        }
        newly_embedded += new_qvecs.len();
        for (nh, qv) in new_qvecs {
            vectors.insert_owned(nh, qv);
        }
    }

    Ok((vectors, newly_embedded))
}

/// Incrementally embed missing `norm_hashes` in chunks of 64, committing committed norms to SQLite
/// while keeping dirty-only worktree norms strictly in memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_missing_incrementally(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    missing_norms: &[String],
    norm_to_blob: &NormBlobMap,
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
        let batch_qvecs: Vec<(&str, QuantizedVec)> = chunk
            .iter()
            .zip(embedded)
            .map(|(nh, vec)| (nh.as_str(), quantize_f32_to_i8(&vec)))
            .collect();
        let persist_refs: Vec<(&str, &QuantizedVec)> = batch_qvecs
            .iter()
            .filter(|(nh, _)| committed_norms.contains(*nh))
            .map(|(nh, qv)| (*nh, qv))
            .collect();

        if !persist_refs.is_empty() {
            store.put_quantized_vectors_refs(
                &embedder.vector_cache_key(),
                active_dims,
                &persist_refs,
            )?;
        }
        if let Some(ref mut out) = collect_into {
            for (nh, qv) in batch_qvecs {
                out.insert_owned(nh.to_string(), qv);
            }
        }
        done += chunk.len();
        if show_progress {
            eprintln!("[lattice] embedded {done}/{total} symbols...");
        }
    }

    Ok((done, active_dims))
}

pub(crate) fn build_norm_to_blob_and_committed(
    tree_blobs: &[TreeBlob],
    symbols_by_oid: &HashMap<String, Vec<StoredSymbol>>,
    dirty_blobs: &HashMap<String, Vec<u8>>,
) -> (NormBlobMap, HashSet<String>) {
    let mut norm_to_blob: NormBlobMap = HashMap::new();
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
            "No local neural model installed and EMBEDDING_URL is unset. Run `lat model install embeddinggemma-2` for local neural semantic search."
                .to_string(),
        )
    } else {
        None
    };

    let (hooks_installed, hooks) = if no_hooks {
        let skipped = ["post-commit", "post-checkout"]
            .into_iter()
            .map(|name| HookInfo {
                name: name.to_string(),
                path: repo
                    .common_git_dir()
                    .join("hooks")
                    .join(name)
                    .display()
                    .to_string(),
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
    let use_worktree = !no_worktree && worktree;
    let snapshot = repo.resolve_snapshot(rev, use_worktree, !use_worktree)?;
    let tree_blobs = &snapshot.blobs;
    let total_files = tree_blobs.len();

    let is_local = embedder.is_local_fast();
    let mut parsed = ensure_blobs_parsed(
        repo,
        store,
        tree_blobs,
        &snapshot.dirty_blobs,
        is_local.then_some(embedder),
        !is_local,
    )?;
    ensure_blob_edges_indexed(repo, store, tree_blobs, &snapshot.dirty_blobs)?;

    let total_symbols: usize = tree_blobs
        .iter()
        .filter_map(|b| parsed.symbols_by_oid.get(&b.oid))
        .map(Vec::len)
        .sum();
    let (norm_to_blob, committed_norms) =
        build_norm_to_blob_and_committed(tree_blobs, &parsed.symbols_by_oid, &snapshot.dirty_blobs);
    let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();

    let (vectors_embedded, vectors_cached, dims) = if is_local {
        let (vecs, newly_embedded) = ensure_local_vectors(
            repo,
            store,
            embedder,
            &norm_to_blob,
            &snapshot.dirty_blobs,
            &committed_norms,
            parsed.local_vecs,
            &mut parsed.embed_texts,
        )?;
        let d = vecs.dims.max(embedder.dims());
        (
            newly_embedded,
            all_norms.len().saturating_sub(newly_embedded),
            d,
        )
    } else {
        let active_dims = match embedder.configured_dims() {
            Some(d) => Some(d),
            None => {
                let probe = embedder.embed_documents(&["fn probe() {}"])?;
                probe.first().map(Vec::len)
            }
        };
        let existing_keys = store.get_vector_key_set(
            &all_norms,
            &embedder.vector_cache_key(),
            active_dims,
        )?;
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

/// Parse only dirty worktree blobs in parallel in memory (zero embeddings, zero DB writes).
pub(crate) fn parse_dirty_blobs_ephemeral(
    blobs: &[TreeBlob],
    dirty_blobs: &HashMap<String, Vec<u8>>,
) -> Result<Vec<BlobWriteEntry>> {
    if dirty_blobs.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen_oids: HashSet<&str> = HashSet::new();
    let dirty_refs: Vec<(&TreeBlob, &[u8])> = blobs
        .iter()
        .filter_map(|b| {
            let bytes = dirty_blobs.get(&b.oid)?;
            seen_oids
                .insert(b.oid.as_str())
                .then_some((b, bytes.as_slice()))
        })
        .collect();
    if dirty_refs.is_empty() {
        return Ok(Vec::new());
    }

    let parsed: Vec<Result<BlobWriteEntry>> = dirty_refs
        .par_iter()
        .map(|&(b, bytes)| {
            let mut extracted = parse_blob(b.language, &b.path, bytes)?;
            for sym in &mut extracted.symbols {
                sym.embed_text = String::new();
            }
            Ok(BlobWriteEntry {
                blob_oid: b.oid.clone(),
                language: b.language.to_string(),
                had_errors: extracted.had_errors,
                symbols: extracted.symbols,
                imports: extracted.imports,
                edges: extracted.edges,
            })
        })
        .collect();

    let mut entries = Vec::with_capacity(parsed.len());
    for item in parsed {
        entries.push(item?);
    }
    entries.sort_by(|a, b| a.blob_oid.cmp(&b.blob_oid));
    Ok(entries)
}

/// Execute a read-only SQL query against `.lattice/index.db` with `TEMP.rev_files`
/// and ephemeral dirty-worktree `TEMP` overlay tables/views (`v_symbols`, `v_edges`, `v_imports`, `v_parsed_blobs`).
pub fn run_raw_query_with_options(
    repo: &GitRepo,
    db_path: &Path,
    sql: &str,
    rev: Option<&str>,
    worktree: bool,
    no_worktree: bool,
    max_rows: Option<usize>,
) -> Result<RawQueryResult> {
    if !db_path.exists()
        || std::fs::metadata(db_path)
            .map(|m| m.len() == 0)
            .unwrap_or(true)
    {
        let _ = ensure_bootstrapped_store(repo)?;
    }
    let snapshot = repo.resolve_snapshot(rev, worktree, no_worktree)?;
    if Store::read_user_version(db_path).unwrap_or(0) < 7 {
        let mut store = Store::open(db_path)?;
        ensure_blob_edges_indexed(repo, &mut store, &snapshot.blobs, &snapshot.dirty_blobs)?;
        store.checkpoint();
    }
    let dirty_entries = parse_dirty_blobs_ephemeral(&snapshot.blobs, &snapshot.dirty_blobs)?;
    let rev_files: Vec<(String, String, &'static str)> = snapshot
        .blobs
        .into_iter()
        .map(|b| (b.path, b.oid, b.language))
        .collect();
    Store::execute_readonly_raw_sql(
        db_path,
        &rev_files,
        &dirty_entries,
        sql,
        max_rows.unwrap_or(1000),
    )
}

#[derive(Debug, Clone)]
pub struct SetupOptions {
    pub model: String,
    pub tools: String,
    pub strict: bool,
    pub always_on: bool,
    pub no_hooks: bool,
    pub force: bool,
    pub verbose: bool,
}

impl Default for SetupOptions {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL_ALIAS.to_string(),
            tools: "all".to_string(),
            strict: false,
            always_on: false,
            no_hooks: false,
            force: false,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupReport {
    pub repo_root: String,
    pub model_requested: String,
    pub model_action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_warning: Option<String>,
    pub init: InitReport,
    pub init_ai: InitAiReport,
    pub status: StatusReport,
}

/// Single-command onboarding: install/activate embedding model, run `lat init`, run `lat init-ai`,
/// and collect a `lat status --no-ping` readiness summary.
pub fn run_setup(
    repo: &GitRepo,
    embed_cfg: &EmbedConfig,
    opts: &SetupOptions,
) -> Result<SetupReport> {
    let trimmed_model = opts.model.trim();
    let (model_action, model_warning) = if trimmed_model.eq_ignore_ascii_case("none")
        || trimmed_model.eq_ignore_ascii_case("lexical")
    {
        ("skipped".to_string(), None)
    } else {
        let existing_slug = parse_hf_install_target(trimmed_model, None)
            .ok()
            .map(|t| t.default_slug)
            .unwrap_or_else(|| trimmed_model.to_string());
        let installed = list_models().unwrap_or_default();
        if installed.iter().any(|m| m.name == existing_slug) {
            match use_model(&existing_slug) {
                Ok(()) => (format!("already_installed:{existing_slug}"), None),
                Err(err) => (
                    "fallback_lexical".to_string(),
                    Some(format!(
                        "Could not activate '{existing_slug}': {err:#}. Continuing in lexical mode."
                    )),
                ),
            }
        } else {
            match install_model_with_options(trimmed_model, &InstallModelOptions::default()) {
                Ok(entry) => (format!("installed:{}", entry.name), None),
                Err(err) => (
                    "fallback_lexical".to_string(),
                    Some(format!(
                        "Could not install '{trimmed_model}': {err:#}. Continuing in lexical mode; retry with `lat model install {trimmed_model}`."
                    )),
                ),
            }
        }
    };

    let embedder = default_embedder_with_config(embed_cfg)?;
    let init = run_init(repo, embedder.as_ref(), "HEAD", opts.no_hooks, opts.verbose)?;
    let init_ai = run_init_ai_with_options(
        repo.root_dir(),
        &InitAiOptions {
            tools_spec: opts.tools.clone(),
            force: opts.force,
            always_on: opts.always_on,
            strict: opts.strict,
        },
    )?;
    let status = run_status(
        repo,
        embedder.as_ref(),
        &StatusOptions {
            no_ping: true,
            ..Default::default()
        },
    )?;

    Ok(SetupReport {
        repo_root: repo.root_dir().display().to_string(),
        model_requested: opts.model.clone(),
        model_action,
        model_warning,
        init,
        init_ai,
        status,
    })
}
