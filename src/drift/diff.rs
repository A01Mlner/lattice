use std::collections::{HashMap, HashSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ast::is_test_path;
use crate::embed::{cosine_similarity_i8, Embedder};
use crate::git::{GitRepo, SourceChange, TreeBlob};
use crate::store::{FlatQuantizedVectors, Store, StoredSymbol};

use super::graph::{compute_batch_risk_traces, CompactEdgeRef};
use super::pipeline::{embed_missing_incrementally, ensure_blobs_parsed, ensure_local_vectors};
use super::{KindFilter, PathFilter};

const CROSS_FILE_MOVE_EDIT_THRESHOLD: f32 = 0.75;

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
pub struct DriftRiskInfo {
    pub flagged: bool,
    pub reasons: Vec<String>,
    pub covering_test_count: usize,
    pub transitive_caller_count: usize,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direct_callers: Option<Vec<CompactEdgeRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covering_tests: Option<Vec<CompactEdgeRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub risk: Option<DriftRiskInfo>,
}

impl DriftEntry {
    fn from_pair(
        old: Option<&SymOcc>,
        new: Option<&SymOcc>,
        status: DriftStatus,
        semantic_drift: f32,
        lines_added: usize,
        lines_removed: usize,
    ) -> Self {
        let primary = new.or(old).expect("DriftEntry requires old or new");
        let old_path = match (&status, old, new) {
            (DriftStatus::Removed, Some(o), None) => Some(o.path.clone()),
            (DriftStatus::Moved, Some(o), Some(_)) => Some(o.path.clone()),
            (DriftStatus::MovedAndModified, Some(o), Some(n)) if o.path != n.path => {
                Some(o.path.clone())
            }
            _ => None,
        };
        Self {
            symbol_name: primary.sym.symbol_name.clone(),
            kind: primary.sym.kind.clone(),
            status,
            path: primary.path.clone(),
            old_path,
            old_start_line: old.map(|o| o.sym.start_line),
            old_end_line: old.map(|o| o.sym.end_line),
            new_start_line: new.map(|n| n.sym.start_line),
            new_end_line: new.map(|n| n.sym.end_line),
            semantic_drift,
            lines_added,
            lines_removed,
            old_norm_hash: old.map(|o| o.sym.norm_hash.clone()),
            new_norm_hash: new.map(|n| n.sym.norm_hash.clone()),
            direct_callers: None,
            covering_tests: None,
            risk: None,
        }
    }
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
pub struct DriftOptions {
    pub rev_range: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub path: Option<String>,
    pub kind: Option<String>,
    pub top: Option<usize>,
    pub no_tests: bool,
    pub include_trace: bool,
    pub risk: bool,
    pub min_drift: f32,
    pub min_callers: usize,
}

impl Default for DriftOptions {
    fn default() -> Self {
        Self {
            rev_range: None,
            worktree: false,
            no_worktree: false,
            path: None,
            kind: None,
            top: None,
            no_tests: false,
            include_trace: false,
            risk: false,
            min_drift: 0.15,
            min_callers: 5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckOptions {
    pub rev_range: Option<String>,
    pub min_drift: f32,
    pub min_callers: usize,
    pub path: Option<String>,
    pub kind: Option<String>,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            rev_range: None,
            min_drift: 0.15,
            min_callers: 5,
            path: None,
            kind: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub rev_a: String,
    pub rev_b: String,
    pub min_drift: f32,
    pub min_callers: usize,
    pub evaluated_entries: usize,
    pub risky_count: usize,
    pub passed: bool,
    pub risky_entries: Vec<DriftEntry>,
}

#[derive(Debug, Clone)]
struct SymOcc {
    path: String,
    oid: String,
    sym: StoredSymbol,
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
    run_drift_with_filters(
        repo,
        store,
        embedder,
        &DriftOptions {
            rev_range: rev_range.map(str::to_string),
            worktree,
            no_worktree,
            ..Default::default()
        },
    )
}

/// Compute AST-level semantic drift with revision range, `--worktree`, and `--path`/`--kind`/`--top`/`--no-tests` filters.
pub fn run_drift_with_filters(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    opts: &DriftOptions,
) -> Result<DriftReport> {
    let mut cached_st = None;
    let (rev_a, rev_b) = match opts.rev_range.as_deref() {
        None => {
            if !opts.no_worktree {
                if opts.worktree {
                    ("HEAD".to_string(), "WORKTREE".to_string())
                } else {
                    let st = repo.worktree_status()?;
                    let is_dirty = !st.modified_or_untracked.is_empty() || !st.deleted.is_empty();
                    cached_st = Some(st);
                    if is_dirty {
                        ("HEAD".to_string(), "WORKTREE".to_string())
                    } else {
                        ("HEAD~1".to_string(), "HEAD".to_string())
                    }
                }
            } else {
                ("HEAD~1".to_string(), "HEAD".to_string())
            }
        }
        Some(spec) => {
            if !opts.no_worktree && opts.worktree && !spec.contains("..") {
                (spec.to_string(), "WORKTREE".to_string())
            } else {
                GitRepo::parse_rev_range(spec)
            }
        }
    };

    let (changes, dirty_blobs) = if !opts.no_worktree && rev_b.eq_ignore_ascii_case("WORKTREE") {
        repo.diff_worktree(&rev_a, cached_st.as_ref())?
    } else {
        (repo.diff_revs(&rev_a, &rev_b)?, HashMap::new())
    };
    let files_changed = changes.len();

    let mut blob_refs = Vec::new();
    let push_blob = |refs: &mut Vec<TreeBlob>, path: &str, oid: &str| {
        if let Some(lang) = GitRepo::language_for_path(path) {
            refs.push(TreeBlob {
                oid: oid.to_string(),
                path: path.to_string(),
                language: lang,
            });
        }
    };
    for ch in &changes {
        match ch {
            SourceChange::Added { path, new_oid } => push_blob(&mut blob_refs, path, new_oid),
            SourceChange::Deleted { path, old_oid } => push_blob(&mut blob_refs, path, old_oid),
            SourceChange::Modified {
                path,
                old_oid,
                new_oid,
            } => {
                push_blob(&mut blob_refs, path, old_oid);
                push_blob(&mut blob_refs, path, new_oid);
            }
            SourceChange::Renamed {
                old_path,
                new_path,
                old_oid,
                new_oid,
            } => {
                push_blob(&mut blob_refs, old_path, old_oid);
                push_blob(&mut blob_refs, new_path, new_oid);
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

    let mut old_syms: Vec<SymOcc> = Vec::new();
    let mut new_syms: Vec<SymOcc> = Vec::new();
    let mut renamed_paths: HashMap<String, String> = HashMap::new();
    let push_occ = |out: &mut Vec<SymOcc>, path: &str, oid: &str| {
        if let Some(syms) = parsed.symbols_by_oid.get(oid) {
            for s in syms {
                out.push(SymOcc {
                    path: path.to_string(),
                    oid: oid.to_string(),
                    sym: s.clone(),
                });
            }
        }
    };

    for ch in &changes {
        match ch {
            SourceChange::Added { path, new_oid } => push_occ(&mut new_syms, path, new_oid),
            SourceChange::Deleted { path, old_oid } => push_occ(&mut old_syms, path, old_oid),
            SourceChange::Modified {
                path,
                old_oid,
                new_oid,
            } => {
                push_occ(&mut old_syms, path, old_oid);
                push_occ(&mut new_syms, path, new_oid);
            }
            SourceChange::Renamed {
                old_path,
                new_path,
                old_oid,
                new_oid,
            } => {
                renamed_paths.insert(old_path.clone(), new_path.clone());
                push_occ(&mut old_syms, old_path, old_oid);
                push_occ(&mut new_syms, new_path, new_oid);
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
        .0
    } else {
        let all_norms: Vec<String> = norm_to_blob.keys().cloned().collect();
        let mut vecs = store.get_quantized_vectors(
            &all_norms,
            &embedder.vector_cache_key(),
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
        let Some(cands) = new_by_same_key.get(&(
            o.path.as_str(),
            o.sym.symbol_name.as_str(),
            o.sym.kind.as_str(),
        )) else {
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
            let (la, lr) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            entries.push(DriftEntry::from_pair(
                Some(o),
                Some(n),
                DriftStatus::FormattingOnly,
                0.0,
                la,
                lr,
            ));
        }
    }

    // Pass 1b: Global cross-file exact move by norm_hash.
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
            let (la, lr) = if o.sym.raw_hash == n.sym.raw_hash {
                (0, 0)
            } else {
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?
            };
            entries.push(DriftEntry::from_pair(
                Some(o),
                Some(n),
                DriftStatus::Moved,
                0.0,
                la,
                lr,
            ));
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
            let (la, lr) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            let status = if moved {
                DriftStatus::MovedAndModified
            } else {
                DriftStatus::Modified
            };
            entries.push(DriftEntry::from_pair(
                Some(o),
                Some(n),
                status,
                drift,
                la,
                lr,
            ));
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
            let (la, lr) =
                compute_symbol_line_delta(repo, &mut blob_cache, &o.oid, &o.sym, &n.oid, &n.sym)?;
            let status = if moved {
                DriftStatus::MovedAndModified
            } else {
                DriftStatus::Modified
            };
            entries.push(DriftEntry::from_pair(
                Some(o),
                Some(n),
                status,
                (1.0 - sim).clamp(0.0, 2.0),
                la,
                lr,
            ));
        }
    }

    // Pass 3: Remaining unmatched symbols are Added or Removed.
    for (ni, n) in new_syms.iter().enumerate() {
        if !new_matched[ni] {
            let span = n.sym.end_line.saturating_sub(n.sym.start_line) + 1;
            entries.push(DriftEntry::from_pair(
                None,
                Some(n),
                DriftStatus::Added,
                1.0,
                span,
                0,
            ));
        }
    }

    for (oi, o) in old_syms.iter().enumerate() {
        if !old_matched[oi] {
            let span = o.sym.end_line.saturating_sub(o.sym.start_line) + 1;
            entries.push(DriftEntry::from_pair(
                Some(o),
                None,
                DriftStatus::Removed,
                1.0,
                0,
                span,
            ));
        }
    }

    entries.sort_by(|a, b| {
        b.semantic_drift
            .total_cmp(&a.semantic_drift)
            .then_with(|| (b.lines_added + b.lines_removed).cmp(&(a.lines_added + a.lines_removed)))
            .then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });

    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());
    if path_filter.is_some() || kind_filter.is_some() || opts.no_tests {
        entries.retain(|e| {
            if let Some(ref pf) = path_filter {
                if !pf.matches(&e.path) && !e.old_path.as_deref().is_some_and(|op| pf.matches(op)) {
                    return false;
                }
            }
            if let Some(ref kf) = kind_filter {
                if !kf.matches(&e.kind) {
                    return false;
                }
            }
            !(opts.no_tests && is_test_path(&e.path))
        });
    }
    if let Some(top) = opts.top {
        entries.truncate(top.max(1));
    }

    if (opts.include_trace || opts.risk) && !entries.is_empty() {
        let is_wt = !opts.no_worktree && rev_b.eq_ignore_ascii_case("WORKTREE");
        let (trace_rev, trace_wt, trace_nowt) = if is_wt {
            (None, true, false)
        } else {
            (Some(rev_b.as_str()), false, true)
        };
        let trace_targets: Vec<(String, String, usize)> = entries
            .iter()
            .map(|e| {
                (
                    e.path.clone(),
                    e.symbol_name.clone(),
                    e.new_start_line.unwrap_or(0),
                )
            })
            .collect();
        let hops = if opts.risk { 2 } else { 1 };
        let risk_traces = compute_batch_risk_traces(
            repo,
            store,
            trace_rev,
            trace_wt,
            trace_nowt,
            &trace_targets,
            hops,
            5,
        )?;
        let min_drift = if opts.min_drift <= 0.0 {
            0.15
        } else {
            opts.min_drift
        };
        let min_callers = if opts.min_callers == 0 {
            5
        } else {
            opts.min_callers
        };
        let mut prod_sym_is_test: HashMap<(&str, &str), bool> = HashMap::new();
        for occ in &new_syms {
            prod_sym_is_test.insert(
                (occ.path.as_str(), occ.sym.symbol_name.as_str()),
                occ.sym.is_test || is_test_path(&occ.path),
            );
        }

        for (entry, tr) in entries.iter_mut().zip(risk_traces) {
            let covering_test_count = tr.covering_tests.len();
            let transitive_caller_count = tr.transitive_caller_count;
            entry.direct_callers = Some(tr.direct_callers);
            entry.covering_tests = Some(tr.covering_tests);

            if opts.risk {
                let sym_is_test = prod_sym_is_test
                    .get(&(entry.path.as_str(), entry.symbol_name.as_str()))
                    .copied()
                    .unwrap_or_else(|| is_test_path(&entry.path));
                let is_behavioral = matches!(
                    entry.status,
                    DriftStatus::Modified | DriftStatus::MovedAndModified | DriftStatus::Added
                );
                let mut reasons = Vec::new();
                if !sym_is_test && is_behavioral && entry.semantic_drift >= min_drift {
                    if covering_test_count == 0 {
                        reasons.push("zero covering tests within 2 hops".to_string());
                    }
                    if transitive_caller_count >= min_callers {
                        reasons.push(format!(
                            "{transitive_caller_count} transitive callers (>= {min_callers})"
                        ));
                    }
                }
                entry.risk = Some(DriftRiskInfo {
                    flagged: !reasons.is_empty(),
                    reasons,
                    covering_test_count,
                    transitive_caller_count,
                });
            }
        }
    }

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

/// Self-audit modified/added production symbols above `min_drift` that lack 2-hop test coverage
/// or have `>= min_callers` transitive callers.
pub fn run_check(
    repo: &GitRepo,
    store: &mut Store,
    embedder: &dyn Embedder,
    opts: &CheckOptions,
) -> Result<CheckReport> {
    let drift = run_drift_with_filters(
        repo,
        store,
        embedder,
        &DriftOptions {
            rev_range: opts.rev_range.clone(),
            worktree: opts.rev_range.is_none(),
            no_worktree: false,
            path: opts.path.clone(),
            kind: opts.kind.clone(),
            top: None,
            no_tests: true,
            include_trace: true,
            risk: true,
            min_drift: opts.min_drift,
            min_callers: opts.min_callers,
        },
    )?;
    let evaluated_entries = drift.entries.len();
    let risky_entries: Vec<DriftEntry> = drift
        .entries
        .into_iter()
        .filter(|e| e.risk.as_ref().is_some_and(|r| r.flagged))
        .collect();
    let risky_count = risky_entries.len();
    Ok(CheckReport {
        rev_a: drift.rev_a,
        rev_b: drift.rev_b,
        min_drift: opts.min_drift,
        min_callers: opts.min_callers,
        evaluated_entries,
        risky_count,
        passed: risky_count == 0,
        risky_entries,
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
    let old_text =
        String::from_utf8_lossy(blob_cache.get(old_oid).map(Vec::as_slice).unwrap_or(&[]));
    let new_text =
        String::from_utf8_lossy(blob_cache.get(new_oid).map(Vec::as_slice).unwrap_or(&[]));
    let old_lines = extract_lines(&old_text, old_sym.start_line, old_sym.end_line);
    let new_lines = extract_lines(&new_text, new_sym.start_line, new_sym.end_line);
    Ok(lcs_line_delta(&old_lines, &new_lines))
}

fn extract_lines(text: &str, start_line: usize, end_line: usize) -> Vec<&str> {
    let start_idx = start_line.saturating_sub(1);
    text.lines()
        .enumerate()
        .filter(|(i, _)| *i >= start_idx && *i < end_line)
        .map(|(_, line)| line)
        .collect()
}

fn lcs_line_delta(old_lines: &[&str], new_lines: &[&str]) -> (usize, usize) {
    let m = old_lines.len();
    let n = new_lines.len();
    if m == 0 {
        return (n, 0);
    }
    if n == 0 {
        return (0, m);
    }

    if m * n <= 160_000 {
        let mut prev = vec![0usize; n + 1];
        let mut curr = vec![0usize; n + 1];
        for i in 1..=m {
            let old_l = old_lines[i - 1];
            curr[0] = 0;
            for j in 1..=n {
                curr[j] = if old_l == new_lines[j - 1] {
                    prev[j - 1] + 1
                } else {
                    prev[j].max(curr[j - 1])
                };
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        let lcs = prev[n];
        return (n - lcs, m - lcs);
    }

    let mut counts: HashMap<&str, usize> = HashMap::new();
    for &line in old_lines {
        *counts.entry(line).or_insert(0) += 1;
    }
    let mut common = 0usize;
    for &line in new_lines {
        if let Some(c) = counts.get_mut(line) {
            if *c > 0 {
                *c -= 1;
                common += 1;
            }
        }
    }
    (n - common, m - common)
}
