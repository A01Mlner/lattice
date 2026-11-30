use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ast::is_test_path;
use crate::git::{GitRepo, TreeBlob};
use crate::store::Store;

use super::pipeline::{ensure_blob_edges_indexed, ensure_blobs_parsed};
use super::{bare_symbol_name, KindFilter, PathFilter};

#[derive(Debug, Clone, Default)]
pub struct MapOptions {
    pub rev: Option<String>,
    pub worktree: bool,
    pub no_worktree: bool,
    pub top: usize,
    pub path: Option<String>,
    pub kind: Option<String>,
    pub all_langs: bool,
    pub include_tests: bool,
}

fn is_script_or_bench_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    norm.starts_with("scripts/")
        || norm.starts_with("benches/")
        || norm.contains("/scripts/")
        || norm.contains("/benches/")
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

/// Produce a compact architectural overview of the repository in `< 15 ms`.
pub fn run_map(repo: &GitRepo, store: &mut Store, opts: &MapOptions) -> Result<MapReport> {
    let t0 = Instant::now();
    let top_n = opts.top.clamp(1, 50);
    let snapshot = repo.resolve_snapshot(opts.rev.as_deref(), opts.worktree, opts.no_worktree)?;
    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());
    let filtered_blobs: Vec<TreeBlob> = match path_filter {
        Some(ref pf) => snapshot
            .blobs
            .iter()
            .filter(|b| pf.matches(&b.path))
            .cloned()
            .collect(),
        None => snapshot.blobs,
    };

    let parsed = ensure_blobs_parsed(
        repo,
        store,
        &filtered_blobs,
        &snapshot.dirty_blobs,
        None,
        false,
    )?;
    let edges_backfilled =
        ensure_blob_edges_indexed(repo, store, &filtered_blobs, &snapshot.dirty_blobs)?;

    struct MapSymDef {
        kind: String,
        path: String,
        start_line: usize,
        end_line: usize,
        is_test: bool,
        is_script_or_bench: bool,
    }

    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut mod_counts: HashMap<String, (usize, usize)> = HashMap::new();
    let mut total_symbols = 0usize;
    let mut committed_oids: Vec<String> = Vec::new();
    let mut sym_by_exact: HashMap<String, Vec<MapSymDef>> = HashMap::new();
    let mut test_src_keys: HashSet<(&str, &str, usize)> = HashSet::new();
    let mut prod_fns: Vec<MapSymbolEntry> = Vec::new();
    let mut entrypoints: Vec<MapSymbolEntry> = Vec::new();
    let skip_non_code = !opts.all_langs && opts.kind.is_none();

    for b in &filtered_blobs {
        *languages.entry(b.language.to_string()).or_insert(0) += 1;
        if !snapshot.dirty_blobs.contains_key(&b.oid) {
            committed_oids.push(b.oid.clone());
        }
        let is_doc_or_config = matches!(b.language, "markdown" | "json" | "toml");
        let include_in_code_sections = !(skip_non_code && is_doc_or_config);
        let mod_entry = include_in_code_sections.then(|| {
            let mod_name = module_bucket_for_path(&b.path);
            let e = mod_counts.entry(mod_name).or_insert((0, 0));
            e.0 += 1;
            e
        });
        let mut mod_sym_delta = 0usize;

        let path_test = is_test_path(&b.path);
        let is_script_or_bench = is_script_or_bench_path(&b.path);
        if let Some(syms) = parsed.symbols_by_oid.get(&b.oid) {
            for s in syms {
                let is_t = s.is_test || path_test;
                if is_t {
                    test_src_keys.insert((b.oid.as_str(), s.symbol_name.as_str(), s.start_line));
                }
                if let Some(ref kf) = kind_filter {
                    if !kf.matches(&s.kind) {
                        continue;
                    }
                }
                total_symbols += 1;
                mod_sym_delta += 1;
                let line_count = s.end_line.saturating_sub(s.start_line) + 1;
                sym_by_exact
                    .entry(s.symbol_name.clone())
                    .or_default()
                    .push(MapSymDef {
                        kind: s.kind.clone(),
                        path: b.path.clone(),
                        start_line: s.start_line,
                        end_line: s.end_line,
                        is_test: is_t,
                        is_script_or_bench,
                    });
                if include_in_code_sections && matches!(s.kind.as_str(), "function" | "method") {
                    let entry = MapSymbolEntry {
                        symbol_name: s.symbol_name.clone(),
                        kind: s.kind.clone(),
                        path: b.path.clone(),
                        start_line: s.start_line,
                        end_line: s.end_line,
                        line_count,
                    };
                    let bare = bare_symbol_name(&s.symbol_name);
                    if (opts.include_tests || (!is_t && !is_script_or_bench))
                        && (matches!(
                            bare,
                            "main"
                                | "run"
                                | "serve"
                                | "handler"
                                | "cli"
                                | "execute"
                                | "handle_request"
                        ) || s.symbol_name.starts_with("Commands::"))
                    {
                        entrypoints.push(entry.clone());
                    }
                    if !is_t {
                        prod_fns.push(entry);
                    }
                }
            }
        }
        if let Some(entry) = mod_entry {
            entry.1 += mod_sym_delta;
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
    let mut hop1_test_called: HashSet<String> = HashSet::new();

    for e in &all_edges {
        if matches!(
            e.edge_kind,
            crate::ast::EdgeKind::Calls | crate::ast::EdgeKind::Implements
        ) && sym_by_exact.contains_key(&e.dst_symbol)
        {
            let entry = in_deg
                .entry(e.dst_symbol.clone())
                .or_insert_with(|| (0, HashSet::new()));
            entry.0 += 1;
            if let Some(&p) = oid_to_path.get(e.blob_oid.as_str()) {
                entry.1.insert(p.to_string());
            }
        }
        if e.edge_kind == crate::ast::EdgeKind::Calls
            && test_src_keys.contains(&(
                e.blob_oid.as_str(),
                e.src_symbol.as_str(),
                e.src_start_line,
            ))
        {
            hop1_test_called.insert(e.dst_symbol.clone());
            hop1_test_called.insert(bare_symbol_name(&e.dst_symbol).to_string());
        }
    }

    let mut test_called: HashSet<String> = hop1_test_called.clone();
    for e in &all_edges {
        if e.edge_kind == crate::ast::EdgeKind::Calls
            && (hop1_test_called.contains(&e.src_symbol)
                || hop1_test_called.contains(bare_symbol_name(&e.src_symbol)))
        {
            test_called.insert(e.dst_symbol.clone());
            test_called.insert(bare_symbol_name(&e.dst_symbol).to_string());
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
    top_modules.sort_by(|a, b| {
        b.symbols
            .cmp(&a.symbols)
            .then_with(|| a.module.cmp(&b.module))
    });
    top_modules.truncate(top_n);

    let mut hub_symbols: Vec<MapHubSymbol> = in_deg
        .into_iter()
        .filter_map(|(name, (deg, files))| {
            let defs = sym_by_exact.get(&name)?;
            let def = defs
                .iter()
                .find(|d| opts.include_tests || (!d.is_test && !d.is_script_or_bench))?;
            Some(MapHubSymbol {
                symbol_name: name,
                kind: def.kind.clone(),
                path: def.path.clone(),
                start_line: def.start_line,
                end_line: def.end_line,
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

    entrypoints.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.start_line.cmp(&b.start_line))
    });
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
