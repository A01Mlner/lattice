use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ast::common::{strip_generic_args, url_matches_target};
use crate::ast::is_test_path;
use crate::git::{GitRepo, TreeBlob, TreeSnapshot};
use crate::store::{Store, StoredEdge, StoredSymbol};

use super::imports::{build_module_path_index, resolve_neighbor_files};
use super::pipeline::{ensure_blob_edges_indexed, ensure_blobs_parsed, ParsedBlobsState};
use super::{
    bare_symbol_name, extract_source_with_budget, read_symbol_signature, KindFilter, PathFilter,
};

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
    pub max_source_lines: usize,
    pub caller_limit: usize,
    pub full_body: bool,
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
            max_source_lines: 60,
            caller_limit: 15,
            full_body: false,
        }
    }
}

#[inline]
fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactEdgeRef {
    pub symbol_name: String,
    pub kind: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub edge_kind: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct InlineTrace1Hop {
    pub callers: Vec<CompactEdgeRef>,
    pub callees: Vec<CompactEdgeRef>,
    pub implementations: Vec<CompactEdgeRef>,
    pub covering_tests: Vec<CompactEdgeRef>,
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
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_dirty: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub incoming_fan_in: usize,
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
    pub total_callers: usize,
    pub total_callees: usize,
    pub truncated: bool,
    pub target_symbols: Vec<BlastTargetSymbol>,
    pub upstream_callers: Vec<BlastEdgeHit>,
    pub downstream_callees: Vec<BlastEdgeHit>,
    pub implementations: Vec<BlastEdgeHit>,
    pub covering_tests: Vec<BlastEdgeHit>,
    pub config_links: Vec<BlastEdgeHit>,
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
    pub max_source_lines: usize,
    pub full_body: bool,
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
            max_source_lines: 60,
            full_body: false,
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

#[derive(Clone, Copy)]
struct SymNode<'a> {
    id: usize,
    oid: &'a str,
    path: &'a str,
    sym: &'a StoredSymbol,
    is_test: bool,
}

struct SymbolIndex<'a> {
    nodes: Vec<SymNode<'a>>,
    by_exact: HashMap<String, Vec<usize>>,
    by_bare: HashMap<String, Vec<usize>>,
    by_oid_sym: HashMap<(&'a str, &'a str), Vec<usize>>,
    by_path_nodes: HashMap<&'a str, Vec<usize>>,
}

impl<'a> SymbolIndex<'a> {
    fn build(
        tree_blobs: &'a [TreeBlob],
        symbols_by_oid: &'a HashMap<String, Vec<StoredSymbol>>,
    ) -> Self {
        let mut nodes = Vec::new();
        let mut by_exact: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_bare: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_oid_sym: HashMap<(&'a str, &'a str), Vec<usize>> = HashMap::new();
        let mut by_path_nodes: HashMap<&'a str, Vec<usize>> = HashMap::new();

        for b in tree_blobs {
            let path_test = is_test_path(&b.path);
            let Some(syms) = symbols_by_oid.get(&b.oid) else {
                continue;
            };
            for s in syms {
                let id = nodes.len();
                nodes.push(SymNode {
                    id,
                    oid: b.oid.as_str(),
                    path: b.path.as_str(),
                    sym: s,
                    is_test: s.is_test || path_test,
                });
                by_exact.entry(s.symbol_name.clone()).or_default().push(id);
                let stripped = strip_generic_args(&s.symbol_name);
                if stripped != s.symbol_name {
                    by_exact.entry(stripped).or_default().push(id);
                }
                by_bare
                    .entry(bare_symbol_name(&s.symbol_name).to_string())
                    .or_default()
                    .push(id);
                by_oid_sym
                    .entry((b.oid.as_str(), s.symbol_name.as_str()))
                    .or_default()
                    .push(id);
                by_path_nodes.entry(b.path.as_str()).or_default().push(id);
            }
        }

        Self {
            nodes,
            by_exact,
            by_bare,
            by_oid_sym,
            by_path_nodes,
        }
    }

    fn resolve(&self, query: &str, filter_impls_on_suffix: bool) -> Vec<usize> {
        let q = query.trim();
        if let Some(v) = self.by_exact.get(q) {
            if !v.is_empty() {
                return v.clone();
            }
        }
        let stripped = strip_generic_args(q);
        if let Some(v) = self.by_exact.get(&stripped) {
            if !v.is_empty() {
                return v.clone();
            }
        }
        let suffix_colon = format!("::{q}");
        let suffix_dot = format!(".{q}");
        let mut suffix_hits: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| {
                n.sym.symbol_name.ends_with(&suffix_colon)
                    || n.sym.symbol_name.ends_with(&suffix_dot)
            })
            .map(|n| n.id)
            .collect();
        if !suffix_hits.is_empty() {
            if filter_impls_on_suffix
                && suffix_hits.len() > 1
                && suffix_hits
                    .iter()
                    .any(|&id| self.nodes[id].sym.kind != "impl")
            {
                suffix_hits.retain(|&id| self.nodes[id].sym.kind != "impl");
            }
            return suffix_hits;
        }
        self.by_bare
            .get(bare_symbol_name(q))
            .cloned()
            .unwrap_or_default()
    }
}

struct SnapshotGraph {
    snapshot: TreeSnapshot,
    parsed: ParsedBlobsState,
    edges_backfilled: bool,
    committed_oids: Vec<String>,
    committed_oid_set: HashSet<String>,
    oid_to_path: HashMap<String, String>,
}

impl SnapshotGraph {
    fn load(
        repo: &GitRepo,
        store: &mut Store,
        rev: Option<&str>,
        worktree: bool,
        no_worktree: bool,
    ) -> Result<Self> {
        let snapshot = repo.resolve_snapshot(rev, worktree, no_worktree)?;
        let parsed = ensure_blobs_parsed(
            repo,
            store,
            &snapshot.blobs,
            &snapshot.dirty_blobs,
            None,
            false,
        )?;
        let edges_backfilled =
            ensure_blob_edges_indexed(repo, store, &snapshot.blobs, &snapshot.dirty_blobs)?;

        let mut committed_oids = Vec::with_capacity(snapshot.blobs.len());
        let mut committed_oid_set = HashSet::with_capacity(snapshot.blobs.len());
        let mut oid_to_path = HashMap::with_capacity(snapshot.blobs.len());
        for b in &snapshot.blobs {
            oid_to_path.insert(b.oid.clone(), b.path.clone());
            if !snapshot.dirty_blobs.contains_key(&b.oid) {
                committed_oids.push(b.oid.clone());
                committed_oid_set.insert(b.oid.clone());
            }
        }

        Ok(Self {
            snapshot,
            parsed,
            edges_backfilled,
            committed_oids,
            committed_oid_set,
            oid_to_path,
        })
    }

    fn checkpoint_if_needed(&self, store: &Store) {
        if self.parsed.blobs_parsed > 0 || self.edges_backfilled {
            store.checkpoint();
        }
    }
}

struct ImportAdjacency {
    imports_by_oid: HashMap<String, Vec<String>>,
    path_index: HashMap<String, Vec<String>>,
    neighbor_cache: HashMap<String, HashSet<String>>,
}

impl ImportAdjacency {
    fn load(store: &Store, graph: &SnapshotGraph) -> Result<Self> {
        let all_oids: Vec<String> = graph.oid_to_path.keys().cloned().collect();
        let mut imports_by_oid = store.get_imports_for_blobs(&all_oids)?;
        for (oid, imps) in &graph.parsed.ephemeral_imports {
            imports_by_oid
                .entry(oid.clone())
                .or_insert_with(|| imps.clone());
        }
        let path_index = build_module_path_index(&graph.snapshot.blobs);
        Ok(Self {
            imports_by_oid,
            path_index,
            neighbor_cache: HashMap::new(),
        })
    }

    fn neighbors_for(&mut self, src_oid: &str, src_path: &str) -> &HashSet<String> {
        self.neighbor_cache
            .entry(src_oid.to_string())
            .or_insert_with(|| {
                self.imports_by_oid
                    .get(src_oid)
                    .map(|imps| {
                        resolve_neighbor_files(src_path, imps, &self.path_index)
                            .into_iter()
                            .collect()
                    })
                    .unwrap_or_default()
            })
    }

    fn caller_imports_target(&mut self, src_oid: &str, src_path: &str, target_path: &str) -> bool {
        if src_path == target_path {
            return true;
        }
        self.neighbors_for(src_oid, src_path).contains(target_path)
    }
}

fn is_unimported_bare_method_collision(
    dst_symbol: &str,
    target: &SymNode<'_>,
    src_path: &str,
    imported: bool,
) -> bool {
    !dst_symbol.contains("::")
        && !dst_symbol.contains('.')
        && target.sym.kind == "method"
        && target.sym.symbol_name != dst_symbol
        && target.path != src_path
        && !imported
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
    let rev_arg = (opts.explicit_rev || opts.rev != "HEAD").then_some(opts.rev.as_str());
    let graph = SnapshotGraph::load(repo, store, rev_arg, opts.worktree, opts.no_worktree)?;
    let index = SymbolIndex::build(&graph.snapshot.blobs, &graph.parsed.symbols_by_oid);

    let sym_query = symbol.trim();
    let target_ids = index.resolve(sym_query, true);
    let targets: Vec<SymNode<'_>> = target_ids.iter().map(|&id| index.nodes[id]).collect();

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
                &graph.snapshot.dirty_blobs,
                &mut blob_cache,
                t.oid,
                t.sym.start_line,
                t.sym.end_line,
            ),
            is_test: t.is_test,
            source: None,
        })
        .collect();
    target_symbols.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.start_line.cmp(&b.start_line))
    });

    let target_key_set: HashSet<(String, String, usize)> = targets
        .iter()
        .map(|t| {
            (
                t.oid.to_string(),
                t.sym.symbol_name.clone(),
                t.sym.start_line,
            )
        })
        .collect();

    let mut imports = ImportAdjacency::load(store, &graph)?;
    let mut upstream_callers: Vec<BlastEdgeHit> = Vec::new();
    let mut downstream_callees: Vec<BlastEdgeHit> = Vec::new();
    let mut implementations: Vec<BlastEdgeHit> = Vec::new();
    let mut covering_tests: Vec<BlastEdgeHit> = Vec::new();
    let mut config_links: Vec<BlastEdgeHit> = Vec::new();

    let mut all_snapshot_edges = store.get_edges_for_blobs(&graph.committed_oids)?;
    for edges in graph.parsed.ephemeral_edges.values() {
        all_snapshot_edges.extend(edges.iter().cloned());
    }
    let mut incoming_fan_in: HashMap<String, usize> = HashMap::new();
    let mut route_exposing_handlers: HashMap<String, Vec<SymNode<'_>>> = HashMap::new();
    for e in &all_snapshot_edges {
        if matches!(
            e.edge_kind,
            crate::ast::EdgeKind::Calls | crate::ast::EdgeKind::Implements
        ) {
            *incoming_fan_in.entry(e.dst_symbol.clone()).or_insert(0) += 1;
            let bare = bare_symbol_name(&e.dst_symbol);
            if bare != e.dst_symbol {
                *incoming_fan_in.entry(bare.to_string()).or_insert(0) += 1;
            }
        } else if e.edge_kind == crate::ast::EdgeKind::ExposesRoute {
            if let Some(src_ids) = index
                .by_oid_sym
                .get(&(e.blob_oid.as_str(), e.src_symbol.as_str()))
            {
                let src_id = src_ids
                    .iter()
                    .copied()
                    .find(|&id| index.nodes[id].sym.start_line == e.src_start_line)
                    .unwrap_or(src_ids[0]);
                let node = index.nodes[src_id];
                route_exposing_handlers
                    .entry(e.dst_symbol.clone())
                    .or_default()
                    .push(node);
                if let Some(stripped) = strip_route_method(&e.dst_symbol) {
                    route_exposing_handlers
                        .entry(stripped)
                        .or_default()
                        .push(node);
                }
            }
        }
    }

    bfs_upstream(
        store,
        &graph,
        &index,
        &mut imports,
        &all_snapshot_edges,
        sym_query,
        &targets,
        &target_key_set,
        hops,
        opts.min_confidence,
        &mut upstream_callers,
        &mut implementations,
        &mut covering_tests,
        &mut config_links,
    )?;

    bfs_downstream(
        store,
        &graph,
        &index,
        &mut imports,
        &targets,
        &target_key_set,
        hops,
        opts.min_confidence,
        &route_exposing_handlers,
        &mut downstream_callees,
        &mut implementations,
        &mut config_links,
    )?;

    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());
    for group in [
        &mut upstream_callers,
        &mut downstream_callees,
        &mut implementations,
        &mut covering_tests,
        &mut config_links,
    ] {
        for h in group.iter_mut() {
            h.is_dirty = !h.path.is_empty() && graph.snapshot.dirty_paths.contains(&h.path);
            h.incoming_fan_in = *incoming_fan_in
                .get(&h.symbol_name)
                .or_else(|| incoming_fan_in.get(bare_symbol_name(&h.symbol_name)))
                .unwrap_or(&0);
        }
        dedup_and_sort_blast_hits(group);
        if path_filter.is_some() || kind_filter.is_some() {
            group.retain(|h| {
                path_filter.as_ref().is_none_or(|pf| pf.matches(&h.path))
                    && kind_filter.as_ref().is_none_or(|kf| kf.matches(&h.kind))
            });
        }
    }

    sort_hits_by_centrality(&mut upstream_callers);
    sort_hits_by_centrality(&mut downstream_callees);
    let total_callers = upstream_callers.len();
    let total_callees = downstream_callees.len();
    let truncated = if opts.caller_limit > 0 {
        let t = total_callers > opts.caller_limit || total_callees > opts.caller_limit;
        upstream_callers.truncate(opts.caller_limit);
        downstream_callees.truncate(opts.caller_limit);
        t
    } else {
        false
    };

    let tokens_used = if opts.include_source {
        attach_inline_sources(
            repo,
            &graph,
            &mut blob_cache,
            opts.max_tokens,
            opts.max_source_lines,
            opts.full_body,
            &mut target_symbols,
            [
                &mut upstream_callers,
                &mut downstream_callees,
                &mut implementations,
                &mut covering_tests,
                &mut config_links,
            ],
        )
    } else {
        0
    };

    graph.checkpoint_if_needed(store);
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(BlastReport {
        symbol: symbol.to_string(),
        rev: graph.snapshot.label,
        hops,
        min_confidence: opts.min_confidence,
        elapsed_ms,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        total_callers,
        total_callees,
        truncated,
        target_symbols,
        upstream_callers,
        downstream_callees,
        implementations,
        covering_tests,
        config_links,
    })
}

#[allow(clippy::too_many_arguments)]
fn bfs_upstream(
    store: &Store,
    graph: &SnapshotGraph,
    index: &SymbolIndex<'_>,
    imports: &mut ImportAdjacency,
    all_snapshot_edges: &[StoredEdge],
    sym_query: &str,
    targets: &[SymNode<'_>],
    target_key_set: &HashSet<(String, String, usize)>,
    hops: usize,
    min_confidence: f32,
    upstream_callers: &mut Vec<BlastEdgeHit>,
    implementations: &mut Vec<BlastEdgeHit>,
    covering_tests: &mut Vec<BlastEdgeHit>,
    config_links: &mut Vec<BlastEdgeHit>,
) -> Result<()> {
    let mut up_visited: HashSet<String> = HashSet::new();
    let mut up_queue: VecDeque<(String, Vec<SymNode<'_>>)> = VecDeque::new();
    up_queue.push_back((sym_query.to_string(), targets.to_vec()));
    up_visited.insert(sym_query.to_string());

    for hop in 1..=hops {
        if up_queue.is_empty() {
            break;
        }
        let level_items: Vec<(String, Vec<SymNode<'_>>)> = up_queue.drain(..).collect();
        let mut dst_names: Vec<String> = Vec::new();
        let mut dst_to_targets: HashMap<String, Vec<SymNode<'_>>> = HashMap::new();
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
            if hop == 1 && !qtargets.is_empty() {
                let committed_src: Vec<(String, String)> = qtargets
                    .iter()
                    .filter(|qt| !graph.snapshot.dirty_blobs.contains_key(qt.oid))
                    .map(|qt| (qt.oid.to_string(), qt.sym.symbol_name.clone()))
                    .collect();
                let mut outgoing = store.get_edges_by_src(&committed_src)?;
                for qt in qtargets {
                    if let Some(edges) = graph.parsed.ephemeral_edges.get(qt.oid) {
                        for e in edges {
                            if e.src_symbol == qt.sym.symbol_name {
                                outgoing.push(e.clone());
                            }
                        }
                    }
                }
                for e in outgoing {
                    if e.edge_kind == crate::ast::EdgeKind::ExposesRoute {
                        aliases.push(e.dst_symbol.clone());
                        if let Some(stripped) = strip_route_method(&e.dst_symbol) {
                            aliases.push(stripped);
                        }
                    }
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

        let mut incoming = store.get_edges_by_dst(&dst_names, &graph.committed_oid_set)?;
        for edges in graph.parsed.ephemeral_edges.values() {
            for e in edges {
                if dst_set.contains(e.dst_symbol.as_str()) {
                    incoming.push(e.clone());
                }
            }
        }
        if hop == 1 {
            for e in all_snapshot_edges {
                if e.edge_kind == crate::ast::EdgeKind::ReferencesUrl
                    && !dst_set.contains(e.dst_symbol.as_str())
                    && url_matches_target(&e.dst_symbol, sym_query)
                {
                    incoming.push(e.clone());
                }
            }
        }

        for edge in incoming {
            let Some(src_path) = graph
                .oid_to_path
                .get(edge.blob_oid.as_str())
                .map(String::as_str)
            else {
                continue;
            };
            let src_entry = graph
                .parsed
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
            let bare_unique = index.by_bare.get(bare_dst).is_some_and(|v| v.len() == 1);
            let exact_match = matching_targets.iter().any(|t| {
                t.sym.symbol_name == edge.dst_symbol
                    || strip_generic_args(&t.sym.symbol_name) == edge.dst_symbol
            });
            let mut imported_match = false;
            let mut all_bare_collisions = !matching_targets.is_empty();
            for t in matching_targets {
                let imp = imports.caller_imports_target(&edge.blob_oid, src_path, t.path);
                if imp {
                    imported_match = true;
                }
                if !is_unimported_bare_method_collision(&edge.dst_symbol, t, src_path, imp) {
                    all_bare_collisions = false;
                }
            }

            let conf = if edge.edge_kind != crate::ast::EdgeKind::Calls {
                edge.confidence
            } else if all_bare_collisions {
                0.45_f32.min(edge.confidence)
            } else if exact_match || bare_unique || imported_match {
                1.0_f32.min(edge.confidence)
            } else {
                0.75_f32.min(edge.confidence)
            };

            if conf < min_confidence {
                continue;
            }

            let target_has_prod =
                matching_targets.is_empty() || matching_targets.iter().any(|t| !t.is_test);

            match edge.edge_kind {
                crate::ast::EdgeKind::Calls => {
                    if src_is_test && target_has_prod {
                        covering_tests.push(BlastEdgeHit {
                            symbol_name: edge.src_symbol,
                            kind: src_kind,
                            path: src_path.to_string(),
                            start_line: src_start,
                            end_line: src_end,
                            edge_kind: "tested_by".to_string(),
                            hop,
                            confidence: conf,
                            is_test: true,
                            is_dirty: false,
                            incoming_fan_in: 0,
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
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                        if hop < hops && up_visited.insert(edge.src_symbol.clone()) {
                            let next_entries = index
                                .by_exact
                                .get(&edge.src_symbol)
                                .map(|ids| ids.iter().map(|&id| index.nodes[id]).collect())
                                .unwrap_or_default();
                            up_queue.push_back((edge.src_symbol, next_entries));
                        }
                    }
                }
                crate::ast::EdgeKind::Implements | crate::ast::EdgeKind::Configures => {
                    let (label, target_vec) = if edge.edge_kind == crate::ast::EdgeKind::Implements
                    {
                        ("implemented_by", &mut *implementations)
                    } else {
                        ("configured_by", &mut *config_links)
                    };
                    target_vec.push(BlastEdgeHit {
                        symbol_name: edge.src_symbol,
                        kind: src_kind,
                        path: src_path.to_string(),
                        start_line: src_start,
                        end_line: src_end,
                        edge_kind: label.to_string(),
                        hop,
                        confidence: conf,
                        is_test: src_is_test,
                        is_dirty: false,
                        incoming_fan_in: 0,
                        source: None,
                    });
                }
                crate::ast::EdgeKind::ReadsEnv
                | crate::ast::EdgeKind::ExposesRoute
                | crate::ast::EdgeKind::CallsRoute
                | crate::ast::EdgeKind::QueriesTable => {
                    config_links.push(BlastEdgeHit {
                        symbol_name: edge.src_symbol.clone(),
                        kind: src_kind,
                        path: src_path.to_string(),
                        start_line: src_start,
                        end_line: src_end,
                        edge_kind: edge.edge_kind.as_str().to_string(),
                        hop,
                        confidence: conf,
                        is_test: src_is_test,
                        is_dirty: false,
                        incoming_fan_in: 0,
                        source: None,
                    });
                    if hop < hops && up_visited.insert(edge.src_symbol.clone()) {
                        let next_entries = index
                            .by_exact
                            .get(&edge.src_symbol)
                            .map(|ids| ids.iter().map(|&id| index.nodes[id]).collect())
                            .unwrap_or_default();
                        up_queue.push_back((edge.src_symbol, next_entries));
                    }
                }
                crate::ast::EdgeKind::ReferencesUrl => {
                    if src_is_test && target_has_prod {
                        covering_tests.push(BlastEdgeHit {
                            symbol_name: edge.src_symbol.clone(),
                            kind: src_kind,
                            path: src_path.to_string(),
                            start_line: src_start,
                            end_line: src_end,
                            edge_kind: "references_url".to_string(),
                            hop,
                            confidence: conf,
                            is_test: true,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                    } else {
                        upstream_callers.push(BlastEdgeHit {
                            symbol_name: edge.src_symbol.clone(),
                            kind: src_kind,
                            path: src_path.to_string(),
                            start_line: src_start,
                            end_line: src_end,
                            edge_kind: "references_url".to_string(),
                            hop,
                            confidence: conf,
                            is_test: src_is_test,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                        if hop < hops && up_visited.insert(edge.src_symbol.clone()) {
                            let next_entries = index
                                .by_exact
                                .get(&edge.src_symbol)
                                .map(|ids| ids.iter().map(|&id| index.nodes[id]).collect())
                                .unwrap_or_default();
                            up_queue.push_back((edge.src_symbol, next_entries));
                        }
                    }
                }
                crate::ast::EdgeKind::TestedBy => {}
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bfs_downstream(
    store: &Store,
    graph: &SnapshotGraph,
    index: &SymbolIndex<'_>,
    imports: &mut ImportAdjacency,
    targets: &[SymNode<'_>],
    target_key_set: &HashSet<(String, String, usize)>,
    hops: usize,
    min_confidence: f32,
    route_exposing_handlers: &HashMap<String, Vec<SymNode<'_>>>,
    downstream_callees: &mut Vec<BlastEdgeHit>,
    implementations: &mut Vec<BlastEdgeHit>,
    config_links: &mut Vec<BlastEdgeHit>,
) -> Result<()> {
    let mut down_visited: HashSet<(String, String)> = HashSet::new();
    let mut down_queue: VecDeque<SymNode<'_>> = VecDeque::new();
    for &t in targets {
        let key = (t.oid.to_string(), t.sym.symbol_name.clone());
        if down_visited.insert(key) {
            down_queue.push_back(t);
        }
    }

    for hop in 1..=hops {
        if down_queue.is_empty() {
            break;
        }
        let level_entries: Vec<SymNode<'_>> = down_queue.drain(..).collect();
        let mut committed_src_keys: Vec<(String, String)> = Vec::new();
        let mut dirty_src_set: HashMap<&str, HashSet<&str>> = HashMap::new();
        for e in &level_entries {
            if graph.snapshot.dirty_blobs.contains_key(e.oid) {
                dirty_src_set
                    .entry(e.oid)
                    .or_default()
                    .insert(e.sym.symbol_name.as_str());
            } else {
                committed_src_keys.push((e.oid.to_string(), e.sym.symbol_name.clone()));
            }
        }
        let src_lookup: HashMap<(String, String), SymNode<'_>> = level_entries
            .iter()
            .map(|e| ((e.oid.to_string(), e.sym.symbol_name.clone()), *e))
            .collect();

        let mut outgoing = store.get_edges_by_src(&committed_src_keys)?;
        for (oid, syms) in dirty_src_set {
            if let Some(edges) = graph.parsed.ephemeral_edges.get(oid) {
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
            let exact_cands = index.by_exact.get(&edge.dst_symbol);
            let bare_cands = index.by_bare.get(bare_symbol_name(&edge.dst_symbol));

            match edge.edge_kind {
                crate::ast::EdgeKind::Calls => {
                    let resolved: Vec<(SymNode<'_>, f32)> = if let Some(ids) = exact_cands {
                        ids.iter()
                            .map(|&id| (index.nodes[id], 1.0_f32.min(edge.confidence)))
                            .collect()
                    } else if let Some(ids) = bare_cands {
                        ids.iter()
                            .map(|&id| {
                                let c = index.nodes[id];
                                let imported =
                                    imports.caller_imports_target(&edge.blob_oid, src_path, c.path);
                                let conf = if is_unimported_bare_method_collision(
                                    &edge.dst_symbol,
                                    &c,
                                    src_path,
                                    imported,
                                ) {
                                    0.45_f32.min(edge.confidence)
                                } else if ids.len() == 1 || imported {
                                    1.0_f32.min(edge.confidence)
                                } else {
                                    0.75_f32.min(edge.confidence)
                                };
                                (c, conf)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                    for (dst_entry, conf) in resolved {
                        if conf < min_confidence {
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
                            is_dirty: false,
                            incoming_fan_in: 0,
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
                crate::ast::EdgeKind::Implements | crate::ast::EdgeKind::Configures => {
                    let (fallback_kind, target_vec) =
                        if edge.edge_kind == crate::ast::EdgeKind::Implements {
                            ("trait", &mut *implementations)
                        } else {
                            ("config_key", &mut *config_links)
                        };
                    let resolved = exact_cands
                        .or(bare_cands)
                        .and_then(|v| v.first())
                        .map(|&id| index.nodes[id]);
                    let (kind, path, sl, el, is_t) = match resolved {
                        Some(d) => (
                            d.sym.kind.clone(),
                            d.path.to_string(),
                            d.sym.start_line,
                            d.sym.end_line,
                            d.is_test,
                        ),
                        None => (fallback_kind.to_string(), String::new(), 0, 0, false),
                    };
                    if edge.confidence >= min_confidence {
                        target_vec.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol,
                            kind,
                            path,
                            start_line: sl,
                            end_line: el,
                            edge_kind: edge.edge_kind.as_str().to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: is_t,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                    }
                }
                crate::ast::EdgeKind::ReadsEnv
                | crate::ast::EdgeKind::ExposesRoute
                | crate::ast::EdgeKind::CallsRoute
                | crate::ast::EdgeKind::QueriesTable => {
                    let contract_kind = match edge.edge_kind {
                        crate::ast::EdgeKind::ReadsEnv => "env_var",
                        crate::ast::EdgeKind::ExposesRoute | crate::ast::EdgeKind::CallsRoute => {
                            "route"
                        }
                        crate::ast::EdgeKind::QueriesTable => "table",
                        _ => "contract",
                    };
                    if edge.confidence >= min_confidence {
                        config_links.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol.clone(),
                            kind: contract_kind.to_string(),
                            path: String::new(),
                            start_line: 0,
                            end_line: 0,
                            edge_kind: edge.edge_kind.as_str().to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: false,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                        if edge.edge_kind == crate::ast::EdgeKind::CallsRoute {
                            let handlers = route_exposing_handlers
                                .get(&edge.dst_symbol)
                                .or_else(|| {
                                    strip_route_method(&edge.dst_symbol)
                                        .and_then(|s| route_exposing_handlers.get(&s))
                                });
                            if let Some(hs) = handlers {
                                for &dst_entry in hs {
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
                                        edge_kind: "calls_route".to_string(),
                                        hop,
                                        confidence: edge.confidence,
                                        is_test: dst_entry.is_test,
                                        is_dirty: false,
                                        incoming_fan_in: 0,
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
                        }
                    }
                }
                crate::ast::EdgeKind::ReferencesUrl => {
                    if edge.confidence >= min_confidence {
                        config_links.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol.clone(),
                            kind: "url".to_string(),
                            path: src_path.to_string(),
                            start_line: edge.src_start_line,
                            end_line: edge.src_start_line,
                            edge_kind: "references_url".to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: false,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                        downstream_callees.push(BlastEdgeHit {
                            symbol_name: edge.dst_symbol.clone(),
                            kind: "url".to_string(),
                            path: src_path.to_string(),
                            start_line: edge.src_start_line,
                            end_line: edge.src_start_line,
                            edge_kind: "references_url".to_string(),
                            hop,
                            confidence: edge.confidence,
                            is_test: false,
                            is_dirty: false,
                            incoming_fan_in: 0,
                            source: None,
                        });
                    }
                }
                crate::ast::EdgeKind::TestedBy => {}
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attach_inline_sources(
    repo: &GitRepo,
    graph: &SnapshotGraph,
    blob_cache: &mut HashMap<String, Vec<u8>>,
    max_tokens: usize,
    max_source_lines: usize,
    full_body: bool,
    target_symbols: &mut [BlastTargetSymbol],
    groups: [&mut Vec<BlastEdgeHit>; 5],
) -> usize {
    let budget = if max_tokens == 0 { 4000 } else { max_tokens };
    let mut tokens_used = 0usize;
    let mut path_to_oid: HashMap<&str, &str> = HashMap::with_capacity(graph.snapshot.blobs.len());
    for b in &graph.snapshot.blobs {
        path_to_oid.insert(b.path.as_str(), b.oid.as_str());
    }
    for t in target_symbols {
        if let Some(&oid) = path_to_oid.get(t.path.as_str()) {
            t.source = extract_source_with_budget(
                repo,
                &graph.snapshot.dirty_blobs,
                blob_cache,
                oid,
                t.start_line,
                t.end_line,
                &mut tokens_used,
                budget,
                max_source_lines,
                full_body,
            );
        }
    }
    for group in groups {
        for h in group.iter_mut() {
            if h.path.is_empty() || h.start_line == 0 {
                continue;
            }
            if let Some(&oid) = path_to_oid.get(h.path.as_str()) {
                h.source = extract_source_with_budget(
                    repo,
                    &graph.snapshot.dirty_blobs,
                    blob_cache,
                    oid,
                    h.start_line,
                    h.end_line,
                    &mut tokens_used,
                    budget,
                    max_source_lines,
                    full_body,
                );
            }
        }
    }
    tokens_used
}

fn strip_route_method(route: &str) -> Option<String> {
    let rest = route.strip_prefix("route:")?;
    let (_, path) = rest.split_once(' ')?;
    if path.starts_with('/') {
        Some(format!("route:{path}"))
    } else {
        None
    }
}

fn sort_hits_by_centrality(hits: &mut [BlastEdgeHit]) {
    hits.sort_by(|a, b| {
        b.is_dirty
            .cmp(&a.is_dirty)
            .then_with(|| a.hop.cmp(&b.hop))
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| b.incoming_fan_in.cmp(&a.incoming_fan_in))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.start_line.cmp(&b.start_line))
            .then_with(|| a.symbol_name.cmp(&b.symbol_name))
    });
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
    let graph = SnapshotGraph::load(
        repo,
        store,
        opts.rev.as_deref(),
        opts.worktree,
        opts.no_worktree,
    )?;
    let tree_blobs = &graph.snapshot.blobs;
    let index = SymbolIndex::build(tree_blobs, &graph.parsed.symbols_by_oid);

    let start_ids = index.resolve(from_symbol, false);
    let end_ids: HashSet<usize> = index.resolve(to_symbol, false).into_iter().collect();

    #[derive(Clone)]
    struct GraphStep {
        to: usize,
        edge_kind: String,
        confidence: f32,
    }

    let mut all_edges = store.get_edges_for_blobs(&graph.committed_oids)?;
    for edges in graph.parsed.ephemeral_edges.values() {
        all_edges.extend(edges.iter().cloned());
    }

    let mut imports = ImportAdjacency::load(store, &graph)?;
    let mut adj: Vec<Vec<GraphStep>> = vec![Vec::new(); index.nodes.len()];
    let mut impls_by_trait: HashMap<String, Vec<usize>> = HashMap::new();
    let mut route_exposing: HashMap<String, Vec<usize>> = HashMap::new();
    let mut route_callers: Vec<(usize, String, f32)> = Vec::new();
    let path_filter = PathFilter::new(opts.path.as_deref());
    let kind_filter = KindFilter::new(opts.kind.as_deref());

    for edge in &all_edges {
        if edge.confidence < opts.min_confidence
            || !matches!(
                edge.edge_kind,
                crate::ast::EdgeKind::Calls
                    | crate::ast::EdgeKind::Implements
                    | crate::ast::EdgeKind::Configures
                    | crate::ast::EdgeKind::ExposesRoute
                    | crate::ast::EdgeKind::CallsRoute
            )
        {
            continue;
        }
        let Some(src_ids) = index
            .by_oid_sym
            .get(&(edge.blob_oid.as_str(), edge.src_symbol.as_str()))
        else {
            continue;
        };
        let src_id = src_ids
            .iter()
            .copied()
            .find(|&id| index.nodes[id].sym.start_line == edge.src_start_line)
            .unwrap_or(src_ids[0]);

        if edge.edge_kind == crate::ast::EdgeKind::ExposesRoute {
            route_exposing
                .entry(edge.dst_symbol.clone())
                .or_default()
                .push(src_id);
            if let Some(stripped) = strip_route_method(&edge.dst_symbol) {
                route_exposing.entry(stripped).or_default().push(src_id);
            }
            continue;
        }
        if edge.edge_kind == crate::ast::EdgeKind::CallsRoute {
            route_callers.push((src_id, edge.dst_symbol.clone(), edge.confidence));
            continue;
        }

        if let Some(ref pf) = path_filter {
            if !pf.matches(index.nodes[src_id].path) {
                continue;
            }
        }

        if edge.edge_kind == crate::ast::EdgeKind::Implements {
            impls_by_trait
                .entry(edge.dst_symbol.clone())
                .or_default()
                .push(src_id);
        }

        let exact_hits = index.by_exact.get(&edge.dst_symbol);
        let used_bare_fallback = exact_hits.is_none();
        let dst_ids = exact_hits
            .or_else(|| index.by_bare.get(bare_symbol_name(&edge.dst_symbol)))
            .cloned()
            .unwrap_or_default();

        for dst_id in dst_ids {
            if dst_id == src_id {
                continue;
            }
            let path_ok = path_filter
                .as_ref()
                .is_none_or(|pf| pf.matches(index.nodes[dst_id].path));
            let kind_ok = kind_filter
                .as_ref()
                .is_none_or(|kf| kf.matches(&index.nodes[dst_id].sym.kind));
            if (!path_ok || !kind_ok) && !end_ids.contains(&dst_id) {
                continue;
            }
            let step_conf = if used_bare_fallback && edge.edge_kind == crate::ast::EdgeKind::Calls {
                let src_path = index.nodes[src_id].path;
                let imp = imports.caller_imports_target(
                    &edge.blob_oid,
                    src_path,
                    index.nodes[dst_id].path,
                );
                if is_unimported_bare_method_collision(
                    &edge.dst_symbol,
                    &index.nodes[dst_id],
                    src_path,
                    imp,
                ) {
                    0.45_f32.min(edge.confidence)
                } else {
                    edge.confidence
                }
            } else {
                edge.confidence
            };
            if step_conf < opts.min_confidence {
                continue;
            }
            adj[src_id].push(GraphStep {
                to: dst_id,
                edge_kind: edge.edge_kind.as_str().to_string(),
                confidence: step_conf,
            });
        }
    }

    // Allow trait -> concrete implementor traversal so dynamic dispatch chains can cross traits.
    for (trait_name, impl_ids) in impls_by_trait {
        if let Some(trait_nodes) = index
            .by_exact
            .get(&trait_name)
            .or_else(|| index.by_bare.get(bare_symbol_name(&trait_name)))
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

    // Bridge HTTP callers (`calls_route`) to route handlers (`exposes_route`).
    for (src_id, route_dst, conf) in route_callers {
        if let Some(ref pf) = path_filter {
            if !pf.matches(index.nodes[src_id].path) {
                continue;
            }
        }
        let handlers = route_exposing.get(&route_dst).or_else(|| {
            strip_route_method(&route_dst).and_then(|s| route_exposing.get(&s))
        });
        if let Some(hs) = handlers {
            for &dst_id in hs {
                if src_id != dst_id {
                    adj[src_id].push(GraphStep {
                        to: dst_id,
                        edge_kind: "calls_route".to_string(),
                        confidence: conf,
                    });
                }
            }
        }
    }

    let bfs_path = |adj_list: &[Vec<GraphStep>]| -> Option<Vec<(usize, GraphStep)>> {
        if start_ids.is_empty() || end_ids.is_empty() {
            return None;
        }
        let mut parent: Vec<Option<(usize, GraphStep)>> = vec![None; index.nodes.len()];
        let mut depth = vec![usize::MAX; index.nodes.len()];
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
        for b in tree_blobs {
            let Some(src_file_nodes) = index.by_path_nodes.get(b.path.as_str()) else {
                continue;
            };
            let Some(&rep_src) = src_file_nodes.first() else {
                continue;
            };
            let nbr_files: Vec<String> = imports
                .neighbors_for(&b.oid, &b.path)
                .iter()
                .cloned()
                .collect();
            for nbr_path in nbr_files {
                if let Some(dst_file_nodes) = index.by_path_nodes.get(nbr_path.as_str()) {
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

    let mut blob_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let max_tokens = if opts.max_tokens == 0 {
        4000
    } else {
        opts.max_tokens
    };
    let mut tokens_used = 0usize;
    let mut node_sources: HashMap<usize, Option<String>> = HashMap::new();

    let (found, hops) = match path_steps {
        Some(chain) => {
            let mut out = Vec::with_capacity(chain.len());
            for (idx, (from_id, step)) in chain.into_iter().enumerate() {
                let u = &index.nodes[from_id];
                let v = &index.nodes[step.to];
                let mut get_src = |nid: usize, node: &SymNode<'_>| -> Option<String> {
                    if !opts.include_source {
                        return None;
                    }
                    if let Some(cached) = node_sources.get(&nid) {
                        return cached.clone();
                    }
                    let s = extract_source_with_budget(
                        repo,
                        &graph.snapshot.dirty_blobs,
                        &mut blob_cache,
                        node.oid,
                        node.sym.start_line,
                        node.sym.end_line,
                        &mut tokens_used,
                        max_tokens,
                        opts.max_source_lines,
                        opts.full_body,
                    );
                    node_sources.insert(nid, s.clone());
                    s
                };
                let from_source = get_src(from_id, u);
                let to_source = get_src(step.to, v);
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

    graph.checkpoint_if_needed(store);
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(TracePathReport {
        from_symbol: from_symbol.to_string(),
        to_symbol: to_symbol.to_string(),
        rev: graph.snapshot.label,
        max_hops,
        min_confidence: opts.min_confidence,
        found,
        hop_count: hops.len(),
        elapsed_ms,
        source_tokens_used: opts.include_source.then_some(tokens_used),
        hops,
    })
}

pub(crate) struct RiskTraceResult {
    pub direct_callers: Vec<CompactEdgeRef>,
    pub covering_tests: Vec<CompactEdgeRef>,
    pub transitive_caller_count: usize,
}

fn to_compact_ref(h: &BlastEdgeHit) -> CompactEdgeRef {
    CompactEdgeRef {
        symbol_name: h.symbol_name.clone(),
        kind: h.kind.clone(),
        path: h.path.clone(),
        start_line: h.start_line,
        end_line: h.end_line,
        edge_kind: h.edge_kind.clone(),
        confidence: h.confidence,
    }
}

/// Compute 1-hop compact traces (`callers`, `callees`, `implementations`, `covering_tests`)
/// for a batch of `(path, symbol_name, start_line)` targets in one snapshot load.
pub(crate) fn compute_batch_1hop_traces(
    repo: &GitRepo,
    store: &mut Store,
    rev: Option<&str>,
    worktree: bool,
    no_worktree: bool,
    targets: &[(String, String, usize)],
    per_group_limit: usize,
) -> Result<Vec<InlineTrace1Hop>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let graph = SnapshotGraph::load(repo, store, rev, worktree, no_worktree)?;
    let index = SymbolIndex::build(&graph.snapshot.blobs, &graph.parsed.symbols_by_oid);
    let mut all_edges = store.get_edges_for_blobs(&graph.committed_oids)?;
    for edges in graph.parsed.ephemeral_edges.values() {
        all_edges.extend(edges.iter().cloned());
    }
    let mut incoming_fan_in: HashMap<String, usize> = HashMap::new();
    let mut route_exposing_handlers: HashMap<String, Vec<SymNode<'_>>> = HashMap::new();
    for e in &all_edges {
        if matches!(
            e.edge_kind,
            crate::ast::EdgeKind::Calls | crate::ast::EdgeKind::Implements
        ) {
            *incoming_fan_in.entry(e.dst_symbol.clone()).or_insert(0) += 1;
            let bare = bare_symbol_name(&e.dst_symbol);
            if bare != e.dst_symbol {
                *incoming_fan_in.entry(bare.to_string()).or_insert(0) += 1;
            }
        } else if e.edge_kind == crate::ast::EdgeKind::ExposesRoute {
            if let Some(src_ids) = index
                .by_oid_sym
                .get(&(e.blob_oid.as_str(), e.src_symbol.as_str()))
            {
                let src_id = src_ids
                    .iter()
                    .copied()
                    .find(|&id| index.nodes[id].sym.start_line == e.src_start_line)
                    .unwrap_or(src_ids[0]);
                route_exposing_handlers
                    .entry(e.dst_symbol.clone())
                    .or_default()
                    .push(index.nodes[src_id]);
            }
        }
    }
    let mut imports = ImportAdjacency::load(store, &graph)?;
    let mut out = Vec::with_capacity(targets.len());

    for (t_path, t_sym, t_start) in targets {
        let mut t_nodes: Vec<SymNode<'_>> = index
            .resolve(t_sym, true)
            .into_iter()
            .map(|id| index.nodes[id])
            .filter(|n| n.path == t_path && (*t_start == 0 || n.sym.start_line == *t_start))
            .collect();
        if t_nodes.is_empty() {
            t_nodes = index
                .resolve(t_sym, true)
                .into_iter()
                .map(|id| index.nodes[id])
                .collect();
        }
        let target_key_set: HashSet<(String, String, usize)> = t_nodes
            .iter()
            .map(|t| {
                (
                    t.oid.to_string(),
                    t.sym.symbol_name.clone(),
                    t.sym.start_line,
                )
            })
            .collect();

        let mut callers = Vec::new();
        let mut callees = Vec::new();
        let mut impls = Vec::new();
        let mut tests = Vec::new();
        let mut cfg = Vec::new();

        bfs_upstream(
            store,
            &graph,
            &index,
            &mut imports,
            &all_edges,
            t_sym,
            &t_nodes,
            &target_key_set,
            1,
            0.7,
            &mut callers,
            &mut impls,
            &mut tests,
            &mut cfg,
        )?;
        bfs_downstream(
            store,
            &graph,
            &index,
            &mut imports,
            &t_nodes,
            &target_key_set,
            1,
            0.7,
            &route_exposing_handlers,
            &mut callees,
            &mut impls,
            &mut cfg,
        )?;

        for grp in [&mut callers, &mut callees, &mut impls, &mut tests] {
            for h in grp.iter_mut() {
                h.is_dirty = !h.path.is_empty() && graph.snapshot.dirty_paths.contains(&h.path);
                h.incoming_fan_in = *incoming_fan_in
                    .get(&h.symbol_name)
                    .or_else(|| incoming_fan_in.get(bare_symbol_name(&h.symbol_name)))
                    .unwrap_or(&0);
            }
            dedup_and_sort_blast_hits(grp);
            sort_hits_by_centrality(grp);
            grp.truncate(per_group_limit);
        }

        out.push(InlineTrace1Hop {
            callers: callers.iter().map(to_compact_ref).collect(),
            callees: callees.iter().map(to_compact_ref).collect(),
            implementations: impls.iter().map(to_compact_ref).collect(),
            covering_tests: tests.iter().map(to_compact_ref).collect(),
        });
    }

    graph.checkpoint_if_needed(store);
    Ok(out)
}

/// Compute 1-hop direct callers + 1-or-2-hop covering tests and transitive caller counts for drift/check.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_batch_risk_traces(
    repo: &GitRepo,
    store: &mut Store,
    rev: Option<&str>,
    worktree: bool,
    no_worktree: bool,
    targets: &[(String, String, usize)],
    hops: usize,
    per_group_limit: usize,
) -> Result<Vec<RiskTraceResult>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let graph = SnapshotGraph::load(repo, store, rev, worktree, no_worktree)?;
    let index = SymbolIndex::build(&graph.snapshot.blobs, &graph.parsed.symbols_by_oid);
    let mut all_edges = store.get_edges_for_blobs(&graph.committed_oids)?;
    for edges in graph.parsed.ephemeral_edges.values() {
        all_edges.extend(edges.iter().cloned());
    }
    let mut incoming_fan_in: HashMap<String, usize> = HashMap::new();
    for e in &all_edges {
        if matches!(
            e.edge_kind,
            crate::ast::EdgeKind::Calls | crate::ast::EdgeKind::Implements
        ) {
            *incoming_fan_in.entry(e.dst_symbol.clone()).or_insert(0) += 1;
        }
    }
    let mut imports = ImportAdjacency::load(store, &graph)?;
    let mut out = Vec::with_capacity(targets.len());

    for (t_path, t_sym, t_start) in targets {
        let mut t_nodes: Vec<SymNode<'_>> = index
            .resolve(t_sym, true)
            .into_iter()
            .map(|id| index.nodes[id])
            .filter(|n| n.path == t_path && (*t_start == 0 || n.sym.start_line == *t_start))
            .collect();
        if t_nodes.is_empty() {
            t_nodes = index
                .resolve(t_sym, true)
                .into_iter()
                .map(|id| index.nodes[id])
                .collect();
        }
        let target_key_set: HashSet<(String, String, usize)> = t_nodes
            .iter()
            .map(|t| {
                (
                    t.oid.to_string(),
                    t.sym.symbol_name.clone(),
                    t.sym.start_line,
                )
            })
            .collect();

        let mut callers = Vec::new();
        let mut impls = Vec::new();
        let mut tests = Vec::new();
        let mut cfg = Vec::new();

        bfs_upstream(
            store,
            &graph,
            &index,
            &mut imports,
            &all_edges,
            t_sym,
            &t_nodes,
            &target_key_set,
            hops.clamp(1, 3),
            0.7,
            &mut callers,
            &mut impls,
            &mut tests,
            &mut cfg,
        )?;

        for grp in [&mut callers, &mut tests] {
            for h in grp.iter_mut() {
                h.is_dirty = !h.path.is_empty() && graph.snapshot.dirty_paths.contains(&h.path);
                h.incoming_fan_in = *incoming_fan_in
                    .get(&h.symbol_name)
                    .or_else(|| incoming_fan_in.get(bare_symbol_name(&h.symbol_name)))
                    .unwrap_or(&0);
            }
            dedup_and_sort_blast_hits(grp);
        }

        let transitive_caller_count = callers.len();
        let mut direct_only: Vec<BlastEdgeHit> = callers
            .iter()
            .filter(|h| h.hop == 1)
            .cloned()
            .collect();
        if direct_only.is_empty() {
            direct_only = callers.clone();
        }
        sort_hits_by_centrality(&mut direct_only);
        direct_only.truncate(per_group_limit);

        sort_hits_by_centrality(&mut tests);
        let test_refs: Vec<CompactEdgeRef> = tests
            .iter()
            .take(per_group_limit)
            .map(to_compact_ref)
            .collect();

        out.push(RiskTraceResult {
            direct_callers: direct_only.iter().map(to_compact_ref).collect(),
            covering_tests: test_refs,
            transitive_caller_count,
        });
    }

    graph.checkpoint_if_needed(store);
    Ok(out)
}
