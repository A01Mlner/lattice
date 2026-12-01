use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::drift::{
    ensure_bootstrapped_store, run_drift_with_filters, run_map, run_query,
    run_raw_query_with_options, run_trace_path, run_trace_radial, BlastOptions, DriftOptions,
    MapOptions, QueryOptions, TracePathOptions,
};
use crate::embed::{default_embedder, DeterministicFeatureHasherEmbedder, Embedder};
use crate::git::GitRepo;
use crate::store::{rows_as_json_objects, Store};

#[derive(Deserialize)]
struct RpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Serialize)]
struct RpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<RpcError>,
}

#[derive(Serialize)]
struct RpcError {
    code: i64,
    message: String,
}

impl RpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

struct McpSession {
    default_repo_path: PathBuf,
    cached_repo: Option<(PathBuf, GitRepo, Store)>,
    embedder: Option<Box<dyn Embedder>>,
}

impl McpSession {
    fn new(default_repo_path: &Path) -> Self {
        Self {
            default_repo_path: default_repo_path.to_path_buf(),
            cached_repo: None,
            embedder: None,
        }
    }

    fn repo_and_store(&mut self, repo_path: &Path) -> Result<(&GitRepo, &mut Store)> {
        let key = std::fs::canonicalize(repo_path).unwrap_or_else(|_| repo_path.to_path_buf());
        let needs_reopen = self
            .cached_repo
            .as_ref()
            .is_none_or(|(cached_key, _, _)| cached_key != &key);
        if needs_reopen {
            let repo = GitRepo::open(repo_path)?;
            let (store, _) = ensure_bootstrapped_store(&repo)?;
            self.cached_repo = Some((key, repo, store));
        }
        let (_, repo, store) = self.cached_repo.as_mut().expect("cached_repo populated");
        Ok((repo, store))
    }

    fn repo_store_embedder(
        &mut self,
        repo_path: &Path,
    ) -> Result<(&GitRepo, &mut Store, &dyn Embedder)> {
        if self.embedder.is_none() {
            self.embedder = Some(default_embedder()?);
        }
        let _ = self.repo_and_store(repo_path)?;
        let embedder = self.embedder.as_deref().expect("embedder populated");
        let (_, repo, store) = self.cached_repo.as_mut().expect("cached_repo populated");
        Ok((repo, store, embedder))
    }
}

/// Run the synchronous stdio JSON-RPC 2.0 MCP server until EOF.
pub fn run_mcp_server(default_repo_path: &Path) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session = McpSession::new(default_repo_path);

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                write_json_line(
                    &mut out,
                    &RpcResponse::err(Value::Null, -32700, format!("Parse error: {e}")),
                )?;
                continue;
            }
        };

        // Notifications have no `id` and must not emit a response.
        let Some(id) = req.id.clone() else {
            continue;
        };

        let resp = dispatch_request(id, &req.method, &req.params, &mut session);
        write_json_line(&mut out, &resp)?;
    }

    Ok(())
}

fn write_json_line<W: Write>(out: &mut W, resp: &RpcResponse) -> Result<()> {
    serde_json::to_writer(&mut *out, resp)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn dispatch_request(
    id: Value,
    method: &str,
    params: &Value,
    session: &mut McpSession,
) -> RpcResponse {
    match method {
        "initialize" => {
            if let Ok(repo) = GitRepo::open(&session.default_repo_path) {
                let _ = ensure_bootstrapped_store(&repo);
            }
            RpcResponse::ok(
                id,
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "lattice", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
        }
        "ping" => RpcResponse::ok(id, json!({})),
        "tools/list" => RpcResponse::ok(id, tools_list_value()),
        "tools/call" => handle_tool_call(id, params, session),
        _ => RpcResponse::err(id, -32601, format!("Method not found: {method}")),
    }
}

fn snapshot_schema_props() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(
        "rev".into(),
        json!({
            "type": "string",
            "description": "Optional Git revision (defaults to HEAD + dirty worktree unless worktree=false)"
        }),
    );
    m.insert(
        "worktree".into(),
        json!({
            "type": "boolean",
            "description": "Overlay uncommitted working-tree files in memory (defaults to true when rev is omitted)"
        }),
    );
    m.insert(
        "repo_path".into(),
        json!({
            "type": "string",
            "description": "Path inside the target Git repository (default: server working repo)"
        }),
    );
    m
}

fn filter_schema_props() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(
        "path".into(),
        json!({
            "type": "string",
            "description": "Optional file path prefix filter"
        }),
    );
    m.insert(
        "kind".into(),
        json!({
            "type": "string",
            "description": "Optional comma-separated symbol kind filter (e.g. function,method,struct)"
        }),
    );
    m
}

fn source_schema_props() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(
        "include_source".into(),
        json!({
            "type": "boolean",
            "description": "Include exact symbol source code bodies from the active snapshot",
            "default": false
        }),
    );
    m.insert(
        "max_tokens".into(),
        json!({
            "type": "integer",
            "description": "Token budget (~bytes/4) for the MCP response and inline source snippets (default: 2500)",
            "default": 2500
        }),
    );
    m.insert(
        "max_source_lines".into(),
        json!({
            "type": "integer",
            "description": "Max lines per embedded symbol body when include_source=true (default: 60, 0 = unlimited)",
            "default": 60
        }),
    );
    m.insert(
        "full_body".into(),
        json!({
            "type": "boolean",
            "description": "Return full source bodies for symbols > 60 lines instead of compact signature/opening/closing trimming",
            "default": false
        }),
    );
    m
}

fn build_tool_schema(
    extra: Value,
    include_snapshot: bool,
    include_filters: bool,
    include_source: bool,
    required: &[&str],
) -> Value {
    let mut props = Map::new();
    if let Value::Object(map) = extra {
        props.extend(map);
    }
    if include_snapshot {
        props.extend(snapshot_schema_props());
    }
    if include_filters {
        props.extend(filter_schema_props());
    }
    if include_source {
        props.extend(source_schema_props());
    }
    let mut schema = json!({
        "type": "object",
        "properties": Value::Object(props),
    });
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}

fn tools_list_value() -> Value {
    json!({
        "tools": [
            {
                "name": "get_repo_overview",
                "description": "Repository architectural overview (< 15 ms): returns language counts, top modules/directories, hub symbols ranked by incoming calls+implements degree, main entrypoints, and largest untested production functions. Run FIRST when onboarding to an unfamiliar codebase.",
                "inputSchema": build_tool_schema(
                    json!({
                        "top": { "type": "integer", "description": "Max entries per section (default: 15)", "default": 15, "minimum": 1 },
                        "all_langs": { "type": "boolean", "description": "Include markdown/json/toml files in modules and untested sections", "default": false },
                        "include_tests": { "type": "boolean", "description": "Include test symbols and scripts/ or benches/ paths in hub_symbols and entrypoints", "default": false },
                        "max_tokens": { "type": "integer", "description": "Response token budget (~bytes/4, default: 2500)", "default": 2500, "minimum": 1 }
                    }),
                    true,
                    true,
                    false,
                    &[]
                )
            },
            {
                "name": "query_semantic_graph",
                "description": "Concept discovery, literal/regex search & bug localization: semantically search symbols (or scan tracked+worktree files with literal=true/regex=true), optionally scoped by path/kind, with inline source snippets and fused 1-hop callers/callees/implementations/covering_tests (include_trace=true by default) in a single turn.",
                "inputSchema": build_tool_schema(
                    json!({
                        "query": { "type": "string", "description": "Natural-language concept, exact literal pattern (literal=true), or regex (regex=true)" },
                        "top_k": { "type": "integer", "description": "Number of top matching symbols/lines to return (default: 10)", "default": 10, "minimum": 1 },
                        "include_trace": { "type": "boolean", "description": "Attach compact 1-hop callers, callees, implementations, and covering_tests to top hits (default: true)", "default": true },
                        "literal": { "type": "boolean", "description": "Run fast literal substring scan across all non-ignored files (.env*, YAML, TOML, SQL, MD, code) with enclosing AST symbol annotations", "default": false },
                        "regex": { "type": "boolean", "description": "Run regex line scan across all non-ignored files with enclosing AST symbol annotations", "default": false },
                        "no_tests": { "type": "boolean", "description": "Exclude test symbols from results", "default": false },
                        "include_tests": { "type": "boolean", "description": "Disable the 0.85x production-first ranking multiplier on test symbols", "default": false },
                        "full_index": { "type": "boolean", "description": "Embed all missing symbols instead of using two-stage cold retrieval", "default": false }
                    }),
                    true,
                    true,
                    true,
                    &["query"]
                )
            },
            {
                "name": "trace_symbols",
                "description": "Structural dependency & execution path tracing (< 5 ms): when only `symbol` is passed, returns 1-to-3 hop radial blast radius (callers, callees, implementations, covering tests, config/contract links including reads_env/exposes_route/calls_route/queries_table/references_url) ranked by dirty/fan-in centrality. Also accepts a bare host (`api.stripe.com`), `url:api.stripe.com`, or full URL to list all referencing functions/constants. When `to_symbol` is also passed, finds the shortest directed execution path between `symbol` and `to_symbol`.",
                "inputSchema": build_tool_schema(
                    json!({
                        "symbol": { "type": "string", "description": "Target symbol name, normalized URL, `url:<host>`, or bare host (`api.stripe.com`)" },
                        "to_symbol": { "type": "string", "description": "Optional destination symbol to compute shortest directed path BFS" },
                        "hops": { "type": "integer", "description": "Radial hop depth (1..=3, default: 2)", "default": 2, "minimum": 1, "maximum": 3 },
                        "max_hops": { "type": "integer", "description": "Maximum path hops when to_symbol is set (1..=10, default: 6)", "default": 6, "minimum": 1, "maximum": 10 },
                        "min_confidence": { "type": "number", "description": "Minimum edge confidence threshold (0.0..=1.0, default: 0.7)", "default": 0.7 },
                        "caller_limit": { "type": "integer", "description": "Maximum callers/callees returned before truncation (default: 15, 0 = unlimited)", "default": 15, "minimum": 0 }
                    }),
                    true,
                    true,
                    true,
                    &["symbol"]
                )
            },
            {
                "name": "get_semantic_drift",
                "description": "Behavioral change audit: compute AST-level semantic drift and cross-file symbol moves between two Git revisions or uncommitted worktree edits (`HEAD..WORKTREE` when rev_range is omitted and repo is dirty), attaching 1-hop direct_callers and covering_tests by default (include_trace=true) and optional risk flagging (risk=true).",
                "inputSchema": build_tool_schema(
                    json!({
                        "rev_range": { "type": "string", "description": "Optional Git revision range such as HEAD~5..HEAD or HEAD..WORKTREE" },
                        "top": { "type": "integer", "description": "Limit output to top N highest-drift entries" },
                        "no_tests": { "type": "boolean", "description": "Exclude test files from drift entries", "default": false },
                        "include_trace": { "type": "boolean", "description": "Attach 1-hop direct_callers and covering_tests to drifted symbols (default: true)", "default": true },
                        "risk": { "type": "boolean", "description": "Flag drifted production symbols with zero 2-hop test coverage or >= 5 transitive callers", "default": false },
                        "max_tokens": { "type": "integer", "description": "Response token budget (~bytes/4, default: 2500)", "default": 2500, "minimum": 1 }
                    }),
                    true,
                    true,
                    false,
                    &[]
                )
            },
            {
                "name": "query_structural_sql",
                "description": "Read-only structural SQLite analytics (< 5 ms): execute SELECT/WITH/EXPLAIN queries against .lattice/index.db using worktree-aware TEMP views:\n- v_symbols(path, language, blob_oid, symbol_name, kind, start_line, end_line, lines, raw_hash, norm_hash, is_test)\n- v_edges(path, language, blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence) -- edge_kind includes calls, implements, tested_by, configures, reads_env, exposes_route, calls_route, queries_table, references_url (confidence 1.0 in code strings, 0.85 in comments)\n- v_imports(path, language, blob_oid, import_target)\n- v_parsed_blobs(path, blob_oid, language, had_errors)\nExamples:\n1) SELECT path, symbol_name, lines FROM v_symbols WHERE is_test = 0 AND kind IN ('function','method') ORDER BY lines DESC LIMIT 15\n2) SELECT path, src_symbol, dst_symbol, confidence FROM v_edges WHERE edge_kind = 'references_url' AND dst_symbol LIKE '%api.stripe.com%'",
                "inputSchema": build_tool_schema(
                    json!({
                        "sql": { "type": "string", "description": "Read-only SQL query (SELECT/WITH/EXPLAIN) querying v_symbols, v_edges, v_imports, v_parsed_blobs, or TEMP.rev_files" },
                        "max_rows": { "type": "integer", "description": "Maximum rows to return before truncating (1..=5000, default: 200)", "default": 200, "minimum": 1, "maximum": 5000 }
                    }),
                    true,
                    false,
                    false,
                    &["sql"]
                )
            }
        ]
    })
}

fn decode_worktree_flags(worktree: Option<bool>) -> (bool, bool) {
    match worktree {
        Some(true) => (true, false),
        Some(false) => (false, true),
        None => (false, false),
    }
}

fn d_15() -> usize {
    15
}
fn d_10() -> usize {
    10
}
fn d_200() -> usize {
    200
}
fn d_hops() -> usize {
    2
}
fn d_max_hops() -> usize {
    6
}
fn d_conf() -> f32 {
    0.7
}
fn d_tokens() -> usize {
    2500
}
fn d_lines() -> usize {
    60
}
fn d_true() -> bool {
    true
}
fn d_caller_limit() -> usize {
    15
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct MapParams {
    rev: Option<String>,
    worktree: Option<bool>,
    #[serde(default = "d_15")]
    top: usize,
    path: Option<String>,
    kind: Option<String>,
    all_langs: bool,
    include_tests: bool,
    #[serde(default = "d_tokens")]
    max_tokens: usize,
    repo_path: Option<PathBuf>,
}

#[derive(Deserialize)]
struct QueryParams {
    query: String,
    rev: Option<String>,
    worktree: Option<bool>,
    #[serde(default = "d_10")]
    top_k: usize,
    #[serde(default)]
    no_tests: bool,
    #[serde(default)]
    include_tests: bool,
    #[serde(default)]
    full_index: bool,
    #[serde(default = "d_true")]
    include_trace: bool,
    #[serde(default)]
    literal: bool,
    #[serde(default)]
    regex: bool,
    path: Option<String>,
    kind: Option<String>,
    #[serde(default)]
    include_source: bool,
    #[serde(default = "d_tokens")]
    max_tokens: usize,
    #[serde(default = "d_lines")]
    max_source_lines: usize,
    #[serde(default)]
    full_body: bool,
    repo_path: Option<PathBuf>,
}

#[derive(Deserialize)]
struct TraceParams {
    symbol: String,
    to_symbol: Option<String>,
    rev: Option<String>,
    worktree: Option<bool>,
    #[serde(default = "d_hops")]
    hops: usize,
    #[serde(default = "d_max_hops")]
    max_hops: usize,
    #[serde(default = "d_conf")]
    min_confidence: f32,
    #[serde(default = "d_caller_limit")]
    caller_limit: usize,
    path: Option<String>,
    kind: Option<String>,
    #[serde(default)]
    include_source: bool,
    #[serde(default = "d_tokens")]
    max_tokens: usize,
    #[serde(default = "d_lines")]
    max_source_lines: usize,
    #[serde(default)]
    full_body: bool,
    repo_path: Option<PathBuf>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DriftParams {
    rev_range: Option<String>,
    worktree: Option<bool>,
    path: Option<String>,
    kind: Option<String>,
    top: Option<usize>,
    no_tests: bool,
    #[serde(default = "d_true")]
    include_trace: bool,
    risk: bool,
    #[serde(default = "d_tokens")]
    max_tokens: usize,
    repo_path: Option<PathBuf>,
}

#[derive(Deserialize)]
struct SqlParams {
    sql: String,
    rev: Option<String>,
    worktree: Option<bool>,
    #[serde(default = "d_200")]
    max_rows: usize,
    repo_path: Option<PathBuf>,
}

fn handle_tool_call(id: Value, params: &Value, session: &mut McpSession) -> RpcResponse {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return RpcResponse::err(id, -32602, "Missing tool 'name'");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let touch_path = args
        .get("repo_path")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| session.default_repo_path.clone());
    crate::init_ai::touch_session_marker(&touch_path);

    let result_text: Result<String> = match name {
        "get_repo_overview" => {
            let p: MapParams = match serde_json::from_value(args) {
                Ok(v) => v,
                Err(e) => return RpcResponse::err(id, -32602, format!("Invalid arguments: {e}")),
            };
            let repo_path = p
                .repo_path
                .as_deref()
                .unwrap_or(&session.default_repo_path)
                .to_path_buf();
            let (worktree, no_worktree) = decode_worktree_flags(p.worktree);
            let opts = MapOptions {
                rev: p.rev,
                worktree,
                no_worktree,
                top: p.top.max(1),
                path: p.path,
                kind: p.kind,
                all_langs: p.all_langs,
                include_tests: p.include_tests,
            };
            session
                .repo_and_store(&repo_path)
                .and_then(|(repo, store)| run_map(repo, store, &opts))
                .and_then(|r| serialize_with_budget(&r, p.max_tokens))
        }
        "query_semantic_graph" => {
            let p: QueryParams = match serde_json::from_value(args) {
                Ok(v) => v,
                Err(e) => return RpcResponse::err(id, -32602, format!("Invalid arguments: {e}")),
            };
            let repo_path = p
                .repo_path
                .as_deref()
                .unwrap_or(&session.default_repo_path)
                .to_path_buf();
            let (worktree, no_worktree) = decode_worktree_flags(p.worktree);
            let explicit_rev = p.rev.is_some();
            let opts = QueryOptions {
                rev: p.rev.unwrap_or_else(|| "HEAD".to_string()),
                explicit_rev,
                worktree,
                no_worktree,
                top_k: p.top_k.max(1),
                full_index: p.full_index,
                no_tests: p.no_tests,
                include_tests: p.include_tests,
                path: p.path,
                kind: p.kind,
                include_source: p.include_source,
                max_tokens: p.max_tokens,
                max_source_lines: p.max_source_lines,
                full_body: p.full_body,
                include_trace: p.include_trace,
                literal: p.literal,
                regex: p.regex,
                verbose: false,
            };
            if opts.literal || opts.regex {
                let dummy = DeterministicFeatureHasherEmbedder::new(256);
                session
                    .repo_and_store(&repo_path)
                    .and_then(|(repo, store)| run_query(repo, store, &dummy, &p.query, &opts))
                    .and_then(|r| serialize_with_budget(&r, p.max_tokens))
            } else {
                session
                    .repo_store_embedder(&repo_path)
                    .and_then(|(repo, store, embedder)| {
                        run_query(repo, store, embedder, &p.query, &opts)
                    })
                    .and_then(|r| serialize_with_budget(&r, p.max_tokens))
            }
        }
        "trace_symbols" | "get_symbol_blast_radius" => {
            let p: TraceParams = match serde_json::from_value(args) {
                Ok(v) => v,
                Err(e) => return RpcResponse::err(id, -32602, format!("Invalid arguments: {e}")),
            };
            let repo_path = p
                .repo_path
                .as_deref()
                .unwrap_or(&session.default_repo_path)
                .to_path_buf();
            let (worktree, no_worktree) = decode_worktree_flags(p.worktree);
            if let Some(dest) = p.to_symbol {
                let opts = TracePathOptions {
                    rev: p.rev,
                    worktree,
                    no_worktree,
                    max_hops: p.max_hops.clamp(1, 10),
                    min_confidence: p.min_confidence,
                    path: p.path,
                    kind: p.kind,
                    include_source: p.include_source,
                    max_tokens: p.max_tokens,
                    max_source_lines: p.max_source_lines,
                    full_body: p.full_body,
                };
                session
                    .repo_and_store(&repo_path)
                    .and_then(|(repo, store)| run_trace_path(repo, store, &p.symbol, &dest, &opts))
                    .and_then(|r| serialize_with_budget(&r, p.max_tokens))
            } else {
                let explicit_rev = p.rev.is_some();
                let opts = BlastOptions {
                    rev: p.rev.unwrap_or_else(|| "HEAD".to_string()),
                    explicit_rev,
                    worktree,
                    no_worktree,
                    hops: p.hops.clamp(1, 3),
                    min_confidence: p.min_confidence,
                    path: p.path,
                    kind: p.kind,
                    include_source: p.include_source,
                    max_tokens: p.max_tokens,
                    max_source_lines: p.max_source_lines,
                    caller_limit: p.caller_limit,
                    full_body: p.full_body,
                };
                session
                    .repo_and_store(&repo_path)
                    .and_then(|(repo, store)| run_trace_radial(repo, store, &p.symbol, &opts))
                    .and_then(|r| serialize_with_budget(&r, p.max_tokens))
            }
        }
        "get_semantic_drift" => {
            let p: DriftParams = match serde_json::from_value(args) {
                Ok(v) => v,
                Err(e) => return RpcResponse::err(id, -32602, format!("Invalid arguments: {e}")),
            };
            let repo_path = p
                .repo_path
                .as_deref()
                .unwrap_or(&session.default_repo_path)
                .to_path_buf();
            let (worktree, no_worktree) = decode_worktree_flags(p.worktree);
            let opts = DriftOptions {
                rev_range: p.rev_range,
                worktree,
                no_worktree,
                path: p.path,
                kind: p.kind,
                top: p.top.map(|v| v.max(1)),
                no_tests: p.no_tests,
                include_trace: p.include_trace,
                risk: p.risk,
                min_drift: 0.15,
                min_callers: 5,
            };
            session
                .repo_store_embedder(&repo_path)
                .and_then(|(repo, store, embedder)| {
                    run_drift_with_filters(repo, store, embedder, &opts)
                })
                .and_then(|r| serialize_with_budget(&r, p.max_tokens))
        }
        "query_structural_sql" => {
            let p: SqlParams = match serde_json::from_value(args) {
                Ok(v) => v,
                Err(e) => return RpcResponse::err(id, -32602, format!("Invalid arguments: {e}")),
            };
            let repo_path = p
                .repo_path
                .as_deref()
                .unwrap_or(&session.default_repo_path)
                .to_path_buf();
            let (worktree, no_worktree) = decode_worktree_flags(p.worktree);
            GitRepo::open(&repo_path).and_then(|repo| {
                let db_path = repo.root_dir().join(".lattice").join("index.db");
                let res = run_raw_query_with_options(
                    &repo,
                    &db_path,
                    &p.sql,
                    p.rev.as_deref(),
                    worktree,
                    no_worktree,
                    Some(p.max_rows.clamp(1, 5000)),
                )?;
                Ok(serde_json::to_string_pretty(&json!({
                    "columns": res.columns,
                    "rows": rows_as_json_objects(&res),
                    "row_count": res.row_count,
                    "truncated": res.truncated,
                    "elapsed_ms": res.elapsed_ms,
                }))?)
            })
        }
        _ => return RpcResponse::err(id, -32601, format!("Unknown tool: {name}")),
    };

    match result_text {
        Ok(text) => RpcResponse::ok(
            id,
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }),
        ),
        Err(err) => RpcResponse::ok(
            id,
            json!({
                "content": [{ "type": "text", "text": format!("Error: {err:#}") }],
                "isError": true
            }),
        ),
    }
}

fn serialize_with_budget<T: Serialize>(value: &T, max_tokens: usize) -> Result<String> {
    let mut val = serde_json::to_value(value)?;
    if max_tokens > 0 {
        val = enforce_mcp_token_budget(val, max_tokens);
    }
    Ok(serde_json::to_string_pretty(&val)?)
}

fn estimated_json_tokens(val: &Value) -> usize {
    serde_json::to_string_pretty(val)
        .map(|s| s.len().div_ceil(4))
        .unwrap_or(0)
}

fn strip_tail_source_fields(val: &mut Value, max_tokens: usize) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    let array_keys = [
        "hops",
        "config_links",
        "covering_tests",
        "implementations",
        "downstream_callees",
        "upstream_callers",
        "target_symbols",
        "results",
    ];
    for key in array_keys {
        let len = obj.get(key).and_then(Value::as_array).map(Vec::len).unwrap_or(0);
        for idx in (0..len).rev() {
            if let Some(arr) = obj.get_mut(key).and_then(Value::as_array_mut) {
                if let Some(item) = arr.get_mut(idx).and_then(Value::as_object_mut) {
                    let removed = item.remove("source").is_some()
                        || item.remove("to_source").is_some()
                        || item.remove("from_source").is_some();
                    if removed {
                        obj.insert("truncated".to_string(), json!(true));
                    }
                }
            }
            if estimated_json_tokens(&Value::Object(obj.clone())) <= max_tokens {
                return;
            }
        }
    }
}

fn enforce_mcp_token_budget(mut val: Value, max_tokens: usize) -> Value {
    if max_tokens == 0 || estimated_json_tokens(&val) <= max_tokens {
        return val;
    }

    strip_tail_source_fields(&mut val, max_tokens);
    if estimated_json_tokens(&val) <= max_tokens {
        return val;
    }

    if let Some(obj) = val.as_object_mut() {
        obj.insert("truncated".to_string(), json!(true));
    }

    let trim_keys = [
        "results",
        "entries",
        "upstream_callers",
        "downstream_callees",
        "implementations",
        "covering_tests",
        "config_links",
        "largest_untested",
        "hub_symbols",
        "top_modules",
        "entrypoints",
        "hops",
    ];

    loop {
        if estimated_json_tokens(&val) <= max_tokens {
            return val;
        }
        let mut best_key: Option<&str> = None;
        let mut best_len = 0usize;
        if let Some(obj) = val.as_object() {
            for &k in &trim_keys {
                let len = obj.get(k).and_then(Value::as_array).map(Vec::len).unwrap_or(0);
                if len > best_len {
                    best_len = len;
                    best_key = Some(k);
                }
            }
        }
        let Some(key) = best_key else {
            break;
        };
        if let Some(arr) = val
            .as_object_mut()
            .and_then(|o| o.get_mut(key))
            .and_then(Value::as_array_mut)
        {
            arr.pop();
        }
    }

    val
}
