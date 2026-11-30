use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::drift::{
    BlastOptions, MapOptions, QueryOptions, TracePathOptions, run_drift_with_options, run_map,
    run_query, run_trace_path, run_trace_radial,
};
use crate::embed::default_embedder;
use crate::git::GitRepo;
use crate::store::Store;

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

/// Run the synchronous stdio JSON-RPC 2.0 MCP server until EOF.
pub fn run_mcp_server(default_repo_path: &Path) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = RpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(RpcError {
                        code: -32700,
                        message: format!("Parse error: {e}"),
                    }),
                };
                write_json_line(&mut out, &err_resp)?;
                continue;
            }
        };

        // Notifications have no `id` and must not emit a response.
        let Some(id) = req.id.clone() else {
            continue;
        };

        let resp = dispatch_request(id, &req.method, &req.params, default_repo_path);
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
    default_repo_path: &Path,
) -> RpcResponse {
    match method {
        "initialize" => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "lattice",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            error: None,
        },
        "ping" => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        },
        "tools/list" => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "tools": [
                    {
                        "name": "get_repo_overview",
                        "description": "Repository architectural overview (< 15 ms): returns language counts, top modules/directories, hub symbols ranked by incoming calls+implements degree, main entrypoints, and largest untested production functions. Run FIRST when onboarding to an unfamiliar codebase.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "rev": {
                                    "type": "string",
                                    "description": "Optional base Git revision (defaults to HEAD + dirty worktree unless worktree=false)"
                                },
                                "worktree": {
                                    "type": "boolean",
                                    "description": "Overlay uncommitted working-tree files in memory (defaults to true when rev is omitted, false when rev is specified)"
                                },
                                "top": {
                                    "type": "integer",
                                    "description": "Max entries per section (default: 15)",
                                    "default": 15,
                                    "minimum": 1
                                },
                                "path": {
                                    "type": "string",
                                    "description": "Optional file path prefix filter"
                                },
                                "kind": {
                                    "type": "string",
                                    "description": "Optional comma-separated symbol kind filter (e.g. function,method,struct)"
                                },
                                "repo_path": {
                                    "type": "string",
                                    "description": "Path inside the target Git repository (default: server working repo)"
                                }
                            }
                        }
                    },
                    {
                        "name": "query_semantic_graph",
                        "description": "Concept discovery & bug localization: semantically search symbols by intent/behavior, optionally scoped by path/kind and returning inline source code snippets within max_tokens. Use FIRST for concept search or bug localization; NEVER repeat query_semantic_graph to enumerate callers of a known symbol (use trace_symbols + rg).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Natural-language concept or code pattern to search for"
                                },
                                "rev": {
                                    "type": "string",
                                    "description": "Optional Git revision to search (defaults to HEAD + dirty worktree unless worktree=false)"
                                },
                                "worktree": {
                                    "type": "boolean",
                                    "description": "Overlay uncommitted working-tree files in memory (defaults to true when rev is omitted, false when rev is specified)"
                                },
                                "top_k": {
                                    "type": "integer",
                                    "description": "Number of top matching symbols to return (default: 10)",
                                    "default": 10,
                                    "minimum": 1
                                },
                                "no_tests": {
                                    "type": "boolean",
                                    "description": "Exclude test symbols from results",
                                    "default": false
                                },
                                "include_tests": {
                                    "type": "boolean",
                                    "description": "Disable the 0.85x production-first ranking multiplier on test symbols",
                                    "default": false
                                },
                                "path": {
                                    "type": "string",
                                    "description": "Optional file path prefix filter"
                                },
                                "kind": {
                                    "type": "string",
                                    "description": "Optional comma-separated symbol kind filter (e.g. function,method,struct)"
                                },
                                "include_source": {
                                    "type": "boolean",
                                    "description": "Include exact symbol source code bodies from the active snapshot",
                                    "default": false
                                },
                                "max_tokens": {
                                    "type": "integer",
                                    "description": "Token budget for inline source snippets when include_source=true (default: 4000)",
                                    "default": 4000
                                },
                                "full_index": {
                                    "type": "boolean",
                                    "description": "Embed all missing symbols instead of using two-stage cold retrieval",
                                    "default": false
                                },
                                "repo_path": {
                                    "type": "string",
                                    "description": "Path inside the target Git repository (default: server working repo)"
                                }
                            },
                            "required": ["query"]
                        }
                    },
                    {
                        "name": "trace_symbols",
                        "description": "Structural dependency & execution path tracing (< 5 ms): when only `symbol` is passed, returns 1-to-3 hop radial blast radius (callers, callees, implementations, covering tests, config links). When `to_symbol` is also passed, finds the shortest directed execution/dependency path between `symbol` and `to_symbol`. Supports path/kind scoping, uncommitted worktree edits, and inline source snippets.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "symbol": {
                                    "type": "string",
                                    "description": "Target symbol name (or starting symbol when to_symbol is provided)"
                                },
                                "to_symbol": {
                                    "type": "string",
                                    "description": "Optional destination symbol to compute shortest directed path BFS"
                                },
                                "rev": {
                                    "type": "string",
                                    "description": "Optional Git revision to inspect (defaults to HEAD + dirty worktree unless worktree=false)"
                                },
                                "worktree": {
                                    "type": "boolean",
                                    "description": "Overlay uncommitted working-tree files in memory"
                                },
                                "hops": {
                                    "type": "integer",
                                    "description": "Radial hop depth (1..=3, default: 2)",
                                    "default": 2,
                                    "minimum": 1,
                                    "maximum": 3
                                },
                                "max_hops": {
                                    "type": "integer",
                                    "description": "Maximum path hops when to_symbol is set (1..=10, default: 6)",
                                    "default": 6,
                                    "minimum": 1,
                                    "maximum": 10
                                },
                                "min_confidence": {
                                    "type": "number",
                                    "description": "Minimum edge confidence threshold (0.0..=1.0, default: 0.7)",
                                    "default": 0.7
                                },
                                "path": {
                                    "type": "string",
                                    "description": "Optional file path prefix filter"
                                },
                                "kind": {
                                    "type": "string",
                                    "description": "Optional comma-separated symbol kind filter"
                                },
                                "include_source": {
                                    "type": "boolean",
                                    "description": "Include exact symbol source code bodies within max_tokens",
                                    "default": false
                                },
                                "max_tokens": {
                                    "type": "integer",
                                    "description": "Token budget for inline source snippets (default: 4000)",
                                    "default": 4000
                                },
                                "repo_path": {
                                    "type": "string",
                                    "description": "Path inside the target Git repository (default: server working repo)"
                                }
                            },
                            "required": ["symbol"]
                        }
                    },
                    {
                        "name": "get_semantic_drift",
                        "description": "Behavioral change audit: compute AST-level semantic drift and cross-file symbol moves between two Git revisions or uncommitted worktree edits (`HEAD..WORKTREE` when rev_range is omitted and repo is dirty), ranking logic changes above formatting and version-bump churn.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "rev_range": {
                                    "type": "string",
                                    "description": "Optional Git revision range such as HEAD~5..HEAD or HEAD..WORKTREE"
                                },
                                "worktree": {
                                    "type": "boolean",
                                    "description": "Diff base revision against uncommitted working-tree files"
                                },
                                "repo_path": {
                                    "type": "string",
                                    "description": "Path inside the target Git repository (default: server working repo)"
                                }
                            }
                        }
                    }
                ]
            })),
            error: None,
        },
        "tools/call" => handle_tool_call(id, params, default_repo_path),
        _ => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcError {
                code: -32601,
                message: format!("Method not found: {method}"),
            }),
        },
    }
}

fn handle_tool_call(id: Value, params: &Value, default_repo_path: &Path) -> RpcResponse {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return RpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcError {
                code: -32602,
                message: "Missing tool 'name'".to_string(),
            }),
        };
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    let repo_path = args
        .get("repo_path")
        .and_then(Value::as_str)
        .map(Path::new)
        .unwrap_or(default_repo_path);

    let result_json = match name {
        "get_repo_overview" => {
            let rev = args.get("rev").and_then(Value::as_str).map(str::to_string);
            let worktree_flag = args.get("worktree").and_then(Value::as_bool);
            let (worktree, no_worktree) = match worktree_flag {
                Some(true) => (true, false),
                Some(false) => (false, true),
                None => (false, false),
            };
            let top = args
                .get("top")
                .and_then(Value::as_u64)
                .map(|v| v.max(1) as usize)
                .unwrap_or(15);
            let path = args.get("path").and_then(Value::as_str).map(str::to_string);
            let kind = args.get("kind").and_then(Value::as_str).map(str::to_string);
            let opts = MapOptions {
                rev,
                worktree,
                no_worktree,
                top,
                path,
                kind,
            };
            execute_map(repo_path, &opts)
        }
        "query_semantic_graph" => {
            let Some(query) = args.get("query").and_then(Value::as_str) else {
                return RpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: None,
                    error: Some(RpcError {
                        code: -32602,
                        message: "Missing required argument 'query'".to_string(),
                    }),
                };
            };
            let rev_arg = args.get("rev").and_then(Value::as_str);
            let worktree_flag = args.get("worktree").and_then(Value::as_bool);
            let (worktree, no_worktree) = match worktree_flag {
                Some(true) => (true, false),
                Some(false) => (false, true),
                None => (false, false),
            };
            let top_k = args
                .get("top_k")
                .and_then(Value::as_u64)
                .map(|v| v.max(1) as usize)
                .unwrap_or(10);
            let no_tests = args
                .get("no_tests")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let include_tests = args
                .get("include_tests")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let full_index = args
                .get("full_index")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let path = args.get("path").and_then(Value::as_str).map(str::to_string);
            let kind = args.get("kind").and_then(Value::as_str).map(str::to_string);
            let include_source = args
                .get("include_source")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_tokens = args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(4000);

            let opts = QueryOptions {
                rev: rev_arg.unwrap_or("HEAD").to_string(),
                explicit_rev: rev_arg.is_some(),
                worktree,
                no_worktree,
                top_k,
                full_index,
                no_tests,
                include_tests,
                path,
                kind,
                include_source,
                max_tokens,
                verbose: false,
            };
            execute_query(repo_path, query, &opts)
        }
        "trace_symbols" | "get_symbol_blast_radius" => {
            let Some(symbol) = args.get("symbol").and_then(Value::as_str) else {
                return RpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: None,
                    error: Some(RpcError {
                        code: -32602,
                        message: "Missing required argument 'symbol'".to_string(),
                    }),
                };
            };
            let to_symbol = args.get("to_symbol").and_then(Value::as_str);
            let rev_arg = args.get("rev").and_then(Value::as_str);
            let worktree_flag = args.get("worktree").and_then(Value::as_bool);
            let (worktree, no_worktree) = match worktree_flag {
                Some(true) => (true, false),
                Some(false) => (false, true),
                None => (false, false),
            };
            let min_confidence = args
                .get("min_confidence")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(0.7);
            let path = args.get("path").and_then(Value::as_str).map(str::to_string);
            let kind = args.get("kind").and_then(Value::as_str).map(str::to_string);
            let include_source = args
                .get("include_source")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_tokens = args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(4000);

            if let Some(dest) = to_symbol {
                let max_hops = args
                    .get("max_hops")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(1, 10))
                    .unwrap_or(6);
                let opts = TracePathOptions {
                    rev: rev_arg.map(str::to_string),
                    worktree,
                    no_worktree,
                    max_hops,
                    min_confidence,
                    path,
                    kind,
                    include_source,
                    max_tokens,
                };
                execute_trace_path(repo_path, symbol, dest, &opts)
            } else {
                let hops = args
                    .get("hops")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(1, 3))
                    .unwrap_or(2);
                let opts = BlastOptions {
                    rev: rev_arg.unwrap_or("HEAD").to_string(),
                    explicit_rev: rev_arg.is_some(),
                    worktree,
                    no_worktree,
                    hops,
                    min_confidence,
                    path,
                    kind,
                    include_source,
                    max_tokens,
                };
                execute_blast(repo_path, symbol, &opts)
            }
        }
        "get_semantic_drift" => {
            let rev_range = args.get("rev_range").and_then(Value::as_str);
            let worktree_flag = args.get("worktree").and_then(Value::as_bool);
            let (worktree, no_worktree) = match worktree_flag {
                Some(true) => (true, false),
                Some(false) => (false, true),
                None => (false, false),
            };
            execute_drift(repo_path, rev_range, worktree, no_worktree)
        }
        _ => {
            return RpcResponse {
                jsonrpc: "2.0",
                id,
                result: None,
                error: Some(RpcError {
                    code: -32601,
                    message: format!("Unknown tool: {name}"),
                }),
            };
        }
    };

    match result_json {
        Ok(payload) => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "content": [
                    {
                        "type": "text",
                        "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                    }
                ],
                "isError": false
            })),
            error: None,
        },
        Err(err) => RpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "content": [
                    {
                        "type": "text",
                        "text": format!("Error: {err:#}")
                    }
                ],
                "isError": true
            })),
            error: None,
        },
    }
}

fn execute_map(repo_path: &Path, opts: &MapOptions) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let report = run_map(&repo, &mut store, opts)?;
    Ok(serde_json::to_value(report)?)
}

fn execute_query(repo_path: &Path, query: &str, opts: &QueryOptions) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let embedder = default_embedder()?;
    let report = run_query(&repo, &mut store, embedder.as_ref(), query, opts)?;
    Ok(serde_json::to_value(report)?)
}

fn execute_drift(
    repo_path: &Path,
    rev_range: Option<&str>,
    worktree: bool,
    no_worktree: bool,
) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let embedder = default_embedder()?;
    let report = run_drift_with_options(
        &repo,
        &mut store,
        embedder.as_ref(),
        rev_range,
        worktree,
        no_worktree,
    )?;
    Ok(serde_json::to_value(report)?)
}

fn execute_blast(repo_path: &Path, symbol: &str, opts: &BlastOptions) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let report = run_trace_radial(&repo, &mut store, symbol, opts)?;
    Ok(serde_json::to_value(report)?)
}

fn execute_trace_path(
    repo_path: &Path,
    from_symbol: &str,
    to_symbol: &str,
    opts: &TracePathOptions,
) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let report = run_trace_path(&repo, &mut store, from_symbol, to_symbol, opts)?;
    Ok(serde_json::to_value(report)?)
}
