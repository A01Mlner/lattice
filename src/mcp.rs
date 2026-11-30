use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::drift::{QueryOptions, run_drift, run_query};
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
                        "name": "query_semantic_graph",
                        "description": "Semantically search symbols in a Git revision and return top-K symbols with 1-hop import neighbors.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Natural-language concept or code pattern to search for"
                                },
                                "rev": {
                                    "type": "string",
                                    "description": "Git revision to search (default: HEAD)",
                                    "default": "HEAD"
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
                        "name": "get_semantic_drift",
                        "description": "Compute AST-level semantic drift and cross-file symbol moves between two Git revisions.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "rev_range": {
                                    "type": "string",
                                    "description": "Git revision range such as HEAD~5..HEAD or revA..revB"
                                },
                                "repo_path": {
                                    "type": "string",
                                    "description": "Path inside the target Git repository (default: server working repo)"
                                }
                            },
                            "required": ["rev_range"]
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
            let rev = args.get("rev").and_then(Value::as_str).unwrap_or("HEAD");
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

            let opts = QueryOptions {
                rev: rev.to_string(),
                top_k,
                full_index,
                no_tests,
                include_tests,
                verbose: false,
            };
            execute_query(repo_path, query, &opts)
        }
        "get_semantic_drift" => {
            let Some(rev_range) = args.get("rev_range").and_then(Value::as_str) else {
                return RpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: None,
                    error: Some(RpcError {
                        code: -32602,
                        message: "Missing required argument 'rev_range'".to_string(),
                    }),
                };
            };
            execute_drift(repo_path, rev_range)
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

fn execute_query(repo_path: &Path, query: &str, opts: &QueryOptions) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let embedder = default_embedder()?;
    let report = run_query(&repo, &mut store, embedder.as_ref(), query, opts)?;
    Ok(serde_json::to_value(report)?)
}

fn execute_drift(repo_path: &Path, rev_range: &str) -> Result<Value> {
    let repo = GitRepo::open(repo_path)?;
    let db_path = repo.ensure_lattice_dir()?;
    let mut store = Store::open(&db_path)?;
    let embedder = default_embedder()?;
    let report = run_drift(&repo, &mut store, embedder.as_ref(), rev_range)?;
    Ok(serde_json::to_value(report)?)
}
