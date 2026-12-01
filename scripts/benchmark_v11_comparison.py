#!/usr/bin/env python3
"""Part B: Engine & Retrieval Micro-Benchmark comparing lattice v1.0.0 (bge-small)
vs. lattice v1.1.0 (embeddinggemma-2 with CodeRetrieval prefixes + 1,024-tok window + dirty_blob_cache).
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path("/tmp/lattice-bench-v11")
SRC = Path("/Users/a01milner/Documents/lattice")
V100_BIN = Path("/tmp/lattice-v100-bin")
V110_BIN = SRC / "target/release/lattice"
OUT_JSON = ROOT / "part_b_results.json"

INTENT_QUERIES = [
    ("compute semantic drift between two commits", "src/drift/diff.rs"),
    ("install a GGUF embedding model from Hugging Face", "src/model_registry.rs"),
    ("run a stdio MCP server and dispatch JSON-RPC tool calls", "src/mcp.rs"),
    ("parse python source into symbols and imports", "src/ast/python.rs"),
    ("parse go source into symbols and imports", "src/ast/go.rs"),
    ("store parsed blobs and quantized vectors in sqlite database", "src/store.rs"),
    ("compute cosine similarity of i8 quantized vectors", "src/embed.rs"),
    ("generate repository overview map with hub symbols and entrypoints", "src/drift/map.rs"),
    ("report index health and embedding coverage", "src/drift/status.rs"),
    ("trace shortest directed call path between two symbols", "src/drift/graph.rs"),
    ("detect which paths are test files across languages", "src/ast/mod.rs"),
    ("command line argument definitions and subcommands", "src/cli.rs"),
    ("generate SKILL.md and AI agent routing rules", "src/init_ai.rs"),
    ("open git repository and resolve tree snapshots", "src/git.rs"),
    ("load local GGUF model with llama.cpp on Metal or CPU", "src/llama_embed.rs"),
]


def env_for(models_dir: Path):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("EMBEDDING_") and k not in ("LATTICE_NO_LOCAL_MODEL", "LATTICE_MODELS_DIR")
    }
    e["LATTICE_MODELS_DIR"] = str(models_dir)
    return e


def run_timed(cmd, cwd, env):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return r, round(dt_ms, 2)


def run_with_rss(cmd, cwd, env):
    t0 = time.perf_counter()
    r = subprocess.run(["/usr/bin/time", "-l", *cmd], cwd=cwd, env=env, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    rss_mb = round(int(m.group(1)) / (1024 * 1024), 2) if m else None
    return r, round(dt_ms, 2), rss_mb


def bench_retrieval(label: str, binary: Path, models_dir: Path, repo_dir: Path):
    env = env_for(models_dir)
    # Wipe .lattice for cold query & cold index measurement
    shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
    # Cold query (first query auto-bootstraps + embeds)
    cold_q_cmd = [str(binary), "query", INTENT_QUERIES[0][0], "--json", "--no-worktree"]
    r_cold, cold_query_ms, cold_rss_mb = run_with_rss(cold_q_cmd, repo_dir, env)

    # Full index (warm remaining embeddings)
    shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
    r_idx, cold_index_ms, idx_rss_mb = run_with_rss([str(binary), "index", "--json"], repo_dir, env)

    rr, lat_ms, h1, h5 = [], [], 0, 0
    per_query = []
    for q, exp in INTENT_QUERIES:
        r, ms = run_timed([str(binary), "query", q, "--json", "--no-worktree"], repo_dir, env)
        lat_ms.append(ms)
        res = json.loads(r.stdout).get("results", []) if r.returncode == 0 else []
        rank = next((x["rank"] for x in res if exp in x["path"]), None)
        rr.append(1.0 / rank if rank else 0.0)
        h1 += int(rank == 1)
        h5 += int(rank is not None and rank <= 5)
        per_query.append({
            "query": q,
            "expected": exp,
            "rank": rank,
            "top1_path": res[0]["path"] if res else None,
            "top1_symbol": res[0]["symbol_name"] if res else None,
            "latency_ms": ms,
        })

    # Warm query RSS
    _, warm_query_rss_ms, warm_rss_mb = run_with_rss(
        [str(binary), "query", INTENT_QUERIES[0][0], "--json", "--no-worktree"], repo_dir, env
    )

    n = len(INTENT_QUERIES)
    return {
        "label": label,
        "binary_mb": round(binary.stat().st_size / (1024 * 1024), 2),
        "binary_bytes": binary.stat().st_size,
        "cold_query_ms": cold_query_ms,
        "cold_query_rss_mb": cold_rss_mb,
        "cold_index_ms": cold_index_ms,
        "cold_index_rss_mb": idx_rss_mb,
        "warm_query_mean_ms": round(statistics.mean(lat_ms), 2),
        "warm_query_p50_ms": round(statistics.median(lat_ms), 2),
        "warm_query_rss_mb": warm_rss_mb,
        "MRR": round(sum(rr) / n, 4),
        "Hit@1": h1,
        "Hit@5": h5,
        "total_queries": n,
        "per_query": per_query,
    }


def bench_dirty_cache(label: str, binary: Path, models_dir: Path, dirty_dir: Path):
    env = env_for(models_dir)
    drift_ms = []
    trace_ms = []
    for _ in range(5):
        r, ms = run_timed([str(binary), "drift", "--json"], dirty_dir, env)
        assert r.returncode == 0, r.stderr
        drift_ms.append(ms)
    for _ in range(5):
        r, ms = run_timed([str(binary), "trace", "compact_ws", "--json"], dirty_dir, env)
        assert r.returncode == 0, r.stderr
        trace_ms.append(ms)
    return {
        "label": label,
        "drift_runs_ms": drift_ms,
        "drift_median_ms": round(statistics.median(drift_ms), 2),
        "drift_warm_repeat_median_ms": round(statistics.median(drift_ms[1:]), 2),
        "trace_runs_ms": trace_ms,
        "trace_median_ms": round(statistics.median(trace_ms), 2),
        "trace_warm_repeat_median_ms": round(statistics.median(trace_ms[1:]), 2),
    }


def mcp_call(binary: Path, cwd: Path, env: dict, reqs: list):
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    t0 = time.perf_counter()
    p = subprocess.run([str(binary), "mcp"], input=payload, cwd=cwd, env=env, capture_output=True, text=True)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    lines = [json.loads(l) for l in p.stdout.strip().splitlines() if l.strip()]
    return lines, dt_ms


def bench_v11_commands(dirty_v10: Path, dirty_v11: Path):
    env10 = env_for(ROOT / "models-b")
    env11 = env_for(ROOT / "models-c")

    # 1. lat check --json
    r_chk, chk_ms = run_timed([str(V110_BIN), "check", "--min-drift", "0.05", "--json"], dirty_v11, env11)
    # 2. lat query --literal
    r_lit, lit_ms = run_timed([str(V110_BIN), "query", "--literal", "PRAGMA user_version", "--json"], dirty_v11, env11)
    # 3. lat trace huggingface.co --json
    r_url, url_ms = run_timed([str(V110_BIN), "trace", "huggingface.co", "--json"], dirty_v11, env11)

    # 4. MCP response sizes: v1.0.0 (uncapped) vs v1.1.0 (max_tokens=2500 + fused 1-hop)
    init_req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "bench", "version": "1.0"}}}
    q_v10_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "query_semantic_graph", "arguments": {"query": "compute semantic drift between symbols", "top_k": 8, "include_source": True}}}
    q_v11_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "query_semantic_graph", "arguments": {"query": "compute semantic drift between symbols", "top_k": 8, "include_source": True, "include_trace": True, "max_tokens": 2500}}}
    d_v10_req = {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_semantic_drift", "arguments": {"top": 20}}}
    d_v11_req = {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_semantic_drift", "arguments": {"top": 20, "include_trace": True, "max_tokens": 2500}}}

    resp10, mcp10_ms = mcp_call(V100_BIN, dirty_v10, env10, [init_req, q_v10_req, d_v10_req])
    resp11, mcp11_ms = mcp_call(V110_BIN, dirty_v11, env11, [init_req, q_v11_req, d_v11_req])

    def text_bytes(resp, rid):
        for r in resp:
            if r.get("id") == rid:
                txt = r.get("result", {}).get("content", [{}])[0].get("text", "")
                return len(txt.encode("utf-8")), round(len(txt) / 4.0)
        return 0, 0

    q10_b, q10_tok = text_bytes(resp10, 2)
    q11_b, q11_tok = text_bytes(resp11, 2)
    d10_b, d10_tok = text_bytes(resp10, 3)
    d11_b, d11_tok = text_bytes(resp11, 3)

    return {
        "check_min_drift_0_05": {"latency_ms": chk_ms, "risky_count": json.loads(r_chk.stdout).get("risky_count") if r_chk.returncode == 0 else None},
        "query_literal": {"latency_ms": lit_ms, "result_count": len(json.loads(r_lit.stdout).get("results", [])) if r_lit.returncode == 0 else None},
        "trace_url_huggingface": {"latency_ms": url_ms, "caller_count": json.loads(r_url.stdout).get("total_callers") if r_url.returncode == 0 else None},
        "mcp_query_v100_bytes": q10_b,
        "mcp_query_v100_est_tokens": q10_tok,
        "mcp_query_v110_bytes": q11_b,
        "mcp_query_v110_est_tokens": q11_tok,
        "mcp_drift_v100_bytes": d10_b,
        "mcp_drift_v100_est_tokens": d10_tok,
        "mcp_drift_v110_bytes": d11_b,
        "mcp_drift_v110_est_tokens": d11_tok,
    }


if __name__ == "__main__":
    # Clone fresh clean dirs for Part B retrieval so we don't disturb arm-b-clean / arm-c-clean
    b_ret = ROOT / "partb-v100-clean"
    c_ret = ROOT / "partb-v110-clean"
    for d in (b_ret, c_ret):
        shutil.rmtree(d, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", str(ROOT / "base-repo"), str(d)], check=True)

    res = {
        "retrieval_v100": bench_retrieval("v1.0.0 (bge-small)", V100_BIN, ROOT / "models-b", b_ret),
        "retrieval_v110": bench_retrieval("v1.1.0 (embeddinggemma-2)", V110_BIN, ROOT / "models-c", c_ret),
        "dirty_cache_v100": bench_dirty_cache("v1.0.0 (no dirty_blob_cache)", V100_BIN, ROOT / "models-b", ROOT / "arm-b-dirty"),
        "dirty_cache_v110": bench_dirty_cache("v1.1.0 (dirty_blob_cache)", V110_BIN, ROOT / "models-c", ROOT / "arm-c-dirty"),
        "new_commands_and_mcp": bench_v11_commands(ROOT / "arm-b-dirty", ROOT / "arm-c-dirty"),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps({
        "v100": {k: v for k, v in res["retrieval_v100"].items() if k != "per_query"},
        "v110": {k: v for k, v in res["retrieval_v110"].items() if k != "per_query"},
        "dirty_cache_v100": res["dirty_cache_v100"],
        "dirty_cache_v110": res["dirty_cache_v110"],
        "new_commands_and_mcp": res["new_commands_and_mcp"],
    }, indent=2))
