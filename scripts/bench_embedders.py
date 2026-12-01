#!/usr/bin/env python3
"""Compare embedding backends on the lattice repo itself: gemma (Ollama) vs jina-code vs bge-small (local GGUF).
Measures cold index time, mean query latency, MRR and Hit@1/Hit@5 on labelled queries."""
import json, os, shutil, subprocess, sys, time, statistics
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
CLONE = Path("/tmp/lb-embed-bench")
OLLAMA = "http://127.0.0.1:11434/v1/embeddings"
GEMMA = os.environ.get("GEMMA_TAG", "embeddinggemma-2:270m")

# (query, expected path substring)
QUERIES = [
    ("compute semantic drift between two commits", "src/drift/diff.rs"),
    ("install a GGUF embedding model from Hugging Face", "src/model_registry.rs"),
    ("run a stdio MCP server", "src/mcp.rs"),
    ("parse python source into symbols", "src/ast/python.rs"),
    ("parse go source into symbols", "src/ast/go.rs"),
    ("store vectors in sqlite database", "src/store.rs"),
    ("compute cosine similarity of quantized vectors", "src/embed.rs"),
    ("generate repository overview map with hub symbols", "src/drift/map.rs"),
    ("report index health and embedding coverage", "src/drift/status.rs"),
    ("trace shortest call path between two symbols", "src/drift/graph.rs"),
    ("detect which paths are test files", "src/ast"),
    ("command line argument definitions", "src/cli.rs"),
]

def env_for(cfg):
    e = {k: v for k, v in os.environ.items() if not k.startswith("EMBEDDING_") and k not in ("LATTICE_NO_LOCAL_MODEL",)}
    if cfg == "gemma-ollama":
        e.update(EMBEDDING_URL=OLLAMA, EMBEDDING_MODEL=GEMMA, EMBEDDING_DIMS="768", LATTICE_NO_LOCAL_MODEL="1")
    return e

def run(cmd, env):
    return subprocess.run(cmd, cwd=CLONE, env=env, capture_output=True, text=True)

def bench(cfg):
    shutil.rmtree(CLONE / ".lattice", ignore_errors=True)
    env = env_for(cfg)
    if cfg != "gemma-ollama":
        subprocess.run(["lat", "model", "use", cfg], cwd=CLONE, env=env, capture_output=True)
    t = time.time(); r = run(["lat", "index", "--json"], env); idx = time.time() - t
    if r.returncode: return {"cfg": cfg, "error": r.stderr[-300:]}
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    rr, lat, h1, h5 = [], [], 0, 0
    for q, exp in QUERIES:
        t = time.time(); r = run(["lat", "query", q, "--json", "--no-worktree"], env); lat.append(time.time() - t)
        res = json.loads(r.stdout)["results"] if r.returncode == 0 else []
        rank = next((x["rank"] for x in res if exp in x["path"]), None)
        rr.append(1 / rank if rank else 0); h1 += rank == 1; h5 += bool(rank and rank <= 5)
    n = len(QUERIES)
    return {"cfg": cfg, "model": meta.get("model_id"), "dims": meta.get("dims"), "index_s": round(idx, 1),
            "query_ms": round(statistics.mean(lat) * 1000), "MRR": round(sum(rr) / n, 3),
            "Hit@1": f"{h1}/{n}", "Hit@5": f"{h5}/{n}"}

if __name__ == "__main__":
    shutil.rmtree(CLONE, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", str(SRC), str(CLONE)], check=True)
    out = [bench(c) for c in ("gemma-ollama", "jina-code", "bge-small")]
    subprocess.run(["lat", "model", "use", "jina-code"], cwd=SRC, capture_output=True)
    print(json.dumps(out, indent=1))
