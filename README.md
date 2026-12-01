![lattice banner](docs/images/banner.jpg)

# `lattice` (`lat`)

**A daemonless, single-binary semantic Git sidecar and stdio MCP server giving coding agents a worktree-aware Merkle-AST + semantic graph across 25 languages.**

Everything lives in one local SQLite WAL file (`.lattice/index.db`) auto-bootstrapped on first read—zero background servers, zero cloud accounts, and zero stale index drift when editing uncommitted files.

---

## Why `lattice`?

| Capability | `ripgrep` / Raw File Reads | Background-Daemon Code Graphs | **`lattice` (`lat`)** |
|---|---|---|---|
| **Daemon / Server Required** | None | Background process + port/watcher | **Zero daemon** — single CLI + stdio MCP binary |
| **Uncommitted Worktree Edits** | Scans disk directly | Often lags behind file watchers | **In-memory dirty overlay** + `dirty_blob_cache` micro-cache |
| **Formatting vs. Logic Drift** | Line-by-line diff noise | Usually text-hash based | **100% formatting-invariant `norm_hash` AST drift** |
| **MCP Round-Trips** | Separate grep + read turns | Separate search + trace calls | **1-hop fused `query` & `drift` + `max_tokens` budget** |
| **Structural Analytics** | Regex ad-hoc scripts | Custom DSL or REST API | **Read-only SQLite views (`v_symbols`, `v_edges`, `v_imports`)** |
| **Cross-Boundary Contracts** | Manual grep across stack | Partial or language-specific | **`reads_env`, `exposes_route`, `calls_route`, `queries_table`** |
| **Language Coverage** | Text-only | Plugin installs per language | **25 languages out of the box** |

---

## 30-Second Quickstart

### Install

Prebuilt binary (macOS arm64, Linux x86_64/arm64; all 25 languages included):

```sh
curl -fsSL https://raw.githubusercontent.com/A01Mlner/lattice/main/scripts/install.sh | sh
```

Prebuilt **Windows x86_64** (`.zip`) archives—alongside macOS arm64 and Linux x86_64/arm64 (`.tar.gz`) archives—are also available on [GitHub Releases](https://github.com/A01Mlner/lattice/releases).

Or build from source (`cmake` + `libclang` required for `llama.cpp` + Tree-sitter):

```sh
cargo install --path .
```

### One-Command Setup

```sh
lat setup
```

`lat setup` installs and activates `embeddinggemma-2`, initializes `.lattice/index.db` (and `.git/info/exclude`), installs non-blocking `post-commit` / `post-checkout` hooks, configures MCP + `SKILL.md` for Claude Code, Cursor, GitHub Copilot, Codex, and Gemini CLI, and prints a readiness summary.

> **Zero-Setup Cold Reads:** Even without running `lat setup` or `lat init`, the first `lat map`, `lat query`, `lat trace`, `lat drift`, `lat status`, or `lat mcp` call automatically bootstraps `.lattice/index.db` for `HEAD` in milliseconds.

### Core Commands in Action

```sh
$ lat map --top 5
Repo Map @ HEAD+worktree (88 files, 945 symbols, 3191 edges, 12.40 ms)
  Languages: bash:1, json:12, markdown:23, python:4, rust:45, toml:1, yaml:2
Top Modules (5):
  src                           10 files   343 symbols
  src/ast                       26 files   167 symbols
  src/drift                      8 files   103 symbols
Hub Symbols (5):
  node_text                    function   in_deg=53  files=19 (src/ast/common.rs:33-36)
  Store::open                  method     in_deg=22  files=6  (src/store.rs:141-246)
```

```sh
# Semantic concept search with inline source & 1-hop blast radius
$ lat query "validate jwt token" --include-source --include-trace --path src/

# Fast literal / regex search across code + .env* + YAML + TOML + SQL + Markdown
$ lat query --literal "JWT_SECRET"

# Centrality-ranked blast radius (callers, callees, impls, tests, env/routes/tables)
$ lat trace verify_session --hops 2 --include-source

# Shortest directed call / route / import path between two symbols
$ lat trace handle_tool_call parse_blob

# Formatting-invariant behavioral drift (defaults to HEAD..WORKTREE when dirty)
$ lat drift

# Self-audit: flag drifted production symbols with 0 covering tests or >= 5 callers
$ lat check --fail-on-risk

# Read-only SQL analytics over worktree-aware TEMP views
$ lat query --raw "SELECT path, symbol_name, lines FROM v_symbols WHERE is_test = 0 ORDER BY lines DESC LIMIT 10"
```

---

## Architecture Overview

![architecture](docs/images/architecture.jpg)

1. **Git `blob_oid` Content Addressing:** Every committed file is keyed by its Git SHA-1 `blob_oid` via `gitoxide` (`gix`). Unchanged blobs across branches and commits are parsed and embedded once and reused forever.
2. **In-Memory Worktree Overlay + `dirty_blob_cache`:** Uncommitted edits and untracked files are overlaid in memory on every read command without polluting `parsed_blobs`, while `(path, mtime_ns, byte_len)` metadata is micro-cached in `dirty_blob_cache` (`PRAGMA user_version = 7`) and auto-pruned on commit.
3. **SQLite WAL Sidecar (`.lattice/index.db`):** Single-file local database storing `parsed_blobs`, `blob_symbols` (`raw_hash` + comment/whitespace-invariant `norm_hash`), `blob_edges` (including `reads_env`, `exposes_route`, `calls_route`, `queries_table`, `references_url`), `file_imports`, and `i8`-quantized `symbol_vectors` / `query_vectors` isolated per `(norm_hash, model_id, dims)` with a prompt-prefix fingerprint (`@p:<8hex>`).
4. **In-Process `llama.cpp` GGUF Inference:** `llama-cpp-4` (`0.12.0`, Metal on macOS / CPU elsewhere) runs `embeddinggemma-2` and arbitrary GGUF embedding models lazily behind `OnceLock` with micro-batched tokenization and zero external daemon.

---

## AI Agent & MCP Integration

Configure Claude Code, Cursor, GitHub Copilot, Codex, and Gemini CLI in one command:

```sh
lat init-ai --always-on   # Always-apply rules, UserPromptSubmit hook, MCP configs, SKILL.md
lat init-ai --strict      # Adds PreToolUse hook redirecting blind Grep/Glob to exact `lat query` commands
```

### MCP Tools (`lat mcp`)

| MCP Tool | CLI Equivalent | Single-Turn Ergonomics |
|---|---|---|
| `get_repo_overview` | `lat map` | Modules, hubs, entrypoints, largest untested functions (`max_tokens=2500`) |
| `query_semantic_graph` | `lat query` | Semantic or `literal=true`/`regex=true` search + inline source + fused 1-hop `callers` & `covering_tests` |
| `trace_symbols` | `lat trace` | Centrality-ranked 1–3 hop blast radius (capped at `caller_limit=15`) or 2-arg shortest path |
| `get_semantic_drift` | `lat drift` | Behavioral vs formatting drift + inline `direct_callers` & `covering_tests` + optional `risk=true` |
| `query_structural_sql` | `lat query --raw` | Read-only SQLite queries with embedded schema DDL in tool description |

### Worktree-Aware SQLite Views (`query_structural_sql` / `lat query --raw`)

- `v_symbols(path, language, blob_oid, symbol_name, kind, start_line, end_line, lines, raw_hash, norm_hash, is_test)`
- `v_edges(path, language, blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence)`
- `v_imports(path, language, blob_oid, import_target)`
- `v_parsed_blobs(path, blob_oid, language, had_errors)`

---

## Models & BYOEmbeddings

`lattice` ships **`embeddinggemma-2`** (`unsloth/embeddinggemma-2-GGUF` / `embeddinggemma-2-UD-Q4_K_XL.gguf`, `mean` pooling, `256` dims MRL, `1024` default `max_tokens` up to `8192`) as the default built-in model, and works immediately in zero-dependency lexical mode (`det-fhash-v2-256`) whenever no local GGUF or HTTP endpoint is configured.

By default, `embeddinggemma-2` applies the official `CodeRetrieval` task instruction prefixes (`task: code retrieval | query: ` for queries, and `title: {title} | text: ` for documents, populating `{title}` with `path :: symbol_name` from the AST header or `none` when untitled). Pass `--query-prefix "" --doc-prefix ""` to disable prefixes if desired.

```sh
# Install default model
lat model install embeddinggemma-2

# Install any Hugging Face GGUF (either combined path or --file flag)
lat model install unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf --pooling mean --dims 256
lat model install unsloth/embeddinggemma-2-GGUF --file embeddinggemma-2-UD-Q4_K_XL.gguf --query-prefix "" --doc-prefix ""

# Import a local GGUF file
lat model import ./my-embed.gguf --name custom-embed --pooling mean --dims 256

# Manage installed models
lat model list
lat model use embeddinggemma-2   # or `lat model use none` for lexical mode
```

Or point `EMBEDDING_URL` at any OpenAI-compatible `/v1/embeddings` or Ollama `/api/embed` endpoint (`EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_DIMS`); HTTP/Ollama `embeddinggemma` models also receive automatic `CodeRetrieval` prefixes. Local GGUF auto-discovery excludes `mmproj-*.gguf` files and warns on `F16` weights or non-MRL `--dims` for `embeddinggemma-2`.

---

## Benchmarks & Contributing

Empirical highlights from [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) and [`SUBAGENT_BENCHMARK.md`](SUBAGENT_BENCHMARK.md):

| Metric | Measured Result |
|---|---|
| **Warm `lat query` latency** | **40.7 ms** lexical / **52.5 ms** `embeddinggemma-2` Metal (11-repo median) |
| **Multi-hop `lat trace` latency** | **2.1 ms** |
| **AST formatting invariance** | **100.0%** (28 real files across 6 languages) |
| **Agent token & read reduction (`v1.1.0` vs. `none`)** | **-29.8%** non-cached / **-51.3%** total LLM input tokens, **-62.6%** `read_file` calls (`1.41x` faster across 6 tasks) |
| **MCP payload compaction (`max_tokens=2500`)** | **-70.9%** `query_semantic_graph` payload (`1,917` vs `6,578` est. tok) with fused 1-hop callers & tests |
| **Cold in-process Metal vs Ollama** | **26% faster** cold retrieval with zero daemon (`bge-small` vs. Ollama) |

### Development

```sh
cargo test                                              # All 25 languages (default)
cargo test --no-default-features --features lang-rust,lang-python
cargo clippy --all-features --all-targets -- -D warnings
```

MIT License — see [LICENSE](LICENSE).
