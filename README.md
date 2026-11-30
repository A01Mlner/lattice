# lattice (`lat`)

Daemonless, single-binary **semantic Git sidecar** and **stdio MCP server** for code search, behavioral commit drift, structural blast-radius tracing, and read-only SQLite AST analytics across **25 languages**. Everything lives in one local file, `.lattice/index.db`; no server, no cloud.

- **`lat query`**: semantic symbol search with inline source (`--include-source`) or read-only SQL (`--raw`).
- **`lat trace`**: callers/callees/impls/tests (1 arg) or shortest call path between two symbols (2 args).
- **`lat drift`**: AST-level behavioral drift between commits or `HEAD..WORKTREE`, ranking logic changes above formatting churn.
- **`lat mcp`**: the same tools over MCP for Claude Code, Cursor, GitHub Copilot, Codex and Gemini CLI.

Dirty working-tree edits are overlaid in memory on every read command, so results reflect your uncommitted code without touching the index.

## Empirical highlights

From [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md), [`SUBAGENT_BENCHMARK.md`](SUBAGENT_BENCHMARK.md) and the [archived runs](benchmarks/archive/):

| Metric | Result |
|---|---|
| Cold neural retrieval (`bge-small` Q8_0 GGUF, in-process `llama.cpp` Metal) | **1.71 s**, 26% faster than Ollama with zero daemon |
| Warm query latency | **16.7–19.4 ms** |
| Multi-hop `lat trace` | **2.1 ms** |
| Formatting invariance (28 real files, 6 languages) | **100.0%** |
| LLM input tokens with `lat init-ai` routing (agent A/B) | **-32.1%** |

## Install

Prebuilt binary (macOS arm64, Linux x86_64/arm64):

```sh
curl -fsSL https://raw.githubusercontent.com/A01Mlner/lattice/main/scripts/install.sh | sh
# all 25 languages:
curl -fsSL https://raw.githubusercontent.com/A01Mlner/lattice/main/scripts/install.sh | sh -s -- --full
```

The installer verifies SHA-256 and puts `lattice` and `lat` in `~/.local/bin` (override with `INSTALL_DIR`). Windows `.zip` archives are on the Releases page.

From source (needs `cmake` and `libclang`):

```sh
cargo install --path .                              # Rust + Python extractors
cargo install --path . --features all-languages     # all 25 languages
```

The binary is named `lattice`; create a `lat` alias or copy if you installed from source with Cargo.

## Quickstart

```sh
lat model install bge-small     # local neural embeddings (optional; lexical works without)
lat init                        # eager index + non-blocking post-commit/post-checkout hooks
lat init-ai --always-on         # skills, MCP config and routing rules for AI agents
```

- **Other models:** `lat model install <hf-org/repo> --file <X.gguf>`, `lat model import ./local.gguf`, or point `EMBEDDING_URL` at an OpenAI-compatible endpoint. See `lat help model`.
- **Enforcement:** `lat init-ai --always-on` writes always-apply rules for Cursor, Copilot, Claude Code, Codex and Gemini. `--strict` adds a Claude Code `PreToolUse` hook that blocks `Grep`/`Glob` until a lattice tool has run in the session.

## Command reference

| Command | What it does |
|---|---|
| `lat map` | Repo overview: languages, top modules, hub symbols, entrypoints, largest untested functions |
| `lat query "<concept>"` | Semantic search; `--include-source` inlines code, `--path`/`--kind` scope it |
| `lat query --raw "<sql>"` | Read-only SQL over worktree-aware `v_symbols`, `v_edges`, `v_imports`, `v_parsed_blobs` |
| `lat trace <symbol>` | Blast radius: callers, callees, impls, tests (`--hops N`) |
| `lat trace <from> <to>` | Shortest directed call/dependency path |
| `lat drift [revA..revB]` | Behavioral drift; defaults to `HEAD..WORKTREE` when dirty |
| `lat status` | Git health, embedding coverage, active model, live ping |
| `lat languages` | Compiled extractors and file patterns |
| `lat model …` | `list`, `install`, `import`, `use`, `remove` local GGUF embedding models |
| `lat help [topic]` | Setup guide and per-command examples |
| `lat mcp` | stdio MCP server |

### MCP tools (`lat mcp`)

| Tool | Equivalent |
|---|---|
| `get_repo_overview` | `lat map` |
| `query_semantic_graph` | `lat query` |
| `trace_symbols` | `lat trace` |
| `get_semantic_drift` | `lat drift` |
| `query_structural_sql` | `lat query --raw` |

Example MCP entry (written for you by `lat init-ai`):

```json
{ "mcpServers": { "lattice": { "command": "lat", "args": ["mcp"] } } }
```

## Development

```sh
cargo test --features all-languages
cargo clippy --all-features --all-targets -- -D warnings
```

Releases are built by GitHub Actions on `v*` tags for macOS arm64, Linux x86_64/arm64 and Windows x86_64.

## License

MIT. See [LICENSE](LICENSE).
