---
name: lattice
description: AST-level semantic search (`lat query`), repo architectural map (`lat map`), unified radial blast & directed call-path tracing (`lat trace`), behavioral commit/worktree drift (`lat drift`), health checks (`lat status`), and read-only SQLite AST/edge analytics (`lat query --raw`). Use BEFORE broad `rg`/`grep` sweeps, full-file reads, or `git log -p` reviews in any indexed repository.
---

# Lattice (`lat`) Code Intelligence & Structural Query Skill

> **Worktree Smart Default:** All read commands (`lat map`, `lat query`, `lat trace`, `lat drift`, `lat status`) automatically overlay uncommitted working-tree edits onto `HEAD` in memory without polluting `.lattice/index.db`. Pass `--no-worktree` to force pure committed Git revisions.

## 1. Tool Selection Matrix

| Task | First Command / MCP Tool | When to Pair with `rg` / `read_file` |
|---|---|---|
| **Architectural onboarding & repo overview** | `lat map --top 15 --json` (or `get_repo_overview`) | Run FIRST on unfamiliar repos: returns languages, top modules, hub symbols, entrypoints, and largest untested functions in `< 15 ms` (pass `--include-tests` to include test/script noise). |
| **Concept discovery & bug localization** | `lat query "<concept>" --include-source --path <dir> --kind function,method` (or `query_semantic_graph`) | `--include-source` embeds exact symbol source bodies within `--max-tokens 2500` (MCP) / `4000` (CLI), and MCP `query_semantic_graph` fuses 1-hop `callers`/`covering_tests`. Use `lat query --literal "<pattern>"` for exact text sweeps. |
| **Refactor impact, callers, callees, impls, tests** | `lat trace <symbol> --hops 2 --include-source --json` (or `trace_symbols`) | Traces 1–3 hop callers/callees/impls/tests/contracts (`reads_env`, `exposes_route`, `calls_route`, `queries_table`, `references_url`). Also accepts bare hosts (`lat trace api.stripe.com`) or `url:<host>`. Ranked by dirty status + fan-in centrality. |
| **Call / dependency chain from A to B** | `lat trace <from_symbol> <to_symbol> --include-source --json` | Shortest directed BFS over `calls`, `implements`, `configures`, `calls_route`, and `file_imports` bridges with exact `file:line` per hop. |
| **Structural audits, top-N metrics, untested code** | `lat query --raw "<sql>" --json` (or `query_structural_sql`) | Read-only SQL over worktree-aware `TEMP` views (`v_symbols`, `v_edges`, `v_imports`, `v_parsed_blobs`) merging committed DB rows with dirty worktree edits. |
| **Behavioral drift & risk self-audit** | `lat drift [revA..revB]` / `lat check` (or `get_semantic_drift`) | `lat drift` diffs `HEAD..WORKTREE` when dirty; `lat check` flags drifted production symbols with 0 covering tests or `>= 5` callers. |
| **Index & embedder health check** | `lat status` | Reports Git health, per-language counts, embedding coverage %, active model, and live ping. |
| **Exact regex / literal string / macro sweep** | `lat query --literal "<pattern>"` (or `--regex`) | Scans tracked + non-ignored files (`.env*`, YAML, TOML, SQL, MD, code) and annotates matches with enclosing AST symbols. |

## 2. Read-Only SQL Schema (`lat query --raw` / MCP `query_structural_sql`)

`lat query --raw "<SQL>"` opens `.lattice/index.db` with `SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only = ON`, populates `TEMP.rev_files` for `--rev` (default `HEAD` + `--worktree`), and overlays dirty worktree files in memory via `TEMP` views:

- `rev_files (path TEXT, blob_oid BLOB, language TEXT)` — all supported source files in active snapshot
- `v_symbols (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, symbol_name, kind, start_line, end_line, lines, raw_hash, norm_hash, is_test)`
- `v_edges (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence)`
- `v_imports (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, import_target)`
- `v_parsed_blobs (TEMP VIEW)` — worktree-aware `(path, blob_oid, language, had_errors)`
- Base committed tables (`main.*`): `parsed_blobs`, `blob_symbols`, `blob_edges` (`edge_kind IN ('calls','implements','tested_by','configures','reads_env','exposes_route','calls_route','queries_table','references_url')`), `file_imports`

### Copy-Pasteable SQL Patterns

1. **Largest production functions & whether any test calls them:**
   ```sql
   SELECT vs.path, vs.symbol_name, vs.kind, vs.start_line, vs.end_line, vs.lines,
          EXISTS (
            SELECT 1 FROM v_edges ve
            JOIN v_symbols ts ON ts.blob_oid = ve.blob_oid
              AND ts.symbol_name = ve.src_symbol AND ts.start_line = ve.src_start_line
            WHERE ts.is_test = 1 AND ve.edge_kind = 'calls' AND ve.dst_symbol = vs.symbol_name
          ) AS has_test_caller
   FROM v_symbols vs
   WHERE vs.is_test = 0 AND vs.kind IN ('function', 'method')
   ORDER BY vs.lines DESC
   LIMIT 10
   ```
2. **Top-called internal symbols across the snapshot:**
   ```sql
   SELECT ve.dst_symbol, COUNT(*) AS caller_edges, COUNT(DISTINCT ve.path) AS caller_files
   FROM v_edges ve
   WHERE ve.edge_kind = 'calls'
     AND EXISTS (
       SELECT 1 FROM v_symbols vs
       WHERE vs.symbol_name = ve.dst_symbol
     )
   GROUP BY ve.dst_symbol
   ORDER BY caller_edges DESC
   LIMIT 10
   ```
3. **Find outbound service / webhook / datastore URLs (`references_url`):**
   ```sql
   SELECT path, src_symbol, dst_symbol, confidence
   FROM v_edges
   WHERE edge_kind = 'references_url' AND dst_symbol LIKE '%api.stripe.com%';
   ```
4. **Trace callers or path with inline code in `< 5 ms`:**
   - Radial blast radius: `lat trace <symbol> --hops 2 --include-source --json`
   - Directed path: `lat trace <from_symbol> <to_symbol> --include-source --json`

## 3. Models & BYOEmbeddings

- One-command onboarding: `lat setup` installs `embeddinggemma-2` (`unsloth/embeddinggemma-2-GGUF` `UD-Q4_K_XL`, `mean` pooling, `256d` MRL, `1024` default `max_tokens` up to `8192`), indexes `HEAD`, installs Git hooks, and configures AI integrations.
- Automatic `CodeRetrieval` prefixes for `embeddinggemma-2`: `task: code retrieval | query: ` for queries and `title: {title} | text: ` for documents (populating `{title}` from `path :: symbol_name` in leading `// ...` headers, or `none` when untitled). Pass `--query-prefix "" --doc-prefix ""` to disable prefixes.
- Check model health and embedding coverage with `lat status`; inspect installed models and active prefixes with `lat model list` (`--json`).
- Install or switch local GGUF models: `lat model install <embeddinggemma-2|org/repo/file.gguf|org/repo --file X.gguf> [--pooling mean|cls|last] [--dims 256] [--max-tokens N] [--query-prefix P] [--doc-prefix P]`, `lat model import ./x.gguf [--pooling mean|cls|last] [--dims 256] [--max-tokens N] [--query-prefix P] [--doc-prefix P]`, `lat model use <name|none>` (auto-detects `mean` for `gemma-embedding` / `gemma-embedding2` and `last` for causal decoder backbones like Qwen2/Qwen3/Llama/Gemma/Mistral/Phi; excludes `mmproj-*.gguf` and warns on `F16` / non-MRL `--dims` for `embeddinggemma-2`).
- Cached vectors are isolated per `(norm_hash, model_id, dims)` with a prompt-prefix fingerprint (`@p:<8hex>`), so changing models or prefixes never mixes vector spaces; re-populate after switching with `lat index`. `EMBEDDING_URL` HTTP/Ollama endpoints also auto-prefix `embeddinggemma` models. Details: `lat help model`.

## 4. Session Enforcement (`lat init-ai`)

- `lat init-ai --always-on`: Installs unconditional rules in `.cursor/rules/lattice.mdc` (`alwaysApply: true`), `.github/instructions/lattice.instructions.md` (`applyTo: "**"`), `.claude/settings.json` (`UserPromptSubmit` hook), and mandatory directives in `AGENTS.md` / `CLAUDE.md`.
- `lat init-ai --strict`: Includes `--always-on` plus a Claude Code `PreToolUse` hook (`lat hook pre-tool-use`) blocking blind `Grep` / `Glob` sweeps until a `lattice` CLI or MCP tool runs in the session.
