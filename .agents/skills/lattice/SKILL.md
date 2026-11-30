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
| **Concept discovery & bug localization** | `lat query "<concept>" --include-source --path <dir> --kind function,method` (or `query_semantic_graph`) | `--include-source` embeds exact symbol source bodies within `--max-tokens 4000`, eliminating follow-up `read_file` turns. Never repeat `lat query` to enumerate callers. |
| **Refactor impact, callers, callees, impls, tests** | `lat trace <symbol> --hops 2 --include-source --json` (or `trace_symbols`) | Traces 1–3 hop callers/callees/impls/tests/configs (supports `--path`, `--kind`, `--worktree`). Run **one** `rg` afterwards only if 100% literal/macro recall is needed. |
| **Call / dependency chain from A to B** | `lat trace <from_symbol> <to_symbol> --include-source --json` | Shortest directed BFS over `calls`, `implements`, `configures`, and `file_imports` bridges with exact `file:line` per hop. |
| **Structural audits, top-N metrics, untested code** | `lat query --raw "<sql>" --json` (or `query_structural_sql`) | Read-only SQL over worktree-aware `TEMP` views (`v_symbols`, `v_edges`, `v_imports`, `v_parsed_blobs`) merging committed DB rows with dirty worktree edits. |
| **Behavioral commit or worktree drift audit** | `lat drift [revA..revB]` (or `get_semantic_drift`) | With no args, diffs `HEAD..WORKTREE` when dirty (else `HEAD~1..HEAD`), ranking logic drift above formatting/version churn. |
| **Index & embedder health check** | `lat status` | Reports Git health, per-language counts, embedding coverage %, active model, and live ping. |
| **Exact regex / literal string / macro sweep** | `rg` / `grep` | Use directly for syntactic strings or 100% literal recall; inspect CLI usage anytime via `lat help [topic]`. |

## 2. Read-Only SQL Schema (`lat query --raw` / MCP `query_structural_sql`)

`lat query --raw "<SQL>"` opens `.lattice/index.db` with `SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only = ON`, populates `TEMP.rev_files` for `--rev` (default `HEAD` + `--worktree`), and overlays dirty worktree files in memory via `TEMP` views:

- `rev_files (path TEXT, blob_oid BLOB, language TEXT)` — all supported source files in active snapshot
- `v_symbols (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, symbol_name, kind, start_line, end_line, lines, raw_hash, norm_hash, is_test)`
- `v_edges (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, src_symbol, src_start_line, dst_symbol, edge_kind, confidence)`
- `v_imports (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, import_target)`
- `v_parsed_blobs (TEMP VIEW)` — worktree-aware `(path, language, blob_oid, had_errors)`
- Base committed tables (`main.*`): `parsed_blobs`, `blob_symbols`, `blob_edges` (`edge_kind IN ('calls','implements','tested_by','configures')`), `file_imports`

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
3. **Trace callers or path with inline code in `< 5 ms`:**
   - Radial blast radius: `lat trace <symbol> --hops 2 --include-source --json`
   - Directed path: `lat trace <from_symbol> <to_symbol> --include-source --json`

## 3. Models & BYOEmbeddings

- Check model health and embedding coverage with `lat status`; list installed models with `lat model list`.
- Install or switch local GGUF models: `lat model install <bge-small|jina-code|org/repo>`, `lat model import ./x.gguf`, `lat model use <name|none>`.
- Cached vectors are isolated per model; re-populate after switching with `lat index`. Details: `lat help model`.

## 4. Session Enforcement (`lat init-ai`)

- `lat init-ai --always-on`: Installs unconditional rules in `.cursor/rules/lattice.mdc` (`alwaysApply: true`), `.github/instructions/lattice.instructions.md` (`applyTo: "**"`), `.claude/settings.json` (`UserPromptSubmit` hook), and mandatory directives in `AGENTS.md` / `CLAUDE.md`.
- `lat init-ai --strict`: Includes `--always-on` plus a Claude Code `PreToolUse` hook (`lat hook pre-tool-use`) blocking blind `Grep` / `Glob` sweeps until a `lattice` CLI or MCP tool runs in the session.
