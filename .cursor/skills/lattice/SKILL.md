---
name: lattice
description: AST-level semantic search (`lat query`), repo architectural map (`lat map`), unified radial blast & directed call-path tracing (`lat trace`), behavioral commit/worktree drift (`lat drift`), health checks (`lat status`), and read-only SQLite AST/edge analytics (`lat query --raw`). Use BEFORE broad `rg`/`grep` sweeps, full-file reads, or `git log -p` reviews in any indexed repository.
---

# Lattice (`lat`) Code Intelligence & Structural Query Skill

> **Worktree Smart Default:** All read commands (`lat map`, `lat query`, `lat trace`, `lat drift`, `lat status`) automatically overlay uncommitted working-tree edits onto `HEAD` in memory without polluting `.lattice/index.db`. Pass `--no-worktree` to force pure committed Git revisions.

## 1. Tool Selection Matrix

| Task | First Command / MCP Tool | When to Pair with `rg` / `read_file` |
|---|---|---|
| **Architectural onboarding & repo overview** | `lat map --top 15 --json` (or `get_repo_overview`) | Run FIRST on unfamiliar repos: returns languages, top modules, hub symbols, entrypoints, and largest untested functions in `< 15 ms`. |
| **Concept discovery & bug localization** | `lat query "<concept>" --include-source --path <dir> --kind function,method` (or `query_semantic_graph`) | `--include-source` embeds exact symbol source bodies within `--max-tokens 4000`, eliminating follow-up `read_file` turns. Never repeat `lat query` to enumerate callers. |
| **Refactor impact, callers, callees, impls, tests** | `lat trace <symbol> --hops 2 --include-source --json` (or `trace_symbols`) | Traces 1–3 hop callers/callees/impls/tests/configs (supports `--path`, `--kind`, `--worktree`). Run **one** `rg` afterwards only if 100% literal/macro recall is needed. |
| **Call / dependency chain from A to B** | `lat trace <from_symbol> <to_symbol> --include-source --json` | Shortest directed BFS over `calls`, `implements`, `configures`, and `file_imports` bridges with exact `file:line` per hop. |
| **Structural audits, top-N metrics, untested code** | `lat query --raw "<sql>" --json` | Read-only SQL joining `TEMP.rev_files` with `blob_symbols`, `blob_edges`, `file_imports`, `parsed_blobs`. |
| **Behavioral commit or worktree drift audit** | `lat drift [revA..revB]` (or `get_semantic_drift`) | With no args, diffs `HEAD..WORKTREE` when dirty (else `HEAD~1..HEAD`), ranking logic drift above formatting/version churn. |
| **Index & embedder health check** | `lat status` | Reports Git health, per-language counts, embedding coverage %, active model, and live ping. |
| **Exact regex / literal string / macro sweep** | `rg` / `grep` | Use directly for syntactic strings or 100% literal recall; inspect CLI usage anytime via `lat help [topic]`. |

## 2. Read-Only SQL Schema (`lat query --raw`)

`lat query --raw "<SQL>"` opens `.lattice/index.db` with `SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only = ON` and populates an indexed `TEMP.rev_files` table for `--rev` (default `HEAD` + `--worktree`):

- `rev_files (path TEXT, blob_oid BLOB, language TEXT)` — all supported source files in active snapshot
- `parsed_blobs (blob_oid BLOB PRIMARY KEY, language TEXT, had_errors INTEGER)`
- `blob_symbols (blob_oid BLOB, symbol_name TEXT, kind TEXT, start_line INTEGER, end_line INTEGER, raw_hash BLOB, norm_hash BLOB, is_test INTEGER)`
- `blob_edges (blob_oid BLOB, src_symbol TEXT, src_start_line INTEGER, dst_symbol TEXT, edge_kind TEXT, confidence REAL)` — `edge_kind IN ('calls','implements','tested_by','configures')`
- `file_imports (blob_oid BLOB, import_target TEXT)`

### Copy-Pasteable SQL Patterns

1. **Largest production functions & whether any test calls them:**
   ```sql
   SELECT rf.path, bs.symbol_name, bs.kind, bs.start_line, bs.end_line,
          (bs.end_line - bs.start_line + 1) AS lines,
          EXISTS (
            SELECT 1 FROM rev_files rf2
            JOIN blob_edges be ON be.blob_oid = rf2.blob_oid
            JOIN blob_symbols ts ON ts.blob_oid = be.blob_oid
              AND ts.symbol_name = be.src_symbol AND ts.start_line = be.src_start_line
            WHERE ts.is_test = 1 AND be.edge_kind = 'calls' AND be.dst_symbol = bs.symbol_name
          ) AS has_test_caller
   FROM rev_files rf
   JOIN blob_symbols bs ON bs.blob_oid = rf.blob_oid
   WHERE bs.is_test = 0 AND bs.kind IN ('function', 'method')
   ORDER BY lines DESC
   LIMIT 10
   ```
2. **Top-called internal symbols across the snapshot:**
   ```sql
   SELECT be.dst_symbol, COUNT(*) AS caller_edges, COUNT(DISTINCT rf.path) AS caller_files
   FROM rev_files rf
   JOIN blob_edges be ON be.blob_oid = rf.blob_oid
   WHERE be.edge_kind = 'calls'
     AND EXISTS (
       SELECT 1 FROM rev_files rf2
       JOIN blob_symbols bs ON bs.blob_oid = rf2.blob_oid
       WHERE bs.symbol_name = be.dst_symbol
     )
   GROUP BY be.dst_symbol
   ORDER BY caller_edges DESC
   LIMIT 10
   ```
3. **Trace callers or path with inline code in `< 5 ms`:**
   - Radial blast radius: `lat trace <symbol> --hops 2 --include-source --json`
   - Directed path: `lat trace <from_symbol> <to_symbol> --include-source --json`
