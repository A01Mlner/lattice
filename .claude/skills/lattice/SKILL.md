---
name: lattice
description: AST-level semantic search (`lat query`), multi-hop structural blast radius (`lat blast`), behavioral commit drift (`lat drift`), and read-only SQLite AST/edge analytics (`lat query --raw`) backed by `.lattice/index.db`. Use BEFORE broad `rg`/`grep` sweeps, full-file reads, or `git log -p` reviews in any indexed repository.
---

# Lattice (`lat`) Code Intelligence & Structural Query Skill

## 1. Tool Selection Matrix

| Task | First Command / MCP Tool | When to Pair with `rg` / `read_file` |
|---|---|---|
| **Concept discovery & bug localization** | `lat query "<concept>" --top-k 10` (or `query_semantic_graph`) | Read ONLY the returned `path:start-end` line ranges instead of full files. Never repeat `lat query` to enumerate callers. |
| **Refactor impact, callers, callees, impls, tests** | `lat blast <symbol> --hops 2 --json` (or `get_symbol_blast_radius`) | Run **one** `rg` / `grep` command afterwards only if 100% literal/macro token recall across all files is needed. |
| **Structural audits, top-N metrics, untested code** | `lat query --raw "<sql>" --json` | Directly query `TEMP.rev_files` joined with `blob_symbols`, `blob_edges`, `file_imports`, `parsed_blobs`. |
| **Behavioral change & regression audit** | `lat drift <revA>..<revB>` (or `get_semantic_drift`) | Separates logic drift (`modified`, `moved_and_modified`) from `formatting_only` and version-bump churn. |
| **Exact regex / literal string / macro sweep** | `rg` / `grep` | Use directly for syntactic strings; do not replace `rg` with repeated `lat query`. |
| **CLI reference & schema help** | `lat help [topic]` / `lat query --help` | Run if unsure of flags or SQLite table columns. |

## 2. Read-Only SQL Schema (`lat query --raw`)

`lat query --raw "<SQL>"` opens `.lattice/index.db` with `SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only = ON` and populates an indexed `TEMP.rev_files` table for `--rev` (default `HEAD`):

- `rev_files (path TEXT, blob_oid BLOB, language TEXT)` — all supported source files in `--rev`
- `parsed_blobs (blob_oid BLOB PRIMARY KEY, language TEXT, had_errors INTEGER)`
- `blob_symbols (blob_oid BLOB, symbol_name TEXT, kind TEXT, start_line INTEGER, end_line INTEGER, raw_hash BLOB, norm_hash BLOB, is_test INTEGER)`
- `blob_edges (blob_oid BLOB, src_symbol TEXT, src_start_line INTEGER, dst_symbol TEXT, edge_kind TEXT, confidence REAL)` — `edge_kind IN ('calls','implements','tested_by','configures')`
- `file_imports (blob_oid BLOB, import_target TEXT)`

### Copy-Pasteable SQL Patterns

1. **Largest production symbols & whether any test calls them:**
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
   WHERE bs.is_test = 0
   ORDER BY lines DESC
   LIMIT 10
   ```
2. **Top-called internal symbols across `--rev`:**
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
3. **Inspect callers of a symbol grouped by file:**
   Run `lat blast <symbol> --hops 1 --json` for `< 5 ms` structured caller + test + config output.
