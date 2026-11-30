# Agent Instructions — Lattice (`lat`) Semantic Sidecar

This repository uses **`lattice` (`lat`)** as an AST-level semantic index and drift engine (`.lattice/index.db`) and exposes an MCP server via `lat mcp`.

## Required Subagent Workflow

1. **Semantic Symbol Discovery First (`lat query` / `query_semantic_graph`):**
   - Before running broad `rg`/`grep` sweeps or reading full files to understand unfamiliar modules, call `lat query "<concept>" --top-k 8` (or MCP `query_semantic_graph`) to locate exact AST symbols, line spans, and 1-hop `imports` / `neighbor_files` in one shot.
   - Read only the targeted symbol line ranges returned by `lat` rather than ingesting entire source files.

2. **Behavioral Drift Audit First (`lat drift` / `get_semantic_drift`):**
   - Before reviewing recent changes, auditing commits, or diagnosing regressions, run `lat drift <revA>..<revB>` (or MCP `get_semantic_drift`) to rank symbols by AST/semantic drift rather than formatting, comment, or whitespace churn.

3. **MCP Server:**
   - Configured in `.mcp.json` and `.cursor/mcp.json` (`command: "lat"`, `args: ["mcp"]`), exposing `query_semantic_graph` and `get_semantic_drift`.
