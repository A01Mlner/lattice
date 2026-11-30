# Agent Instructions — Lattice (`lat`) Semantic Sidecar

This repository uses **`lattice` (`lat`)** as an AST-level semantic index, typed call/dependency graph (`blob_edges`), and semantic drift engine (`.lattice/index.db`), and exposes an MCP server via `lat mcp`.

## Tool-Routing Rules for Agents & Subagents

1. **Concept Discovery & Bug Localization (`lat query` / `query_semantic_graph`):**
   - Always run first when searching by intent/behavior, locating unfamiliar modules, or finding symbols without knowing exact identifier names.
   - Read only the targeted symbol line ranges returned by `lat` rather than ingesting entire source files.

2. **Blast Radius & Refactor Impact (`lat blast` / `get_symbol_blast_radius` + `rg`):**
   - Run `lat blast <symbol>` (or MCP `get_symbol_blast_radius`) first to trace structural upstream callers, downstream callees, trait/interface implementations, covering tests, and linked config keys across 1–3 hops.
   - Pair with `rg` whenever 100%-recall literal string, macro, or cross-file syntactic reference enumeration across the entire repository is required.
   - **Never** run repeated `lat query` calls to enumerate all callers of a known identifier.

3. **Behavioral Change Audits (`lat drift` / `get_semantic_drift`):**
   - Run first when inspecting commit ranges (`<revA>..<revB>`) or diagnosing regressions to rank symbols by AST/semantic drift rather than formatting, comment, or dependency churn.

4. **MCP Server:**
   - Configured in `.mcp.json` and `.cursor/mcp.json` (`command: "lat"`, `args: ["mcp"]`), exposing `query_semantic_graph`, `get_symbol_blast_radius`, and `get_semantic_drift`.
