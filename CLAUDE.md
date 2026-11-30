# Agent Instructions — Lattice (`lat`)

This repository develops **`lattice` (`lat`)**, a Rust semantic Git sidecar and AST/dependency graph CLI + stdio MCP server.

- MCP config: `.mcp.json` and `.cursor/mcp.json` (`command: "lat"`, `args: ["mcp"]`).

<!-- lattice-routing-rules -->
## Lattice (`lat`) Tool-Routing Rules
1. **Concept Discovery & Bug Localization:** Run `lat query "<concept>"` (or MCP `query_semantic_graph`) FIRST; read only the returned `path:start-end` line spans instead of whole files.
2. **Blast Radius & Callers:** Run `lat blast <symbol>` (or MCP `get_symbol_blast_radius`) FIRST for 1–3 hop callers/callees/impls/tests/configs; pair with `rg` when 100% literal/macro recall is needed. Never repeat `lat query` to enumerate callers.
3. **Behavioral Drift Audit:** Run `lat drift <revA>..<revB>` (or MCP `get_semantic_drift`) FIRST to isolate logic changes from formatting or version-bump churn.
4. **Structural & Metric Audits:** Run `lat query --raw "<sql>"` (joins `TEMP.rev_files` with `blob_symbols`/`blob_edges`); run `lat help` or read `.agents/skills/lattice/SKILL.md` for schema & examples.
<!-- /lattice-routing-rules -->
