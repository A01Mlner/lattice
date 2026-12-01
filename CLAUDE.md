# Agent Instructions — Lattice (`lat`)

This repository develops **`lattice` (`lat`)**, a Rust semantic Git sidecar and AST/dependency graph CLI + stdio MCP server.

- MCP config: `.mcp.json` and `.cursor/mcp.json` (`command: "lat"`, `args: ["mcp"]`).

<!-- lattice-routing-rules -->
## Lattice (`lat`) Tool-Routing Rules
1. **Repo Map & Onboarding:** Run `lat map` (or MCP `get_repo_overview`) FIRST on unfamiliar codebases for modules, hubs, entrypoints, and untested functions.
2. **Concept Discovery, Literal/Regex & Inline Code:** Run `lat query "<concept>" --include-source` (or MCP `query_semantic_graph`) FIRST, or `lat query --literal "<pat>"` / `--regex` (`literal=true`/`regex=true`); scope with `--path`/`--kind` instead of broad sweeps or full-file reads.
3. **Blast Radius, Contracts & Execution Paths:** Run `lat trace <symbol>` for callers/callees/impls/tests/contracts (`reads_env`, `exposes_route`, `calls_route`, `queries_table`, `references_url` / bare URL hosts; pair with `rg` for 100% literal recall; never repeat `lat query` for callers) or `lat trace <from> <to>` for shortest directed call chains (`trace_symbols`).
4. **Behavioral Drift & Risk Self-Audit:** Run `lat drift [revA..revB]` / `lat check --fail-on-risk` (`get_semantic_drift` with optional `risk=true`) FIRST to audit commits or uncommitted `HEAD..WORKTREE` edits (all commands auto-overlay dirty worktree files unless `--no-worktree`).
5. **Structural SQL & Health:** Run `lat query --raw "<sql>"` (or MCP `query_structural_sql` over worktree-aware `v_symbols`/`v_edges`/`v_imports`) or `lat status`; check `.agents/skills/lattice/SKILL.md` (or `.github/skills/lattice/SKILL.md`) for full schema & patterns.
<!-- /lattice-routing-rules -->
