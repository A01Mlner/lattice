use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const ROUTING_START_MARKER: &str = "<!-- lattice-routing-rules -->";
pub const ROUTING_END_MARKER: &str = "<!-- /lattice-routing-rules -->";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitAiAction {
    pub path: String,
    pub kind: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitAiReport {
    pub repo_root: String,
    pub tools: Vec<String>,
    pub force: bool,
    pub actions: Vec<InitAiAction>,
}

/// Parse comma-separated `--tools` specification (`all|copilot,claude,cursor,codex,gemini,agents`).
pub fn parse_ai_tools(spec: &str) -> Result<Vec<String>> {
    let mut set = BTreeSet::new();
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "all" => {
                for t in ["agents", "claude", "codex", "copilot", "cursor", "gemini"] {
                    set.insert(t.to_string());
                }
            }
            "agents" | "claude" | "codex" | "copilot" | "cursor" | "gemini" => {
                set.insert(tok);
            }
            other => {
                return Err(anyhow!(
                    "unknown AI tool '{other}'. Expected one or more of: all, copilot, claude, cursor, codex, gemini, agents"
                ));
            }
        }
    }
    if set.is_empty() {
        return Err(anyhow!(
            "empty --tools list. Expected: all, copilot, claude, cursor, codex, gemini, agents"
        ));
    }
    Ok(set.into_iter().collect())
}

/// Canonical `SKILL.md` installed for AI coding agents via `lat init-ai`.
pub fn canonical_skill_markdown() -> &'static str {
    r#"---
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
"#
}

/// Compact routing block inserted between marker comments into `AGENTS.md`, `CLAUDE.md`, and `.github/copilot-instructions.md`.
pub fn canonical_routing_block() -> String {
    format!(
        "{ROUTING_START_MARKER}
## Lattice (`lat`) Tool-Routing Rules
1. **Repo Map & Onboarding:** Run `lat map` (or MCP `get_repo_overview`) FIRST on unfamiliar codebases for modules, hubs, entrypoints, and untested functions.
2. **Concept Discovery & Inline Code:** Run `lat query \"<concept>\" --include-source` (or MCP `query_semantic_graph`) FIRST; scope with `--path`/`--kind` instead of broad sweeps or full-file reads.
3. **Blast Radius & Execution Paths:** Run `lat trace <symbol>` for callers/callees/impls/tests (pair with `rg` for 100% literal recall; never repeat `lat query` for callers) or `lat trace <from> <to>` for shortest directed call chains (`trace_symbols`).
4. **Behavioral & Worktree Drift:** Run `lat drift [revA..revB]` (`get_semantic_drift`) FIRST to audit commits or uncommitted `HEAD..WORKTREE` edits (all commands auto-overlay dirty worktree files unless `--no-worktree`).
5. **Structural SQL & Health:** Run `lat query --raw \"<sql>\"` (or MCP `query_structural_sql` over worktree-aware `v_symbols`/`v_edges`/`v_imports`) or `lat status`; check `.agents/skills/lattice/SKILL.md` (or `.github/skills/lattice/SKILL.md`) for full schema & patterns.
{ROUTING_END_MARKER}\n"
    )
}

/// Generate cross-agent `SKILL.md` files, merge `.mcp.json` / `.cursor/mcp.json` / `.vscode/mcp.json`,
/// and append idempotent routing pointers into `AGENTS.md`, `CLAUDE.md`, and `.github/copilot-instructions.md`.
pub fn run_init_ai(repo_root: &Path, tools_spec: &str, force: bool) -> Result<InitAiReport> {
    let tools = parse_ai_tools(tools_spec)?;
    let has = |name: &str| tools.iter().any(|t| t == name);
    let wants_universal = has("agents") || has("codex") || has("gemini");
    let wants_claude = has("claude");
    let wants_cursor = has("cursor");
    let wants_copilot = has("copilot");

    let mut actions = Vec::new();
    let skill_body = canonical_skill_markdown();

    let mut skill_targets: Vec<&str> = Vec::new();
    if wants_universal {
        skill_targets.push(".agents/skills/lattice/SKILL.md");
    }
    if wants_claude {
        skill_targets.push(".claude/skills/lattice/SKILL.md");
    }
    if wants_cursor {
        skill_targets.push(".cursor/skills/lattice/SKILL.md");
    }
    if wants_copilot {
        skill_targets.push(".github/skills/lattice/SKILL.md");
    }
    for rel in skill_targets {
        actions.push(write_skill_file(repo_root, rel, skill_body, force)?);
    }

    if wants_claude || wants_copilot {
        let desired_local = json!({
            "type": "local",
            "command": "lat",
            "args": ["mcp"]
        });
        actions.push(merge_mcp_config(
            repo_root,
            ".mcp.json",
            "mcpServers",
            desired_local.clone(),
            force,
        )?);
        if wants_copilot && repo_root.join(".github/mcp.json").exists() {
            actions.push(merge_mcp_config(
                repo_root,
                ".github/mcp.json",
                "mcpServers",
                desired_local,
                force,
            )?);
        }
    }
    if wants_cursor {
        let desired_cursor = json!({
            "command": "lat",
            "args": ["mcp"]
        });
        actions.push(merge_mcp_config(
            repo_root,
            ".cursor/mcp.json",
            "mcpServers",
            desired_cursor,
            force,
        )?);
    }
    if wants_copilot {
        let desired_vscode = json!({
            "type": "stdio",
            "command": "lat",
            "args": ["mcp"]
        });
        actions.push(merge_mcp_config(
            repo_root,
            ".vscode/mcp.json",
            "servers",
            desired_vscode,
            force,
        )?);
    }

    let routing_block = canonical_routing_block();
    let mut rule_targets: Vec<&str> = Vec::new();
    if wants_universal {
        rule_targets.push("AGENTS.md");
    }
    if wants_claude {
        rule_targets.push("CLAUDE.md");
    }
    if wants_copilot {
        rule_targets.push(".github/copilot-instructions.md");
    }
    for rel in rule_targets {
        actions.push(upsert_routing_rules(repo_root, rel, &routing_block, force)?);
    }

    Ok(InitAiReport {
        repo_root: repo_root.display().to_string(),
        tools,
        force,
        actions,
    })
}

fn write_skill_file(repo_root: &Path, rel: &str, content: &str, force: bool) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if let Some(parent) = abs.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create skill directory {}", parent.display()))?;
    }

    let status = if !abs.exists() {
        fs::write(&abs, content)
            .with_context(|| format!("failed to write skill {}", abs.display()))?;
        "created"
    } else {
        let existing = fs::read_to_string(&abs)
            .with_context(|| format!("failed to read existing skill {}", abs.display()))?;
        if existing == content {
            "unchanged"
        } else if force {
            fs::write(&abs, content)
                .with_context(|| format!("failed to overwrite skill {}", abs.display()))?;
            "updated"
        } else {
            "skipped_exists"
        }
    };

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: "skill".to_string(),
        status: status.to_string(),
    })
}

fn merge_mcp_config(
    repo_root: &Path,
    rel: &str,
    servers_key: &str,
    desired_lattice: Value,
    force: bool,
) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if let Some(parent) = abs.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create MCP config directory {}", parent.display()))?;
    }

    if !abs.exists() {
        let mut servers = Map::new();
        servers.insert("lattice".to_string(), desired_lattice);
        let mut root = Map::new();
        root.insert(servers_key.to_string(), Value::Object(servers));
        let text = format!("{}\n", serde_json::to_string_pretty(&Value::Object(root))?);
        fs::write(&abs, text)
            .with_context(|| format!("failed to write MCP config {}", abs.display()))?;
        return Ok(InitAiAction {
            path: rel.to_string(),
            kind: "mcp".to_string(),
            status: "created".to_string(),
        });
    }

    let raw = fs::read_to_string(&abs)
        .with_context(|| format!("failed to read MCP config {}", abs.display()))?;
    let mut root: Value = if raw.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse existing JSON in {}", abs.display()))?
    };

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow!("{} must contain a top-level JSON object", abs.display()))?;

    let servers_val = root_obj
        .entry(servers_key.to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers = servers_val.as_object_mut().ok_or_else(|| {
        anyhow!(
            "{} field '{servers_key}' must be a JSON object",
            abs.display()
        )
    })?;

    let status = match servers.get("lattice") {
        Some(existing) if *existing == desired_lattice => "unchanged",
        Some(_) if force => {
            servers.insert("lattice".to_string(), desired_lattice);
            let text = format!("{}\n", serde_json::to_string_pretty(&root)?);
            fs::write(&abs, text)
                .with_context(|| format!("failed to update MCP config {}", abs.display()))?;
            "updated"
        }
        Some(_) => "skipped_exists",
        None => {
            servers.insert("lattice".to_string(), desired_lattice);
            let text = format!("{}\n", serde_json::to_string_pretty(&root)?);
            fs::write(&abs, text)
                .with_context(|| format!("failed to merge MCP config {}", abs.display()))?;
            "merged"
        }
    };

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: "mcp".to_string(),
        status: status.to_string(),
    })
}

fn upsert_routing_rules(
    repo_root: &Path,
    rel: &str,
    marked_block: &str,
    force: bool,
) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if !abs.exists() {
        let initial = format!("# Agent Instructions\n\n{marked_block}");
        fs::write(&abs, initial)
            .with_context(|| format!("failed to write {}", abs.display()))?;
        return Ok(InitAiAction {
            path: rel.to_string(),
            kind: "rules".to_string(),
            status: "created".to_string(),
        });
    }

    let existing = fs::read_to_string(&abs)
        .with_context(|| format!("failed to read {}", abs.display()))?;
    let trimmed_block = marked_block.trim_end_matches('\n');

    if let (Some(start), Some(end_rel)) = (
        existing.find(ROUTING_START_MARKER),
        existing
            .find(ROUTING_START_MARKER)
            .and_then(|s| existing[s..].find(ROUTING_END_MARKER)),
    ) {
        let end = start + end_rel + ROUTING_END_MARKER.len();
        let current_section = &existing[start..end];
        if current_section == trimmed_block {
            return Ok(InitAiAction {
                path: rel.to_string(),
                kind: "rules".to_string(),
                status: "unchanged".to_string(),
            });
        }
        if force {
            let mut next = String::with_capacity(existing.len() + trimmed_block.len());
            next.push_str(&existing[..start]);
            next.push_str(trimmed_block);
            next.push_str(&existing[end..]);
            fs::write(&abs, next)
                .with_context(|| format!("failed to update {}", abs.display()))?;
            return Ok(InitAiAction {
                path: rel.to_string(),
                kind: "rules".to_string(),
                status: "updated".to_string(),
            });
        }
        return Ok(InitAiAction {
            path: rel.to_string(),
            kind: "rules".to_string(),
            status: "skipped_exists".to_string(),
        });
    }

    let mut next = existing;
    if !next.is_empty() && !next.ends_with('\n') {
        next.push('\n');
    }
    if !next.is_empty() && !next.ends_with("\n\n") {
        next.push('\n');
    }
    next.push_str(marked_block);
    fs::write(&abs, next).with_context(|| format!("failed to append to {}", abs.display()))?;

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: "rules".to_string(),
        status: "appended".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parse_ai_tools_expands_all_and_validates_unknown() {
        let all = parse_ai_tools("all").unwrap();
        assert_eq!(
            all,
            vec!["agents", "claude", "codex", "copilot", "cursor", "gemini"]
        );
        let subset = parse_ai_tools("copilot, claude").unwrap();
        assert_eq!(subset, vec!["claude", "copilot"]);
        assert!(parse_ai_tools("unknown_tool").is_err());
    }

    #[test]
    fn init_ai_merges_mcp_and_preserves_custom_rules_idempotently() {
        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join(".mcp.json"),
            r#"{"mcpServers":{"other":{"command":"npx","args":["demo"]}},"customKey":true}"#,
        )
        .unwrap();
        fs::write(
            dir.path().join("AGENTS.md"),
            "# Project Rules\n\nKeep custom instructions intact.\n",
        )
        .unwrap();

        let first = run_init_ai(dir.path(), "all", false).unwrap();
        assert!(first.actions.iter().any(|a| a.path == ".mcp.json" && a.status == "merged"));
        assert!(first.actions.iter().any(|a| a.path == ".vscode/mcp.json" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == "AGENTS.md" && a.status == "appended"));
        assert!(first.actions.iter().any(|a| a.path == ".github/copilot-instructions.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".agents/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".claude/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".cursor/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".github/skills/lattice/SKILL.md" && a.status == "created"));

        let mcp_val: Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(".mcp.json")).unwrap()).unwrap();
        assert_eq!(mcp_val["customKey"], json!(true));
        assert_eq!(mcp_val["mcpServers"]["other"]["command"], json!("npx"));
        assert_eq!(mcp_val["mcpServers"]["lattice"]["type"], json!("local"));
        assert_eq!(mcp_val["mcpServers"]["lattice"]["command"], json!("lat"));

        let vscode_val: Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(".vscode/mcp.json")).unwrap())
                .unwrap();
        assert_eq!(vscode_val["servers"]["lattice"]["type"], json!("stdio"));
        assert_eq!(vscode_val["servers"]["lattice"]["command"], json!("lat"));

        let agents_md = fs::read_to_string(dir.path().join("AGENTS.md")).unwrap();
        assert!(agents_md.contains("Keep custom instructions intact."));
        assert!(agents_md.contains(ROUTING_START_MARKER));
        assert!(agents_md.contains(ROUTING_END_MARKER));

        let second = run_init_ai(dir.path(), "all", false).unwrap();
        assert!(second.actions.iter().all(|a| a.status == "unchanged"));
    }
}
