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

/// Parse comma-separated `--tools` specification (`all|claude,cursor,codex,gemini,agents`).
pub fn parse_ai_tools(spec: &str) -> Result<Vec<String>> {
    let mut set = BTreeSet::new();
    for raw in spec.split(',') {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "all" => {
                for t in ["agents", "claude", "codex", "cursor", "gemini"] {
                    set.insert(t.to_string());
                }
            }
            "agents" | "claude" | "codex" | "cursor" | "gemini" => {
                set.insert(tok);
            }
            other => {
                return Err(anyhow!(
                    "unknown AI tool '{other}'. Expected one or more of: all, claude, cursor, codex, gemini, agents"
                ));
            }
        }
    }
    if set.is_empty() {
        return Err(anyhow!(
            "empty --tools list. Expected: all, claude, cursor, codex, gemini, agents"
        ));
    }
    Ok(set.into_iter().collect())
}

/// Canonical `SKILL.md` installed for AI coding agents via `lat init-ai`.
pub fn canonical_skill_markdown() -> &'static str {
    r#"---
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
"#
}

/// Compact 8-line routing block inserted between marker comments into `AGENTS.md` and `CLAUDE.md`.
pub fn canonical_routing_block() -> String {
    format!(
        "{ROUTING_START_MARKER}
## Lattice (`lat`) Tool-Routing Rules
1. **Concept Discovery & Bug Localization:** Run `lat query \"<concept>\"` (or MCP `query_semantic_graph`) FIRST; read only the returned `path:start-end` line spans instead of whole files.
2. **Blast Radius & Callers:** Run `lat blast <symbol>` (or MCP `get_symbol_blast_radius`) FIRST for 1–3 hop callers/callees/impls/tests/configs; pair with `rg` when 100% literal/macro recall is needed. Never repeat `lat query` to enumerate callers.
3. **Behavioral Drift Audit:** Run `lat drift <revA>..<revB>` (or MCP `get_semantic_drift`) FIRST to isolate logic changes from formatting or version-bump churn.
4. **Structural & Metric Audits:** Run `lat query --raw \"<sql>\"` (joins `TEMP.rev_files` with `blob_symbols`/`blob_edges`); run `lat help` or read `.agents/skills/lattice/SKILL.md` for schema & examples.
{ROUTING_END_MARKER}\n"
    )
}

/// Generate cross-agent `SKILL.md` files, merge `.mcp.json` / `.cursor/mcp.json`,
/// and append idempotent routing pointers into `AGENTS.md` / `CLAUDE.md`.
pub fn run_init_ai(repo_root: &Path, tools_spec: &str, force: bool) -> Result<InitAiReport> {
    let tools = parse_ai_tools(tools_spec)?;
    let has = |name: &str| tools.iter().any(|t| t == name);
    let wants_universal = has("agents") || has("codex") || has("gemini");
    let wants_claude = has("claude");
    let wants_cursor = has("cursor");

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
    for rel in skill_targets {
        actions.push(write_skill_file(repo_root, rel, skill_body, force)?);
    }

    let mut mcp_targets: Vec<&str> = Vec::new();
    if wants_claude {
        mcp_targets.push(".mcp.json");
    }
    if wants_cursor {
        mcp_targets.push(".cursor/mcp.json");
    }
    for rel in mcp_targets {
        actions.push(merge_mcp_config(repo_root, rel, force)?);
    }

    let routing_block = canonical_routing_block();
    let mut rule_targets: Vec<&str> = Vec::new();
    if wants_universal {
        rule_targets.push("AGENTS.md");
    }
    if wants_claude {
        rule_targets.push("CLAUDE.md");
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

fn merge_mcp_config(repo_root: &Path, rel: &str, force: bool) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if let Some(parent) = abs.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create MCP config directory {}", parent.display()))?;
    }

    let desired_lattice = json!({
        "command": "lat",
        "args": ["mcp"]
    });

    if !abs.exists() {
        let doc = json!({
            "mcpServers": {
                "lattice": desired_lattice
            }
        });
        let text = format!("{}\n", serde_json::to_string_pretty(&doc)?);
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
        .entry("mcpServers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let servers = servers_val.as_object_mut().ok_or_else(|| {
        anyhow!(
            "{} field 'mcpServers' must be a JSON object",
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
        assert_eq!(all, vec!["agents", "claude", "codex", "cursor", "gemini"]);
        let subset = parse_ai_tools("claude, cursor").unwrap();
        assert_eq!(subset, vec!["claude", "cursor"]);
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
        assert!(first.actions.iter().any(|a| a.path == "AGENTS.md" && a.status == "appended"));
        assert!(first.actions.iter().any(|a| a.path == ".agents/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".claude/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first.actions.iter().any(|a| a.path == ".cursor/skills/lattice/SKILL.md" && a.status == "created"));

        let mcp_val: Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(".mcp.json")).unwrap()).unwrap();
        assert_eq!(mcp_val["customKey"], json!(true));
        assert_eq!(mcp_val["mcpServers"]["other"]["command"], json!("npx"));
        assert_eq!(mcp_val["mcpServers"]["lattice"]["command"], json!("lat"));

        let agents_md = fs::read_to_string(dir.path().join("AGENTS.md")).unwrap();
        assert!(agents_md.contains("Keep custom instructions intact."));
        assert!(agents_md.contains(ROUTING_START_MARKER));
        assert!(agents_md.contains(ROUTING_END_MARKER));

        let second = run_init_ai(dir.path(), "all", false).unwrap();
        assert!(second.actions.iter().all(|a| a.status == "unchanged"));
    }
}
