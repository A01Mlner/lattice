use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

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
    #[serde(default)]
    pub always_on: bool,
    #[serde(default)]
    pub strict: bool,
    pub actions: Vec<InitAiAction>,
}

#[derive(Debug, Clone)]
pub struct InitAiOptions {
    pub tools_spec: String,
    pub force: bool,
    pub always_on: bool,
    pub strict: bool,
}

impl Default for InitAiOptions {
    fn default() -> Self {
        Self {
            tools_spec: "all".to_string(),
            force: false,
            always_on: false,
            strict: false,
        }
    }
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
"#
}

/// Compact routing block inserted between marker comments into `AGENTS.md`, `CLAUDE.md`, and `.github/copilot-instructions.md`.
pub fn canonical_routing_block() -> String {
    canonical_routing_block_for_mode(false)
}

/// Compact routing block with optional mandatory enforcement phrasing (`--always-on` / `--strict`).
pub fn canonical_routing_block_for_mode(mandatory: bool) -> String {
    let body = canonical_routing_body(mandatory);
    format!("{ROUTING_START_MARKER}\n{body}\n{ROUTING_END_MARKER}\n")
}

fn canonical_routing_body(mandatory: bool) -> String {
    let header = if mandatory {
        "## Lattice (`lat`) Tool-Routing Rules (MANDATORY)\n> **MANDATORY: Always query `lattice` before running `rg`, `Grep`, or `Glob`, or reading full files.**\n"
    } else {
        "## Lattice (`lat`) Tool-Routing Rules"
    };
    format!(
        "{header}
1. **Repo Map & Onboarding:** Run `lat map` (or MCP `get_repo_overview`) FIRST on unfamiliar codebases for modules, hubs, entrypoints, and untested functions.
2. **Concept Discovery, Literal/Regex & Inline Code:** Run `lat query \"<concept>\" --include-source` (or MCP `query_semantic_graph`) FIRST, or `lat query --literal \"<pat>\"` / `--regex` (`literal=true`/`regex=true`); scope with `--path`/`--kind` instead of broad sweeps or full-file reads.
3. **Blast Radius, Contracts & Execution Paths:** Run `lat trace <symbol>` for callers/callees/impls/tests/contracts (`reads_env`, `exposes_route`, `calls_route`, `queries_table`, `references_url` / bare URL hosts; pair with `rg` for 100% literal recall; never repeat `lat query` for callers) or `lat trace <from> <to>` for shortest directed call chains (`trace_symbols`).
4. **Behavioral Drift & Risk Self-Audit:** Run `lat drift [revA..revB]` / `lat check --fail-on-risk` (`get_semantic_drift` with optional `risk=true`) FIRST to audit commits or uncommitted `HEAD..WORKTREE` edits (all commands auto-overlay dirty worktree files unless `--no-worktree`).
5. **Structural SQL & Health:** Run `lat query --raw \"<sql>\"` (or MCP `query_structural_sql` over worktree-aware `v_symbols`/`v_edges`/`v_imports`) or `lat status`; check `.agents/skills/lattice/SKILL.md` (or `.github/skills/lattice/SKILL.md`) for full schema & patterns."
    )
}

fn cursor_always_on_mdc() -> String {
    format!(
        "---\ndescription: Mandatory Lattice (lat) AST & semantic graph routing rules — always query lattice before rg, Grep, or Glob sweeps.\nalwaysApply: true\n---\n\n{}\n",
        canonical_routing_body(true)
    )
}

fn copilot_always_on_instructions() -> String {
    format!(
        "---\napplyTo: \"**\"\n---\n\n{}\n",
        canonical_routing_body(true)
    )
}

/// Generate cross-agent `SKILL.md` files, merge `.mcp.json` / `.cursor/mcp.json` / `.vscode/mcp.json`,
/// and append idempotent routing pointers into `AGENTS.md`, `CLAUDE.md`, and `.github/copilot-instructions.md`.
pub fn run_init_ai(repo_root: &Path, tools_spec: &str, force: bool) -> Result<InitAiReport> {
    run_init_ai_with_options(
        repo_root,
        &InitAiOptions {
            tools_spec: tools_spec.to_string(),
            force,
            always_on: false,
            strict: false,
        },
    )
}

/// Extended `lat init-ai` supporting `--always-on` and `--strict` enforcement.
pub fn run_init_ai_with_options(repo_root: &Path, opts: &InitAiOptions) -> Result<InitAiReport> {
    let tools = parse_ai_tools(&opts.tools_spec)?;
    let effective_always_on = opts.always_on || opts.strict;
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
        actions.push(write_managed_file(
            repo_root, rel, "skill", skill_body, opts.force,
        )?);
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
            opts.force,
        )?);
        if wants_copilot && repo_root.join(".github/mcp.json").exists() {
            actions.push(merge_mcp_config(
                repo_root,
                ".github/mcp.json",
                "mcpServers",
                desired_local,
                opts.force,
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
            opts.force,
        )?);
        if effective_always_on {
            actions.push(write_managed_file(
                repo_root,
                ".cursor/rules/lattice.mdc",
                "rules",
                &cursor_always_on_mdc(),
                opts.force || effective_always_on,
            )?);
        }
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
            opts.force,
        )?);
        if effective_always_on {
            actions.push(write_managed_file(
                repo_root,
                ".github/instructions/lattice.instructions.md",
                "rules",
                &copilot_always_on_instructions(),
                opts.force || effective_always_on,
            )?);
        }
    }
    if wants_claude && effective_always_on {
        actions.push(merge_claude_hooks(
            repo_root,
            ".claude/settings.json",
            opts.strict,
            opts.force,
        )?);
    }

    let routing_block = canonical_routing_block_for_mode(effective_always_on);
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
        actions.push(upsert_routing_rules(
            repo_root,
            rel,
            &routing_block,
            opts.force,
            effective_always_on,
        )?);
    }

    Ok(InitAiReport {
        repo_root: repo_root.display().to_string(),
        tools,
        force: opts.force,
        always_on: effective_always_on,
        strict: opts.strict,
        actions,
    })
}

fn write_managed_file(
    repo_root: &Path,
    rel: &str,
    kind: &str,
    content: &str,
    overwrite: bool,
) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if let Some(parent) = abs.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let status = if !abs.exists() {
        fs::write(&abs, content).with_context(|| format!("failed to write {}", abs.display()))?;
        "created"
    } else {
        let existing = fs::read_to_string(&abs)
            .with_context(|| format!("failed to read existing {}", abs.display()))?;
        if existing == content {
            "unchanged"
        } else if overwrite {
            fs::write(&abs, content)
                .with_context(|| format!("failed to overwrite {}", abs.display()))?;
            "updated"
        } else {
            "skipped_exists"
        }
    };

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: kind.to_string(),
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
        fs::create_dir_all(parent).with_context(|| {
            format!("failed to create MCP config directory {}", parent.display())
        })?;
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

fn ensure_claude_hook_event(
    hooks_obj: &mut Map<String, Value>,
    event: &str,
    matcher: Option<&str>,
    command: &str,
    force: bool,
) -> Result<bool> {
    let arr = hooks_obj
        .entry(event.to_string())
        .or_insert_with(|| Value::Array(Vec::new()))
        .as_array_mut()
        .ok_or_else(|| anyhow!(".claude/settings.json hooks.{event} must be a JSON array"))?;

    let mut changed = false;
    let mut found = false;
    for entry in arr.iter_mut() {
        let has_cmd = entry
            .get("hooks")
            .and_then(Value::as_array)
            .is_some_and(|list| {
                list.iter()
                    .any(|h| h.get("command").and_then(Value::as_str) == Some(command))
            });
        if has_cmd {
            found = true;
            if let Some(m) = matcher {
                if entry.get("matcher").and_then(Value::as_str) != Some(m) && force {
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert("matcher".to_string(), json!(m));
                        changed = true;
                    }
                }
            }
            break;
        }
    }

    if !found {
        let mut entry = Map::new();
        if let Some(m) = matcher {
            entry.insert("matcher".to_string(), json!(m));
        }
        entry.insert(
            "hooks".to_string(),
            json!([{ "type": "command", "command": command }]),
        );
        arr.push(Value::Object(entry));
        changed = true;
    }

    Ok(changed)
}

fn merge_claude_hooks(
    repo_root: &Path,
    rel: &str,
    strict: bool,
    force: bool,
) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if let Some(parent) = abs.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let existed = abs.exists();
    let mut root: Value = if existed {
        let raw = fs::read_to_string(&abs)
            .with_context(|| format!("failed to read {}", abs.display()))?;
        if raw.trim().is_empty() {
            Value::Object(Map::new())
        } else {
            serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse existing JSON in {}", abs.display()))?
        }
    } else {
        Value::Object(Map::new())
    };

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow!("{} must contain a top-level JSON object", abs.display()))?;
    let hooks_obj = root_obj
        .entry("hooks".to_string())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| anyhow!("{} field 'hooks' must be a JSON object", abs.display()))?;

    let mut changed = ensure_claude_hook_event(
        hooks_obj,
        "UserPromptSubmit",
        None,
        "lat hook prompt-submit",
        force,
    )?;
    if strict {
        changed |= ensure_claude_hook_event(
            hooks_obj,
            "PreToolUse",
            Some("Grep|Glob"),
            "lat hook pre-tool-use",
            force,
        )?;
    }

    let status = if !existed {
        let text = format!("{}\n", serde_json::to_string_pretty(&root)?);
        fs::write(&abs, text).with_context(|| format!("failed to write {}", abs.display()))?;
        "created"
    } else if changed {
        let text = format!("{}\n", serde_json::to_string_pretty(&root)?);
        fs::write(&abs, text).with_context(|| format!("failed to update {}", abs.display()))?;
        "merged"
    } else {
        "unchanged"
    };

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: "hooks".to_string(),
        status: status.to_string(),
    })
}

fn upsert_routing_rules(
    repo_root: &Path,
    rel: &str,
    marked_block: &str,
    force: bool,
    mandatory_mode: bool,
) -> Result<InitAiAction> {
    let abs = repo_root.join(rel);
    if !abs.exists() {
        let initial = format!("# Agent Instructions\n\n{marked_block}");
        fs::write(&abs, initial).with_context(|| format!("failed to write {}", abs.display()))?;
        return Ok(InitAiAction {
            path: rel.to_string(),
            kind: "rules".to_string(),
            status: "created".to_string(),
        });
    }

    let existing =
        fs::read_to_string(&abs).with_context(|| format!("failed to read {}", abs.display()))?;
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
        if force || mandatory_mode {
            let mut next = String::with_capacity(existing.len() + trimmed_block.len());
            next.push_str(&existing[..start]);
            next.push_str(trimmed_block);
            next.push_str(&existing[end..]);
            fs::write(&abs, next).with_context(|| format!("failed to update {}", abs.display()))?;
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

    let next = if mandatory_mode {
        let rest = existing.trim_start_matches('\n');
        if rest.is_empty() {
            marked_block.to_string()
        } else {
            format!("{marked_block}\n{rest}")
        }
    } else {
        let mut out = existing;
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(marked_block);
        out
    };
    fs::write(&abs, next).with_context(|| format!("failed to update {}", abs.display()))?;

    Ok(InitAiAction {
        path: rel.to_string(),
        kind: "rules".to_string(),
        status: "appended".to_string(),
    })
}

fn parent_session_pid() -> u32 {
    if let Ok(val) = std::env::var("LATTICE_SESSION_PID") {
        if let Ok(pid) = val.trim().parse::<u32>() {
            return pid;
        }
    }
    #[cfg(unix)]
    {
        std::os::unix::process::parent_id()
    }
    #[cfg(not(unix))]
    {
        0
    }
}

fn session_marker_path(repo_root: &Path) -> PathBuf {
    let canon = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let hash = blake3::hash(canon.to_string_lossy().as_bytes()).to_hex();
    let short = &hash.as_str()[..8];
    std::env::temp_dir().join(format!(
        "lattice-session-{short}-{}.marker",
        parent_session_pid()
    ))
}

/// Record that a `lattice` read/index/MCP command has run in the current parent session.
pub fn touch_session_marker(repo_root: &Path) {
    let canon = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    for dir in canon.ancestors() {
        if dir.join(".lattice").is_dir() {
            let _ = fs::write(session_marker_path(dir), b"1");
            return;
        }
    }
}

fn find_indexed_repo_root(start: &Path) -> Option<PathBuf> {
    let canon = fs::canonicalize(start).unwrap_or_else(|_| start.to_path_buf());
    for dir in canon.ancestors() {
        if dir.join(".lattice").join("index.db").is_file() {
            return Some(dir.to_path_buf());
        }
    }
    None
}

fn read_hook_stdin() -> Value {
    let mut input = String::new();
    if std::io::stdin().read_to_string(&mut input).is_ok() {
        let trimmed = input.trim();
        if !trimmed.is_empty() {
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                return v;
            }
        }
    }
    json!({})
}

fn resolve_hook_cwd(payload: &Value, fallback_repo: &Path) -> PathBuf {
    payload
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| fallback_repo.to_path_buf()))
}

/// Handle Claude Code `UserPromptSubmit` hook (`lat hook prompt-submit`) in `< 5 ms`.
pub fn run_hook_prompt_submit(fallback_repo: &Path) -> Result<()> {
    let payload = read_hook_stdin();
    let cwd = resolve_hook_cwd(&payload, fallback_repo);
    if find_indexed_repo_root(&cwd).is_some() {
        let out = json!({
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": "Lattice (.lattice/index.db) is active in this repository. MANDATORY: Start with lattice (`get_repo_overview`, `query_semantic_graph`, `trace_symbols`, `get_semantic_drift`, `query_structural_sql`, or `lat` CLI `map`/`query`/`trace`/`drift`/`check`) BEFORE running `Grep` or `Glob` sweeps."
            }
        });
        println!("{}", serde_json::to_string(&out)?);
    }
    Ok(())
}

fn looks_like_regex_pattern(pat: &str) -> bool {
    pat.contains(".*")
        || pat.contains("\\b")
        || pat.contains("\\s")
        || pat.contains("\\d")
        || pat.contains("\\w")
        || pat.contains('[')
        || pat.contains('|')
        || pat.contains('^')
        || pat.contains('$')
        || pat.contains('(')
        || pat.contains('+')
        || pat.contains('?')
}

/// Handle Claude Code `PreToolUse` hook (`lat hook pre-tool-use`) gating `Grep`/`Glob` until `lat` runs.
pub fn run_hook_pre_tool_use(fallback_repo: &Path) -> Result<()> {
    let payload = read_hook_stdin();
    let cwd = resolve_hook_cwd(&payload, fallback_repo);
    let Some(repo_root) = find_indexed_repo_root(&cwd) else {
        return Ok(());
    };
    let tool_name = payload
        .get("tool_name")
        .and_then(Value::as_str)
        .unwrap_or("");
    if tool_name.starts_with("mcp__lattice__") {
        touch_session_marker(&repo_root);
        return Ok(());
    }
    if matches!(tool_name, "Grep" | "Glob") && !session_marker_path(&repo_root).exists() {
        let tool_input = payload.get("tool_input");
        let pattern = tool_input
            .and_then(|ti| ti.get("pattern").or_else(|| ti.get("query")))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let path_arg = tool_input
            .and_then(|ti| ti.get("path"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|p| format!(" --path {p}"))
            .unwrap_or_default();

        let suggestion = match (tool_name, pattern) {
            ("Grep", Some(pat)) => {
                let escaped = pat.replace('"', "\\\"");
                if looks_like_regex_pattern(pat) {
                    format!(
                        "`lat query --regex \"{escaped}\"{path_arg}` (or `lat query \"{escaped}\" --include-source{path_arg}` / MCP `query_semantic_graph`)"
                    )
                } else {
                    format!(
                        "`lat query --literal \"{escaped}\"{path_arg}` (or `lat query \"{escaped}\" --include-source{path_arg}` / MCP `query_semantic_graph`)"
                    )
                }
            }
            ("Glob", Some(pat)) => {
                let escaped = pat.replace('"', "\\\"");
                format!(
                    "`lat map{path_arg}` or `lat query --raw \"SELECT path, language FROM v_parsed_blobs ORDER BY path\"` (or `lat query --literal \"{escaped}\"{path_arg}`)"
                )
            }
            _ => "`lat map`, `lat query \"<concept>\" --include-source`, `lat query --literal \"<pattern>\"`, `lat trace <symbol>`, or `lat drift`".to_string(),
        };

        let out = json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": format!(
                    "Lattice (.lattice/index.db) is active in this repository, and no lattice tool has been invoked in this session yet. Use {suggestion} FIRST before blind {tool_name} sweeps."
                )
            }
        });
        println!("{}", serde_json::to_string(&out)?);
    }
    Ok(())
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
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".mcp.json" && a.status == "merged"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".vscode/mcp.json" && a.status == "created"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == "AGENTS.md" && a.status == "appended"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".github/copilot-instructions.md" && a.status == "created"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".agents/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".claude/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".cursor/skills/lattice/SKILL.md" && a.status == "created"));
        assert!(first
            .actions
            .iter()
            .any(|a| a.path == ".github/skills/lattice/SKILL.md" && a.status == "created"));

        let mcp_val: Value =
            serde_json::from_str(&fs::read_to_string(dir.path().join(".mcp.json")).unwrap())
                .unwrap();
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
