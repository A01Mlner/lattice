# Lattice (`lat`) v0.9 Release Verification & Feature-Utilization Benchmark Report

- **Date:** 2026-11-30
- **Subagent Model:** `flash` across all 6 v0.9 benchmark runs
- **Active Neural Embedder:** `bge-small` (`CompendiumLabs/bge-small-en-v1.5-gguf` `Q8_0`, CLS pooling, `256d` Matryoshka, `max_tokens = 512`, Metal via `LocalLlamaEmbedder`)
- **Binary:** `/opt/homebrew/bin/lat` -> `/Users/a01milner/Documents/lattice/target/release/lattice` (`lattice 0.9.0`, `--features all-languages`, 25 extractors across 24 Tree-sitter grammar crates, `PRAGMA user_version = 5`)
- **Previous Baseline Reports:** [`SUBAGENT_BENCHMARK_V8.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V8.md), [`SUBAGENT_BENCHMARK_V7.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V7.md), [`SUBAGENT_BENCHMARK_V6.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V6.md)

---

## 1. v0.9 Implementation & Verification Summary

1. **`lat --version` / `-V` & `lat status` ([`src/cli.rs`](file:///Users/a01milner/Documents/lattice/src/cli.rs), [`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs), [`src/git.rs`](file:///Users/a01milner/Documents/lattice/src/git.rs)):**
   - `lat --version` and `lat -V` print `lattice 0.9.0` (`Cargo.toml` bumped to `0.9.0`; MCP `initialize` reports `serverInfo.version = "0.9.0"`).
   - `lat status` reports Git health (`branch`, `head_sha`, `dirty_files`, `.git/info/exclude`, `post-commit` & `post-checkout` hooks), per-language counts, parsed blobs, symbol & `blob_edges` totals, `.lattice/index.db` size, `(model_id, dims)` embedding coverage %, active backend (`backend_detail()`), and live 1-phrase embedding ping without mutating or creating `.lattice/index.db` on uninitialized repos.
   - Verified in this repository (`HEAD` `39e2d35`): `73` files (`66` unique parsed blobs, `863` symbols, `3,010` edges), **851/851 (100.0%)** embeddings on `LocalLlamaEmbedder (bge-small, dims=256, detail=metal (model.gguf))`, ping **healthy (92.12 ms)**.
2. **GitHub Copilot Support in `lat init-ai` ([`src/init_ai.rs`](file:///Users/a01milner/Documents/lattice/src/init_ai.rs)):**
   - `--tools all` now includes `agents,claude,codex,copilot,cursor,gemini`.
   - Added [`SKILL.md`](file:///Users/a01milner/Documents/lattice/.github/skills/lattice/SKILL.md), [`copilot-instructions.md`](file:///Users/a01milner/Documents/lattice/.github/copilot-instructions.md), and [`mcp.json`](file:///Users/a01milner/Documents/lattice/.vscode/mcp.json) (`servers.lattice` with `"type": "stdio"`), plus `"type": "local"` on [`.mcp.json`](file:///Users/a01milner/Documents/lattice/.mcp.json) (and optional `.github/mcp.json` when present).
   - Re-running `lat init-ai --json` returned `status: "unchanged"` across all **10** generated targets.
3. **`lat map`, Unified `lat trace <symbol> [to_symbol]`, Inline Source & Universal `--worktree` ([`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs), [`src/mcp.rs`](file:///Users/a01milner/Documents/lattice/src/mcp.rs)):**
   - `lat map` (`get_repo_overview`) summarizes scope, languages, top modules, hub symbols, entrypoints, and largest untested production functions.
   - `lat trace` (`trace_symbols`) unifies 1-arg radial blast radius (`lat blast` kept as hidden Clap alias; `get_symbol_blast_radius` kept for MCP backwards compatibility) and 2-arg shortest directed BFS execution paths across `blob_edges` + `file_imports`.
   - Added `--include-source` (`--max-tokens 4000`), `--path`, `--kind`, and universal `--worktree` / `--no-worktree` in-memory `TreeSnapshot` overlay (including untracked files via `git status --porcelain=v1 -z --untracked-files=all` and `gix` SHA-1 hashing without polluting SQLite).
4. **Automated Test Suites & Feature Matrix:**
   - `cargo test` (default features): **11** unit tests + **22** integration tests passed, **0** failed.
   - `cargo test --features all-languages`: **11** unit tests + **27** integration tests passed, **0** failed.
   - `cargo check --no-default-features`, `--features lang-infra`, and `--features lang-web`: all passed with **0** errors.

---

## 2. v0.9 Feature-Utilization & Utility Benchmark Design

To evaluate which v0.9 capabilities `flash` coding agents **organically** choose to invoke (without any CLI flags or subcommands hinted in the task prompts) and measure speed/token impact versus [`SUBAGENT_BENCHMARK_V8.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V8.md), we tested **6 tasks** across **3 isolated repositories** under `/tmp/lattice-bench-v9/`:

- **`ripgrep-pre3630`** (`4a51093`, warmed via `lat init --no-hooks` + `lat init-ai --force`: `152` parsed blobs, `4,004` symbols committed): **Task 1** (Architectural Onboarding) and **Task 2** (Bug Localization — identical prompt to v0.8 Task 2).
- **`lattice-clean`** (`39e2d35`, warmed: `73` files, `893` committed index symbols): **Task 3** (Refactor Blast Radius for `ExtractedSymbol` — identical prompt to v0.8 Task 3), **Task 4** (Cross-Module Call-Chain Tracing), and **Task 6** (Cross-Module Fan-In & Untested Hotspot Audit — extending v0.8 Task 5).
- **`lattice-dirty`** (warmed at `39e2d35`, then dirtied with a behavioral edit to `src/drift.rs::estimate_tokens`, pure formatting/comment churn in `src/store.rs::FlatQuantizedVectors::contains_key`, and untracked `src/worktree_probe.rs::verify_worktree_health`): **Task 5** (Uncommitted Working-Tree Audit & Impact Analysis).

All 6 transcripts were audited programmatically: **0** reads or commands outside the assigned target directory, and **0** `git log` / `git show` / `git diff` commands in Task 2.

---

## 3. Organic v0.9 Feature Adoption Matrix (Zero Prompt Hints)

Each cell shows `<subcommand or flag invocations>` across the 6 tasks (`lat` shell turns may chain multiple subcommands):

| Feature | T1 (Onboard) | T2 (BugLoc) | T3 (Refactor) | T4 (CallChain) | T5 (Worktree) | T6 (FanIn+Hotspot) | Tasks Adopting |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lat map` | `1` | `1` | `0` | `0` | `0` | `1` | **3 / 6 (50%)** |
| `lat status` | `1` | `0` | `0` | `0` | `0` | `0` | **1 / 6 (17%)** |
| `lat query` (semantic) | `0` | `2` | `0` | `0` | `0` | `0` | **1 / 6 (17%)** |
| `lat query --raw` | `8` | `0` | `0` | `0` | `0` | `9` | **2 / 6 (33%)** |
| `lat trace <sym>` (1-arg) | `3` | `1` | `5` | `0` | `4` | `4` | **5 / 6 (83%)** |
| `lat trace <from> <to>` (2-arg) | `0` | `0` | `0` | `2` | `0` | `0` | **1 / 6 (17%, 100% of path tasks)** |
| `lat drift` (no args / auto-worktree) | `0` | `0` | `0` | `0` | `3` | `0` | **1 / 6 (17%, 100% of drift tasks)** |
| `--include-source` | `0` | `3` | `0` | `2` | `2` | `0` | **3 / 6 (50%)** |
| `--path` / `--kind` | `0` | `2` / `1` | `0` | `0` | `0` | `0` | **1 / 6 (17%)** |
| `--no-worktree` (clean `HEAD`) | `0` | `0` | `0` | `0` | `0` | `14` | **1 / 6 (17%)** |
| Legacy `lat blast` / `lat help` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | **0 / 6 (0%)** |

> Key adoption signal: `flash` used `lat trace` cleanly in **all 6 tasks** (1-arg radial in 5, 2-arg path in T4) with **0** `lat blast` calls and **0** `lat help` calls, and selected the right v0.9 primitive first (`lat map` on T1/T6, `lat query --include-source --path` on T2, `lat trace <from> <to>` on T4, zero-arg `lat drift` on T5).

---

## 4. Per-Task Performance & Token Results (All 6 Tasks)

> Tool counts match [`SUBAGENT_BENCHMARK_V8.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V8.md) methodology: `tools = run_command + read_file + send_message` (where chained `run_command`s executing `lat ... && rg ...` or multiple `lat` commands count as one `lat` tool turn).

| Task | Category & Repo | Wall (s) | Tools (`lat` / `read` / `grep` / `git` / `sh`) | Context Bytes / Lines | LLM Non-Cached Input Tok | Cache-Read Tok | Output Tok | Score |
|---|---|---:|---|---|---:|---:|---:|---:|
| **T1** | Architectural Onboarding (`ripgrep-pre3630`) | `61.0` | `18` (`8` / `9` / `0` / `0` / `0`) | `46,038 B` / `547 L` | `47,126` | `223,252` | `9,128` | `2 / 2` |
| **T2** | Bug Localization (`ripgrep-pre3630`) | `140.0` | `27` (`4` / `12` / `9` / `0` / `1`) | `137,697 B` / `3,022 L` | `86,922` | `739,783` | `25,658` | `2 / 2` |
| **T3** | Refactor Blast Radius (`lattice-clean`) | `102.0` | `50` (`3` / `34` / `10` / `0` / `2`) | `359,046 B` / `7,704 L` | `154,812` | `1,189,906` | `15,601` | `2 / 2` |
| **T4** | Call-Chain Tracing (`lattice-clean`) | `43.0` | `22` (`2` / `17` / `2` / `0` / `0`) | `91,446 B` / `1,770 L` | `47,873` | `197,687` | `7,874` | `2 / 2` |
| **T5** | Dirty Worktree Audit (`lattice-dirty`) | `31.0` | `8` (`4` / **`0`** / `1` / `1` / `1`) | `22,955 B` / `287 L` | `25,852` | `77,206` | `4,305` | `2 / 2` |
| **T6** | Fan-In & Untested Hotspots (`lattice-clean`) | `61.0` | `16` (`12` / `1` / `2` / `0` / `0`) | `63,044 B` / `221 L` | `41,895` | `134,137` | `10,532` | `2 / 2` |
| **Total** | **All 6 Tasks** | **`438.0`** | **`141` (`33` / `73` / `24` / `1` / `4`)** | **`720,226 B` / `13,551 L`** | **`404,480`** | **`2,561,971`** | **`73,098`** | **`12 / 12`** |

---

## 5. Direct v0.8 (Arm C) vs v0.9 Comparison (Tasks 2, 3, and 6)

Comparing identical `flash` model runs using [`SUBAGENT_BENCHMARK_V8.md`](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V8.md) Arm C baselines (note: v0.9 T3 ran on the larger v0.9 codebase with `Map*`/`Trace*`/`Status*` structs added, and v0.9 T6 added an extra untested-hotspots requirement on top of v0.8 T5):

| Task | Metric | v0.8 Arm C | v0.9 (`bench-v9-skill`) | Delta (v0.9 vs v0.8) | v0.9 Features Driving Delta |
|---|---|---:|---:|---:|---|
| **T2 (Bug Localization)** | Wall-clock time | `165.0 s` | **`140.0 s`** | **-15.2%** (`1.18x` faster) | `lat map` + `lat query --include-source --path` + `lat trace --include-source` |
| **T2 (Bug Localization)** | Total tool calls / `read_file` | `45` (`22` read) | **`27` (`12` read)** | **-40.0% tools / -45.5% reads** | Inline source bodies eliminated 10 follow-up `read_file` turns |
| **T2 (Bug Localization)** | Non-cached / Cache-read tok | `96,977` / `861,230` | **`86,922` / `739,783`** | **-10.4% / -14.1%** | Scoped `--path crates/printer` + `--kind function,method` |
| **T3 (Refactor Impact)** | Wall-clock time | `110.0 s` | **`102.0 s`** | **-7.3%** | `lat trace` unified callers/callees/impls/tests in 3 shell turns (vs 7 `lat` turns in v0.8) |
| **T3 (Refactor Impact)** | Non-cached / Cache-read tok | `133,853` / `1,479,624` | `154,812` / **`1,189,906`** | +15.7% / **-19.6%** | Cache-read tokens dropped `-289,718`; v0.9 had larger `drift.rs` (`+Map`/`Trace`/`Status`) |
| **T6 (Fan-In + Hotspots)** | Wall-clock time | `71.0 s` | **`61.0 s`** | **-14.1%** | `lat map` + `lat query --raw` + `lat trace` solved fan-in **and** extra untested-hotspot audit |
| **T6 (Fan-In + Hotspots)** | `read_file` / Context lines | `6` read / `428 L` | **`1` read / `221 L`** | **-83.3% reads / -48.4% lines** | `--no-worktree` kept `HEAD` exact; `lat map` surfaced untested hotspots in `< 15 ms` |
| **T6 (Fan-In + Hotspots)** | Non-cached / Cache-read tok | `41,659` / `180,295` | `41,895` / **`134,137`** | +0.6% / **-25.6%** | Added untested-hotspot audit at essentially flat input tokens |

---

## 6. Key Empirical Takeaways

1. **Targeted Feature Adoption Worked Without Explicit Prompting:**
   - **T5 (`lattice-dirty`)** completed a full uncommitted worktree behavioral-vs-formatting classification plus 1-hop caller/callee impact analysis in **`31.0 s`** with **`0` `read_file` calls** (`25,852` non-cached input tokens, `287` context lines) by combining zero-arg `lat drift` with `lat trace --include-source`.
   - **T4 (`lattice-clean` path tracing)** solved both multi-hop execution chains (`cli::run -> Store::put_parsed_blobs_batch` in 3 hops and `handle_tool_call -> parse_blob_thread_local_with_path` in 4 hops) in **`43.0 s`** using 2-arg `lat trace <from> <to> --include-source --json`.
   - **T2 (`ripgrep-pre3630` bug localization)** showed the biggest direct v0.8-to-v0.9 jump: **`--include-source`** + **`--path`/`--kind`** cut total tool calls by **40.0%** (`45` -> `27`), `read_file` calls by **45.5%** (`22` -> `12`), wall time by **15.2%**, and non-cached input tokens by **10.4%**.
2. **Remaining Optimization Opportunity (Observed in T3 & T4):**
   - T3 (`lattice-clean` refactor impact) used `lat trace` **without** `--include-source`, falling back to `34` `read_file` calls (`359 KB`), whereas T2/T4/T5 used `--include-source` (`<= 17` reads, `0` reads on T5). Even on T4, after `lat trace <from> <to> --include-source` returned exact hop bodies, the subagent still opened `17` `read_file` spans to double-check equal-length sibling branches. Ensuring `--include-source` stays crisp for multi-symbol audits (and noting when sibling-branch verification isn't needed) can trim `read_file` turns further.
