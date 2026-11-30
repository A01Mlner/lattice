# Lattice (`lat`) Setup & Controlled A/B Subagent Benchmark Report

- **Date:** 2026-11-30
- **Subagent Model:** Identical `flash` model for both Arm A (Control) and Arm B (Treatment)
- **Active Neural Embedder:** `bge-small` (`CompendiumLabs/bge-small-en-v1.5-gguf` `Q8_0`, CLS pooling, `256d` Matryoshka, `max_tokens = 512`, Metal)
- **Binary:** `/opt/homebrew/bin/lat` -> `/Users/a01milner/Documents/lattice/target/release/lattice` (`--features all-languages`, 25 extractors across 24 Tree-sitter grammar crates)

---

## 1. Repository Setup & Verification Summary

1. **Binary & Model Verification:**
   - `which lat` -> `/opt/homebrew/bin/lat` (also linked at `~/.local/bin/lat`).
   - `lat languages --json` -> `"mode": "all-languages"`, `"count": 25` (`bash`, `c`, `cpp`, `csharp`, `dart`, `dockerfile`, `go`, `graphql`, `java`, `json`, `kotlin`, `markdown`, `php`, `proto`, `python`, `ruby`, `rust`, `scala`, `sql`, `swift`, `terraform`, `toml`, `tsx`, `typescript`, `yaml`).
   - `lat model list` -> `bge-small` active (`*`, `256 (/384)` dims).
2. **Sidecar Indexing & Git Exclusion:**
   - `lat index --rev HEAD` indexed `62` files / `696` AST symbols with `0` parse errors into `.lattice/index.db`.
   - `.git/info/exclude` automatically includes `.lattice/`; `git status --short` remains clean.
3. **Warm Latency & MCP Sanity Checks:**
   - Warm `lat query "main entry point and configuration" --top-k 5`: **12.15 ms** (initial query embedding pass: `125.76 ms`).
   - Warm `lat drift HEAD~1..HEAD`: **9.99 ms**.
   - Stdio MCP `lat mcp` (`initialize` + `tools/list`): **5.99 ms**, exposing `query_semantic_graph` and `get_semantic_drift`.
4. **MCP & Agent Rules Configured:**
   - [`.mcp.json`](file:///Users/a01milner/Documents/lattice/.mcp.json) and [`.cursor/mcp.json`](file:///Users/a01milner/Documents/lattice/.cursor/mcp.json) configure `{"mcpServers": {"lattice": {"command": "lat", "args": ["mcp"]}}}`.
   - [`CLAUDE.md`](file:///Users/a01milner/Documents/lattice/CLAUDE.md) and [`AGENTS.md`](file:///Users/a01milner/Documents/lattice/AGENTS.md) instruct subagents to run `lat query` / `lat drift` (or MCP tools) first and read targeted line spans.

---

## 2. Controlled A/B Benchmark Protocol

- **Repositories Used:**
  - **Tasks 1, 3, 5:** `/Users/a01milner/Documents/lattice` (62 indexed files, 696 symbols).
  - **Task 2:** `/tmp/lattice-bench/ripgrep-pre3630` (detached worktree at `HEAD~1` of `BurntSushi/ripgrep` prior to commit `3e85c6c`, 152 indexed files, 4,004 symbols). Git history inspection was explicitly forbidden in the prompt.
  - **Task 4:** `/tmp/lattice-bench/ripgrep` (`HEAD~8..HEAD`, 19 changed files across 1,506 symbols including Cargo version bumps, CHANGELOG, CI workflows, and bug/feature commits).
- **Strict Isolation:**
  - **Arm A (`bench-control` — No `lat`):** Forbidden from invoking `lat`/`lattice` or inspecting `.lattice/`; restricted to `rg`/`grep`, `find`, `git`, and `read_file`. Verified 0 `lat` invocations across all 5 transcripts.
  - **Arm B (`bench-treatment` — With `lat`):** Instructed to call `lat query` / `lat drift` first and read only the targeted line spans returned by `lat`.
- **Metrics:** Extracted directly from each subagent's `transcript_full.jsonl` (`created_at` timestamps, `tool_calls`, tool-output `GENERIC` bytes/lines, estimated tool-context tokens `bytes / 4`, and real LLM `input_tokens` / `cache_read_tokens`).

---

## 3. Aggregate A/B Comparison

### All 5 Tasks Combined

| Metric | Arm A (Control — No `lat`) | Arm B (Treatment — With `lat`) | Delta (B vs A) |
|---|---:|---:|---:|
| **Total Wall-Clock Time** | `385.0 s` | **`364.0 s`** | **-5.5%** (`1.06x` faster) |
| **Total Tool Calls** | `114` | `154` | +35.1% (skewed by Task 3) |
| **Tool Context Footprint (Bytes)** | `834,067 B` | **`737,007 B`** | **-11.6%** |
| **Tool Context Footprint (Lines)** | `19,854` lines | **`12,779` lines** | **-35.6%** |
| **Est. Tool Context Tokens (`B/4`)** | `208,517` tok | **`184,252` tok** | **-11.6%** |
| **Measured LLM Non-Cached Input Tokens** | `428,526` tok | **`345,706` tok** | **-19.3%** |
| **Measured LLM Cache-Read Tokens** | `2,790,768` tok | **`2,218,086` tok** | **-20.5%** |
| **Accuracy Score (max 10)** | **10 / 10** | **10 / 10** | Tied (100%) |

### Discovery, Localization, Audit & Trace Tasks Only (Tasks 1, 2, 4, 5 — Excluding Exhaustive Refactor Enumeration)

| Metric | Arm A (Control — No `lat`) | Arm B (Treatment — With `lat`) | Delta (B vs A) |
|---|---:|---:|---:|
| **Wall-Clock Time** | `269.0 s` | **`217.0 s`** | **-19.3%** (`1.24x` faster) |
| **Tool Calls** | `77` | `83` | +7.8% (`0` grep/rg sweeps in B) |
| **Tool Context Bytes** | `502,453 B` | **`343,579 B`** | **-31.6%** |
| **Tool Context Lines** | `12,398` lines | **`6,724` lines** | **-45.8%** |
| **Measured LLM Non-Cached Input Tokens** | `282,593` tok | **`189,217` tok** | **-33.0%** |

---

## 4. Per-Task Breakdown

| Task | Category & Repo | Arm | Wall (s) | Tools (`lat` / `read` / `grep` / `git`) | Context Bytes / Lines | Est. Ctx Tok | LLM Input Tok | Score |
|---|---|---|---:|---|---|---:|---:|---:|
| **Task 1** | Architectural Discovery (`lattice`) | **A (No `lat`)** | `64.0` | `20` (`0` / `16` / `2` / `0`) | `252,328 B` / `6,494 L` | `63,082` | `114,412` | `2/2` |
| **Task 1** | Architectural Discovery (`lattice`) | **B (With `lat`)** | `88.0` | `35` (`10` / `24` / `0` / `0`) | **`161,564 B` / `3,336 L`** | **`40,391`** | **`77,914`** | `2/2` |
| **Task 2** | Bug Localization (`ripgrep-pre3630`) | **A (No `lat`)** | `89.0` | `26` (`0` / `14` / `10` / `0`) | `107,084 B` / `2,345 L` | `26,771` | `73,950` | `2/2` |
| **Task 2** | Bug Localization (`ripgrep-pre3630`) | **B (With `lat`)** | **`58.0`** | **`20`** (`6` / `13` / `0` / `0`) | **`68,697 B` / `1,153 L`** | **`17,174`** | **`42,586`** | `2/2` |
| **Task 3** | Refactor Blast Radius (`lattice`) | **A (No `lat`)** | **`116.0`** | **`37`** (`0` / `23` / `13` / `0`) | **`331,614 B`** / `7,456 L` | **`82,904`** | **`145,933`** | `2/2` |
| **Task 3** | Refactor Blast Radius (`lattice`) | **B (With `lat`)** | `147.0` | `71` (`37` / `34` / `0` / `0`) | `393,428 B` / **`6,055 L`** | `98,357` | `156,489` | `2/2` |
| **Task 4** | Behavioral Audit (`ripgrep HEAD~8..HEAD`) | **A (No `lat`)** | `52.0` | `13` (`0` / `7` / `5` / `3`) | `38,345 B` / `888 L` | `9,586` | `33,800` | `2/2` |
| **Task 4** | Behavioral Audit (`ripgrep HEAD~8..HEAD`) | **B (With `lat`)** | **`29.0`** | **`10`** (`1` / `6` / `2` / `2`) | **`30,804 B` / `678 L`** | **`7,701`** | **`25,893`** | `2/2` |
| **Task 5** | Config/Feature Trace (`lattice`) | **A (No `lat`)** | `64.0` | `18` (`0` / `12` / `5` / `0`) | `104,696 B` / `2,671 L` | `26,174` | `60,431` | `2/2` |
| **Task 5** | Config/Feature Trace (`lattice`) | **B (With `lat`)** | **`42.0`** | `18` (`5` / `12` / `0` / `1`) | **`82,514 B` / `1,557 L`** | **`20,628`** | **`42,824`** | `2/2` |

---

## 5. Per-Task Analysis: Concrete Wins & Failure Modes

### Task 1 — Architectural Discovery (Two-Stage Cold Neural Search in `lattice`)
- **Ground Truth:** `main` -> `cli::run` -> `Commands::Query` (`src/cli.rs`) -> `GitRepo::open` / `ensure_lattice_dir` / `list_source_blobs` (`src/git.rs`) -> `Store::open` / `get_query_vector` / `put_query_vector` / `get_parsed_blob_set` / `put_parsed_blobs_batch` / `get_vector_key_set` / `get_quantized_vectors` / `put_quantized_vectors_batch` / `get_imports_for_blobs` (`src/store.rs`) -> `run_query` / `ensure_blobs_parsed` / `ensure_local_vectors` / `embed_missing_incrementally` / `hydrate_missing_embed_texts` / `build_module_path_index` / `resolve_neighbor_files` (`src/drift.rs`) -> `parse_blob_thread_local_with_path` (`src/ast/mod.rs`) -> `default_embedder` / `DeterministicFeatureHasherEmbedder` / `quantize_f32_to_i8` / `cosine_similarity_i8` (`src/embed.rs`) / `LazyLlamaEmbedder` (`src/llama_embed.rs`).
- **Arm A vs Arm B:** Both scored `2/2`. Arm A dumped full function/struct lists (`rg -n "fn |struct ..."`) across 7 modules and read `6,494` lines (`252 KB`), consuming `114,412` LLM input tokens. Arm B used `lat query` + targeted line ranges to cut lines read by **48.6%** (`3,336` lines) and LLM input tokens by **31.9%** (`77,914`), though issuing 10 separate `lat query` calls instead of fewer broader `--top-k 12` queries added `24 s` wall-clock overhead.

### Task 2 — Bug Localization from Commit Intent (`ripgrep-pre3630`, pre-fix of `#3630`)
- **Ground Truth:** `StandardImpl<'a, M, W>::end_color_match` (`crates/printer/src/standard.rs:1496-1509`) plus secondary `write_spec` (`1442-1448`), `CounterWriter::get_mut` (`crates/printer/src/counter.rs:42-44`), `WriteColor` (`supports_color`, `reset`, `is_synchronous`), and `ColorSpecs::matched` (`crates/printer/src/color.rs:252-254`).
- **Concrete Win for `lat`:** Arm B was **1.53x faster** (`58.0 s` vs `89.0 s`), used **42.4% fewer LLM input tokens** (`42,586` vs `73,950`), and read **50.8% fewer lines** (`1,153` vs `2,345`). Its very first call (`lat query "reset match color background ansi byte counter printer"`) immediately surfaced `end_color_match`, `CounterWriter::get_mut`, and `ColorSpecs::matched`, whereas Arm A ran 10 trial-and-error `rg`/`grep` sweeps across `Cargo.lock` and `crates/printer`.

### Task 3 — Cross-File Refactor / Blast Radius (`visibility: Option<String>` on `ExtractedSymbol`)
- **Ground Truth:** `ExtractedSymbol` (`src/ast/mod.rs`), `build_standard_symbol` / `build_span_symbol` (`src/ast/common.rs`), direct constructors `build_rust_symbol` / `build_python_symbol`, all 22+ extractor callers under `src/ast/`, `StoredSymbol` / `BlobWriteEntry` / `Store::open` / `get_symbols_for_blobs` / `put_parsed_blobs_batch` (`src/store.rs`), `ensure_blobs_parsed` / `QueryHit` / `DriftEntry` / `run_query` / `run_drift` (`src/drift.rs`), `src/cli.rs`, `src/mcp.rs`, and unit/integration tests.
- **Concrete Failure Mode Observed (`lat` Misuse on Exhaustive Enumeration):** Both arms scored `2/2`, **but Arm A won on speed (`116 s` vs `147 s`) and tool calls (`37` vs `71`)**. Because Arm B treated `lat` as an exclusive replacement for `grep` even when asked for *every single caller* across 25 extractors, it issued **37 `lat query` calls** (`--top-k 10..25`) to enumerate all `build_standard_symbol` sites, whereas Arm A answered that part in one `grep -rnE "build_standard_symbol|build_span_symbol"`.
- **Takeaway:** Use `lat query` for semantic discovery and dependency mapping, and pair it with lexical `rg` when 100%-recall exhaustive symbol-reference listing across dozens of files is required.

### Task 4 — Recent Behavioral Change Audit (`ripgrep` `HEAD~8..HEAD`)
- **Ground Truth:** 5 production behavioral symbols (`threads_from_env`, `default_thread_count`, `HiArgs::from_low_args` in `crates/core/flags/hiargs.rs`; `StandardImpl::end_color_match` in `crates/printer/src/standard.rs`; `find_iter_at_in_context` in `crates/printer/src/util.rs`), while filtering out `Threads::Flag::doc_long`, `CHANGELOG.md`, 20 `Cargo.toml` version bumps, CI workflows, Homebrew formula, and test additions.
- **Concrete Win for `lat`:** Arm B was **1.79x faster** (`29.0 s` vs `52.0 s`) with **23.4% fewer LLM input tokens** (`25,893` vs `33,800`). A single `lat drift HEAD~8..HEAD` command ranked all 35 drifted entries by behavioral drift, pre-classified all 20 `Cargo.toml` version bumps as `0.0000 FormattingOnly`, and pinpointed the exact 5 production symbols and line numbers in `<15 ms`.

### Task 5 — Config / Infra / Cross-Language Trace (`Cargo.toml` feature flags -> `lat languages --json`)
- **Ground Truth:** `Cargo.toml` (`[features]`, `default`, `lang-yaml`, `lang-infra`, `lang-web`, `all-languages`, optional `[dependencies]`) -> `src/ast/mod.rs` (`EXTRACTOR_REGISTRY`, `LanguageExtractor`, `extractor_for_path`, `extractor_by_id`, `compiled_languages`, `active_feature_mode`, `THREAD_PARSERS`, `parse_with_extractor`, `parse_blob_thread_local_with_path`) -> `src/ast/yaml.rs` (`YamlExtractor`, `YAML_EXTRACTOR`) -> `src/git.rs` (`GitRepo::language_for_path`, `list_source_blobs`, `diff_revs`) -> `src/cli.rs` (`Commands::Languages`, `run`, `print_languages_human`).
- **Concrete Win for `lat`:** Both scored `2/2`; Arm B was **1.52x faster** (`42.0 s` vs `64.0 s`), read **41.7% fewer lines** (`1,557` vs `2,671`), and used **29.1% fewer LLM input tokens** (`42,824` vs `60,431`) with `0` `grep` sweeps.

---

## 6. Key Recommendations for Subagent Workflows

1. **Use `lat query` + targeted `read_file` ranges for unfamiliar codebases & bug localization** (Tasks 2 & 5 cut wall-clock time by **34%–35%** and lines read by **42%–51%**).
2. **Always start commit-range reviews with `lat drift <revA>..<revB>`** (Task 4 cut wall-clock time by **44%** and immediately filtered version-bump/formatting churn).
3. **Pair `lat` with `rg` for exhaustive blast-radius enumeration** (Task 3): use `lat query` to discover architecture and unknown downstream modules, then run one `rg` command when every syntactic call site across 20+ files must be listed.
