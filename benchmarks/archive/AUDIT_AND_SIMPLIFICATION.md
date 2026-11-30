# Pragmatic Codebase Audit & Simplification Blueprint — `lattice` (`lat`)

> **Audit Baseline:** `main` @ `57751dd` | **17,647 LOC** across 36 Rust files (`src/`) | **74 tracked supported files**, **67 unique blobs**, **870/900 symbols**, **3,011 edges**, **44 tests** (`33` integration + `11` unit).
> **Methodology:** Every metric, hotspot, dead-symbol candidate, and coupling claim below was generated first via `lat status`, `lat map --top 20`, `lat query --raw`, `lat trace`, `lat query`, and `lat drift`, then verified with `git grep` and targeted file reads.
> **Scope:** Zero new features. Pure deletion, collapse, bug removal, and hot-path de-allocation — preserving all 44 tests and public CLI/MCP contracts.

---

## Executive Summary

`lattice` has strong core ideas (content-addressed SQLite WAL cache, thread-local Tree-sitter parsers, quantized `i8` slab vectors, worktree overlay without DB pollution), but it shows classic **rapid LLM-assisted accretion**:

- **22.7% of the entire crate** lives in a single 4,011-line god-file ([`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs)) hosting **7 unrelated subsystems** and four 350–640-line monster functions.
- **39.5% of the crate (6,971 LOC)** sits in `src/ast/`, where 25 language extractors repeat ~1,100 LOC of identical trait/struct ceremony and ~1,500+ LOC of copy-pasted Tree-sitter cursor loops.
- **~540 LOC** in [`src/store.rs`](file:///Users/a01milner/Documents/lattice/src/store.rs) copy-pastes the exact same `> 1500 full scan / <= 1500 chunked IN (?)` SQL bifurcation **10 separate times**.
- **7 real latent bugs / performance cliffs** were caught hiding inside defensive boilerplate — including `lat mcp` reloading the entire GGUF Llama model on **every single tool call**, `lat status` and `lat drift` spawning `git status` twice per invocation, `matches_path_prefix` having a dead allocation + prefix bug, and `lat drift` reporting `0.0000` drift on a `+148 -16` line edit to `cli::run`.

**Total conservative cut potential:** **~4,200–5,100 LOC deleted (-24% to -29% of `src/`)**, 10x+ faster warm MCP queries, 400x smaller LCS diff memory, and cleaner module boundaries — with zero broken tests.

### Quantitative Footprint (`lat query --raw` + `wc -l`)

| File / Area | LOC | Symbols | Largest Production Symbol(s) | Primary Smell |
|---|---:|---:|---|---|
| [`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs) | 4,011 | 77 | `run_drift_with_options` (638 L), `run_trace_radial` (612 L), `run_query` (414 L), `run_trace_path` (367 L), `run_map` (204 L), `ensure_blobs_parsed` (175 L), `run_status` (162 L) | 7-subsystem god-file, 3x–6x copy-paste loops, heavy `String`/`BlobRef` cloning |
| `src/ast/*.rs` (24 langs) | 5,775 | 270 | `extract_rust_node` (212 L), `walk_csharp` (189 L), `walk_ts` (181 L), `extract_yaml_document` (136 L), `walk_kotlin` (119 L) | 25x trait boilerplate (792 L) + repetitive recursive walkers |
| [`src/cli.rs`](file:///Users/a01milner/Documents/lattice/src/cli.rs) | 1,567 | 26 | `run` (428 L), `build_help_document` (225 L), `Commands` (218 L) | Unflattened CLI args, 270 L hand-rolled help engine, `unsafe set_var`, hidden bench cmds |
| [`src/store.rs`](file:///Users/a01milner/Documents/lattice/src/store.rs) | 1,345 | 41 | `Store` impl (918 L), `execute_readonly_raw_sql` (104 L), `Store::open` (100 L) | 10x copy-pasted chunked SQL, per-row `Vec<u8>` allocs, uncached `prepare(&format!)` |
| [`src/embed.rs`](file:///Users/a01milner/Documents/lattice/src/embed.rs) | 800 | 65 | `DeterministicFeatureHasherEmbedder::embed_text_fast` (119 L) | Per-call 3-`Vec` `FastFeatTable` allocs |
| [`src/git.rs`](file:///Users/a01milner/Documents/lattice/src/git.rs) | 688 | 32 | `GitRepo::diff_revs` (120 L), `GitRepo::resolve_snapshot` (80 L) | Redundant `git status` subprocesses, identical `Hook*` structs, unused `TreeSnapshot` fields/method |
| [`src/model_registry.rs`](file:///Users/a01milner/Documents/lattice/src/model_registry.rs) | 634 | 20 | `install_model` (111 L), `import_model` (87 L) | Duplicated staging/manifest/smoke-test/rename pipeline |
| [`src/mcp.rs`](file:///Users/a01milner/Documents/lattice/src/mcp.rs) | 627 | 12 | `handle_tool_call` (240 L), `dispatch_request` (237 L) | Manual `Value::get` plumbing, 5x `execute_*` wrappers, **reloads GGUF model per call** |
| [`src/ast/common.rs`](file:///Users/a01milner/Documents/lattice/src/ast/common.rs) + [`mod.rs`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs) | 1,196 | 45 | `is_noise_callee` (154 L), `serialize_normalized_ast` (85 L) | Dead `collect_preceding_comments`, single-use `BufPushExt`, 5x `parse_blob*`, 63 L `active_feature_mode` |
| [`src/init_ai.rs`](file:///Users/a01milner/Documents/lattice/src/init_ai.rs) + [`src/llama_embed.rs`](file:///Users/a01milner/Documents/lattice/src/llama_embed.rs) | 991 | 55 | `LlamaCppEmbedder::embed_batch_inner` (94 L), `run_init_ai` (101 L) | Dead `device_name`, env-var global coupling |
| **Total `src/`** | **17,647** | **567+** | **34 symbols >= 100 LOC** | — |

---

## 1. God-Files & Structural Bloat

### 1.1 Anatomy of [`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs) (4,011 LOC, 77 symbols)

`src/drift.rs` started as the AST drift calculator and mutated into the dumping ground for **every single engine command in the crate**. `lat query --raw` reveals 7 distinct subsystems glued together with ad-hoc helpers:

| Line Range | Lines | Subsystem | Coupled With |
|---|---:|---|---|
| [`L25-L207`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L25-L207) | 183 | DTOs for Drift, Query, Index, Init + internal `BlobRef`/`SymOcc` | Everything |
| [`L209-L326`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L209-L326) | 118 | Path/kind filters + source budget extraction | Query, Trace, Map |
| [`L328-L719`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L328-L719) | 392 | Blob parse/hydration/embedding pipeline (`ensure_blobs_parsed`, `ensure_local_vectors`, `embed_missing_incrementally`) | All 6 commands (`lat trace` confirmed 6 callers) |
| [`L723-L921`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L723-L921) | 199 | `run_init`, `run_index*`, `run_raw_query*` | Pipeline |
| [`L924-L1337`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L924-L1337) | 414 | `run_query` (lexical, exact neural, 2-stage neural) | Pipeline, Filters, Imports |
| [`L1341-L2087`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1341-L2087) | 747 | `run_drift*`, bipartite matching, `lcs_line_delta` | Pipeline |
| [`L2089-L2252`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2089-L2252) | 164 | Module path index & neighbor file resolution (`KNOWN_EXTS`) | Query, Trace |
| [`L2254-L3630`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2254-L3630) | 1,377 | Trace/Blast/Map/Status DTOs + `run_trace_radial` (612 L) + `run_trace_path` (367 L) | Pipeline, Imports, Filters |
| [`L3633-L4011`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3633-L4011) | 379 | `run_map` (204 L) + `run_status` (162 L) | Pipeline, Git, Store |

#### Surgical Split Plan (Zero API Breakage)
Convert `src/drift.rs` into a directory module `src/drift/` with `pub use` re-exports in `src/drift/mod.rs` so every external import (`crate::drift::*`, `lattice::drift::*`) compiles unchanged:

```text
src/drift/
├── mod.rs          (~60 L)  — re-exports + shared SnapshotPrep/Filter/SourceBudget helpers
├── pipeline.rs     (~300 L) — ensure_blobs_parsed, ensure_blob_edges_indexed, vector hydration, run_init, run_index, run_raw_query
├── query.rs        (~240 L) — QueryOptions/Report + deduplicated run_query
├── diff.rs         (~360 L) — DriftStatus/Entry/Report, run_drift_with_options, 2-row lcs_line_delta
├── imports.rs      (~130 L) — ModulePathIndex + cached neighbor resolution
├── graph.rs        (~520 L) — shared SymbolIndex + run_trace_radial + run_trace_path
├── map.rs          (~160 L) — MapOptions/Report + run_map
└── status.rs       (~130 L) — StatusOptions/Report + run_status
```

#### Intra-Function Collapses Inside `src/drift.rs` (Before or During Split)
1. **`run_query` ([`L924-L1337`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L924-L1337), 414 L -> ~210 L):**
   - The `vectors.index.par_iter().map(|(nh, &idx)| cosine_similarity_i8(...))` loop is copy-pasted **3 times** ([`L1010-L1022`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1010-L1022), [`L1080-L1092`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1080-L1092), [`L1136-L1148`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1136-L1148)). Extract one `score_vectors_par(&FlatQuantizedVectors, &QuantizedVec) -> HashMap<&str, f32>`.
   - The candidate filter/score loop (`for b in tree_blobs { ... for s in syms { ... } }`) is copy-pasted **3 times** ([`L1024-L1049`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1024-L1049), [`L1094-L1119`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1094-L1119), [`L1219-L1252`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1219-L1252)), plus a 4th near-clone at [`L1153-L1169`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1153-L1169). Collapse into one `collect_candidates(...)` helper.
2. **`run_drift_with_options` ([`L1352-L1989`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1352-L1989), 638 L -> ~320 L):**
   - `DriftEntry { ... }` literal construction is copy-pasted **6 times** ([`L1712`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1712), [`L1761`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1761), [`L1819`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1819), [`L1899`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1899), [`L1928`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1928), [`L1951`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1951)) -> one `DriftEntry::from_pair(...)` constructor deletes ~110 lines.
   - Move worktree diffing ([`L1378-L1425`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1378-L1425)) into `GitRepo::diff_worktree(&self, base_rev)` (eliminating the duplicate `HEAD` tree walk!).
   - Delete dead call `ensure_blob_edges_indexed(...)` at [`L1502`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1502) — `run_drift_with_options` **never reads `blob_edges`**.
3. **`run_trace_radial` ([`L2620-L3231`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2620-L3231), 612 L) & `run_trace_path` ([`L3264-L3630`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3264-L3630), 367 L):**
   - Both build identical `by_exact` / `by_bare` symbol tables and identical 4-tier query resolution (`exact` -> `strip_generic_args` -> `::q`/`.q` suffix -> `bare`) ([`L2675-L2731`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2675-L2731) vs [`L3303-L3369`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3303-L3369)). Extract `struct SymbolIndex<'a>` (~60 L) used by both.
   - In `run_trace_radial`, the `"implements"` and `"configures"` arms ([`L3082-L3141`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3082-L3141)) are identical except for fallback kind (`"trait"` vs `"config_key"`).
   - In `run_trace_path` ([`L3564-L3591`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3564-L3591)), fix double source extraction: in a chain `A -> B -> C`, node `B`'s source is extracted and billed against `--max-tokens` **twice** (`hop[0].to_source` and `hop[1].from_source`).

---

## 2. Copy-Paste & Declarative Boilerplate

### 2.1 `src/ast/*.rs` — 25 Language Extractors (5,775 LOC -> ~3,200 LOC)

`lat query --raw` measured **792 LOC** across `src/ast/*.rs` spent *solely* on the 5 boilerplate `LanguageExtractor` trait methods (`extract`, `matches_path`, `file_patterns`, `id`, `language`), plus ~300 LOC of unit struct / `pub static` / `use` headers:

- **Boilerplate #1: `LanguageExtractor` trait ceremony (~850 LOC removable).**
  Every single file (`bash.rs`, `c.rs`, `cpp.rs`, `csharp.rs`, `dart.rs`, `dockerfile.rs`, `go.rs`, `graphql.rs`, `java.rs`, `json.rs`, `kotlin.rs`, `markdown.rs`, `php.rs`, `proto.rs`, `ruby.rs`, `rust.rs`, `scala.rs`, `sql.rs`, `swift.rs`, `terraform.rs`, `toml.rs`, `typescript.rs` x2, `yaml.rs`, `python.rs`) repeats:
  - `pub struct FooExtractor; pub static FOO_EXTRACTOR: FooExtractor = FooExtractor;`
  - `matches_path` manually duplicating `file_patterns` (`path.ends_with(".kt") || path.ends_with(".kts")` right above `&["*.kt", "*.kts"]`!).
  - `extract()` allocating `symbols`, `imports`, `edges`, calling `is_test_path(path)`, calling `walk_foo(...)`, and returning `ExtractedFile { ..., had_errors: tree.root_node().has_error() }`.
  - **Fix:** Replace with a declarative `define_extractor!` macro or a concrete `StaticExtractor` struct (`id`, `patterns: &'static [&'static str]`, `language: fn() -> Language`, `walk: fn(Node, &mut WalkCtx)`, optional `preprocess`) where `matches_path` is derived automatically from `patterns` (`*.ext` -> `ends_with`, literal -> `file_basename(path) == pat`).

- **Boilerplate #2: Repetitive brace-language recursive walkers (~1,200–1,600 LOC removable).**
  `git grep` confirms:
  - `child.is_extra() || is_comment_kind(child.kind())` is copy-pasted **25 times**.
  - `let mut next_scope = scope.to_vec(); next_scope.push(name);` is copy-pasted **13 times** (allocating a fresh `Vec<String>` per class/namespace descent instead of a mutable `&mut Vec<String>` with push/pop!).
  - `ExtractedEdge { src_symbol: src_symbol.to_string(), src_start_line, dst_symbol, edge_kind: "...".to_string(), confidence: 1.0 }` is copy-pasted **31 times** instead of `ctx.push_edge(src, line, dst, EdgeKind::Calls, 1.0)`.
  - [`src/ast/java.rs:210-235`](file:///Users/a01milner/Documents/lattice/src/ast/java.rs#L210-L235): `"type_identifier" | "scoped_type_identifier"` and `"generic_type"` have **byte-for-byte identical bodies**.
  - At least 12 extractors (`java`, `kotlin`, `scala`, `php`, `swift`, `csharp`, `dart`, `ruby`, `proto`, `graphql`, `bash`, `sql`) share the same table-driven structure: `(node_kind -> sym_kind, name_field, body_field, member_kinds, import_kind, implements_kind, qualifier_sep)`. A compact `DeclarativeSpec` + shared `walk_declarative(node, &spec, &mut WalkCtx)` collapses those 12 files by **50–65%** while keeping bespoke walkers only for genuinely complex grammars (`rust.rs`, `python.rs`, `typescript.rs`, `yaml.rs`, `cpp.rs`, `go.rs`, `terraform.rs`, `dockerfile.rs`).

- **Boilerplate #3: `active_feature_mode()` ([`src/ast/mod.rs:209-272`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs#L209-L272), 63 LOC -> 8 LOC).**
  Hardcodes all 24 `feature = "lang-*"` names twice. Replace with `EXTRACTOR_REGISTRY.len()`:
  ```rust
  pub fn active_feature_mode() -> &'static str {
      match EXTRACTOR_REGISTRY.len() {
          25 => "all-languages",
          2 if cfg!(all(feature = "lang-rust", feature = "lang-python")) => "default",
          _ => "custom",
      }
  }
  ```

### 2.2 [`src/cli.rs`](file:///Users/a01milner/Documents/lattice/src/cli.rs) (1,567 LOC -> ~900 LOC)

1. **Repeated CLI arguments across 6 subcommands ([`L52-L269`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L52-L269), ~140 LOC saved):**
   `rev`, `worktree`, `no_worktree` are repeated verbatim 6 times; `path`, `kind` 3 times; `include_source`, `max_tokens` 2 times; `json` 10 times. Flatten via `#[derive(clap::Args)]` (`SnapshotArgs`, `FilterArgs`, `SourceArgs`) and make `--json` global or flattened.
2. **Repeated repo/store open + JSON/human printer dispatch ([`L356-L712`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L356-L712), ~90 LOC saved):**
   Introduce `fn open_repo_and_store(path: &Path) -> Result<(GitRepo, Store)>` and `fn emit<T: Serialize>(json: bool, report: &T, human: impl FnOnce(&T)) -> Result<()>`.
3. **255-line hand-rolled `build_help_document` engine ([`L1228-L1512`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L1228-L1512)):**
   `HelpDocument`, `HelpSection`, `ToolMatrixRow` allocate **80+ `String`s on the heap** per `lat help` call, duplicating clap doc strings and `SKILL.md`. Convert all fields to `&'static str` / `&'static [&'static str]` static tables (`const HELP_TOPICS: &[HelpDocument] = &[...]`), shrinking it by ~120 LOC and zero heap allocations while preserving `lat help [topic] --json` verbatim.
4. **Eliminate `unsafe { std::env::set_var(...) }` ([`L345-L354`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L345-L354)):**
   Passing `--device` and `--verbose` by mutating global environment variables with `unsafe` is an anti-pattern (UB risk if any thread reads env concurrently). Pass an `EmbedConfig { device: Option<String>, verbose: bool }` struct into `default_embedder_with_config(&cfg)`.
5. **Gate benchmark-only hidden subcommands ([`L260-L268`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L260-L268), [`L716-L766`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L716-L766)):**
   `EmbedBatch` and `TokenAudit` are exclusively used by `scripts/bench_precision_metal.py` and `scripts/benchmark_20_repos.py`. Gate them behind `#[cfg(feature = "bench-tools")]` (60 LOC + `count_tokens` methods removed from default production builds).

### 2.3 [`src/mcp.rs`](file:///Users/a01milner/Documents/lattice/src/mcp.rs) (627 LOC -> ~300 LOC)

1. **190 lines of manual `Value::get("...").and_then(...)` ([`L349-L536`](file:///Users/a01milner/Documents/lattice/src/mcp.rs#L349-L536)):**
   Replace with 4 small `#[derive(Deserialize)]` structs (`MapParams`, `QueryParams`, `TraceParams`, `DriftParams`) sharing `#[serde(flatten)] snap: McpSnapshotParams` (eliminates 4x copy-pasted `worktree_flag` matching and manual error checks).
2. **5 identical `execute_*` wrappers ([`L570-L627`](file:///Users/a01milner/Documents/lattice/src/mcp.rs#L570-L627)) + double JSON serialization:**
   Every wrapper repeats `GitRepo::open` -> `ensure_lattice_dir` -> `Store::open` -> `serde_json::to_value(report)` -> then `L546` runs `serde_json::to_string_pretty(&payload)`! Serialize directly via `serde_json::to_string_pretty(&report)` (zero intermediate `Value` DOM) and collapse all 5 wrappers into one `McpSession` helper.
3. **`RpcResponse` boilerplate (7 manual struct literals):** Add `RpcResponse::ok(id, val)` and `RpcResponse::err(id, code, msg)`.

### 2.4 [`src/store.rs`](file:///Users/a01milner/Documents/lattice/src/store.rs) (1,345 LOC -> ~850 LOC)

- **10x copy-pasted `> 1500` vs `chunks(490) + format!("IN ({placeholders})")` ([`L245-L786`](file:///Users/a01milner/Documents/lattice/src/store.rs#L245-L786), ~350 LOC removable):**
  `get_parsed_blob_set`, `get_symbols_for_blobs`, `get_imports_for_blobs`, `get_vector_key_set`, `get_quantized_vectors`, `get_edge_indexed_blob_set`, `get_edges_by_dst`, `get_edges_by_src`, `get_edges_for_blobs`, and `count_edges_for_blobs` all duplicate the same two-path branching and dynamically format SQL strings (bypassing SQLite's prepared statement cache!).
  - **Fix:** For large key sets (or uniformly for `keys.len() > 32`), populate a single reusable `TEMP TABLE _lat_keys (k BLOB PRIMARY KEY) WITHOUT ROWID` inside a savepoint/transaction and `JOIN _lat_keys` using **`prepare_cached`**. For small sets, use a single generic helper `query_in_chunks`.
  - Also collapse `if let Some(d) = dims { ... } else { ... }` duplicates in `get_vector_key_set` ([`L395-L448`](file:///Users/a01milner/Documents/lattice/src/store.rs#L395-L448)), `get_quantized_vectors` ([`L473-L538`](file:///Users/a01milner/Documents/lattice/src/store.rs#L473-L538)), and `get_query_vector` ([`L895-L928`](file:///Users/a01milner/Documents/lattice/src/store.rs#L895-L928)) with `WHERE ... AND (? IS NULL OR dims = ?)`.

### 2.5 [`src/model_registry.rs`](file:///Users/a01milner/Documents/lattice/src/model_registry.rs) ([`L217-L445`](file:///Users/a01milner/Documents/lattice/src/model_registry.rs#L217-L445))

`install_model` (111 L) and `import_model` (87 L) duplicate temp-dir setup/cleanup, `inspect_gguf_dims`, `--dims` bounds check, `ModelManifest` write, `smoke_test_model`, atomic directory swap, `set_active_model`, and `ModelListEntry` construction. Extract `finalize_staged_model(...)` (~75 LOC removed).

---

## 3. Premature Abstractions, Dead Weight & Latent Bugs

### 3.1 Confirmed 100% Dead Code (Zero Callers in `src/`, `tests/`, `scripts/`)

| Symbol / Item | Location | Lines | Proof / Notes |
|---|---|---:|---|
| `collect_preceding_comments` | [`src/ast/common.rs:390-410`](file:///Users/a01milner/Documents/lattice/src/ast/common.rs#L390-L410) | 21 | 0 callers (`git grep` = 1 hit: def only) |
| `trait BufPushExt` + `impl` | [`src/ast/common.rs:234-244`](file:///Users/a01milner/Documents/lattice/src/ast/common.rs#L234-L244) | 11 | Over-engineered trait for 1 call site at `L158`; inline 3 lines |
| `pub type ParsedBlob` | [`src/ast/mod.rs:93`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs#L93) | 1 | 0 references anywhere |
| `parse_blob_thread_local` | [`src/ast/mod.rs:393-395`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs#L393-L395) | 3 | 0 callers; redundant with `parse_blob_thread_local_with_path` |
| `TreeSnapshot::read_blob_bytes` | [`src/git.rs:91-96`](file:///Users/a01milner/Documents/lattice/src/git.rs#L91-L96) | 6 | 0 callers anywhere |
| `TreeSnapshot.{base_rev, includes_worktree, total_dirty_files}` | [`src/git.rs:81,82,86`](file:///Users/a01milner/Documents/lattice/src/git.rs#L81-L86) | 3 | Written in `resolve_snapshot`, never read anywhere |
| `run_raw_query` | [`src/drift.rs:897-904`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L897-L904) | 8 | 0 callers (CLI calls `run_raw_query_with_options`) |
| `LlamaCppEmbedder::device_name` | [`src/llama_embed.rs:236-238`](file:///Users/a01milner/Documents/lattice/src/llama_embed.rs#L236-L238) | 3 | 0 callers (`backend_detail` calls `active_device_label()` instead) |
| `let _ = vecs.data.len();` | [`src/drift.rs:845`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L845) | 1 | Leftover no-op |
| Unreachable `else` branch in `encode_hex_or_raw` | [`src/store.rs:1112-1117`](file:///Users/a01milner/Documents/lattice/src/store.rs#L1112-L1117) | 6 | Already guaranteed `is_ascii_hexdigit()` at `L1106` |
| Duplicate `struct BlobRef` | [`src/drift.rs:175-180`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L175-L180) | 6 | Byte-for-byte duplicate of `TreeBlob` ([`src/git.rs:37-41`](file:///Users/a01milner/Documents/lattice/src/git.rs#L37-L41)); causes 6x full-repo clones! |
| Duplicate `struct HookStatusInfo` | [`src/git.rs:52-57`](file:///Users/a01milner/Documents/lattice/src/git.rs#L52-L57) | 6 | Field-for-field identical to `HookInstallResult` ([`L45-L49`](file:///Users/a01milner/Documents/lattice/src/git.rs#L45-L49)); merge into `HookInfo` |
| Duplicate match arm in `collect_java_type_list` | [`src/ast/java.rs:223-235`](file:///Users/a01milner/Documents/lattice/src/ast/java.rs#L223-L235) | 13 | Merge `"generic_type"` into `L210` arm |

### 3.2 Redundant Wrapper Proliferation & Legacy Aliases

- **5 overlapping `parse_blob*` functions ([`src/ast/mod.rs:375-405`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs#L375-L405)):**
  `parse_blob_thread_local_with_path`, `parse_blob_for_path`, `parse_blob_thread_local`, `parse_blob`, `parse_blob_with_path`. Collapse to **2**: `parse_blob(lang_id, path, bytes)` and `parse_blob_for_path(path, bytes)` (updating test calls from `parse_blob("rust", bytes)` to `parse_blob("rust", "", bytes)`).
- **Legacy `blast` naming & aliases:**
  `run_blast` ([`src/drift.rs:2609`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2609)), CLI `#[command(alias = "blast")]` ([`src/cli.rs:199`](file:///Users/a01milner/Documents/lattice/src/cli.rs#L199)), MCP `"get_symbol_blast_radius"` ([`src/mcp.rs:439`](file:///Users/a01milner/Documents/lattice/src/mcp.rs#L439)), and `BlastOptions`/`BlastReport`/`BlastEdgeHit`/`BlastTargetSymbol` are **only exercised by 2 tests** in [`tests/integration_tests.rs:2017-2282`](file:///Users/a01milner/Documents/lattice/tests/integration_tests.rs#L2017-L2282). Keep the 1-line CLI clap alias only if backwards CLI compat is desired, or migrate the 2 tests and rename `Blast*` -> `TraceRadial*` / delete `run_blast` & `"get_symbol_blast_radius"`.
- **Thin 8-line wrappers `run_index` ([`L774`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L774)) & `run_drift` ([`L1341`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1341)):** Only exist because `run_*_with_options` was bolted on later instead of passing an `IndexOptions`/`DriftOptions` struct (matching `QueryOptions`, `MapOptions`, `StatusOptions`).

### 3.3 Latent Logic Bugs Caught During Audit

1. **`matches_path_prefix` prefix bug + dead allocation ([`src/drift.rs:235`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L235)):**
   `path == clean || path.starts_with(&format!("{clean}/")) || path.starts_with(&clean)` — the third clause subsumes the first two AND causes `--path src/ast` to match `src/ast_backup.rs`. Fix to `path == clean || (path.starts_with(&clean) && path.as_bytes().get(clean.len()) == Some(&b'/'))` (zero allocation!).
2. **`run_index_with_options` wrong counts on local embedder ([`src/drift.rs:843-846`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L843-L846)):**
   Sets `vectors_embedded = vecs.len()` (total vectors including cached!) and `vectors_cached = all_norms.len().saturating_sub(count)` (always `0`!). Track actual newly embedded count inside `ensure_local_vectors`.
3. **`read_symbol_signature` ignores dirty worktree blobs ([`src/drift.rs:2572-2606`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2572-L2606)):**
   Only calls `repo.read_blob(oid)`, returning empty signatures for uncommitted worktree targets. Reuse `read_cached_blob` (which checks `dirty_blobs`).
4. **Nonsensical SHA-vs-path comparison ([`src/drift.rs:2770`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2770)):**
   `if src_oid == target_path || src_path == target_path` compares a 40-char Git SHA hex string to a file path.
5. **Symbol count discrepancy between `lat status` (870) and `lat map` (900):**
   [`run_status:3893`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3893) sums over `syms_by_oid.values()` (unique blobs), while [`run_map:3692`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3692) sums per file path (counting duplicate-content files like `.agents/skills/lattice/SKILL.md` and `.github/skills/lattice/SKILL.md` twice). Standardize both on per-file snapshot counts (or report both explicitly).
6. **`lat drift` middle-of-function blind spot:**
   Because `cap_embed_text` ([`src/ast/common.rs:98-145`](file:///Users/a01milner/Documents/lattice/src/ast/common.rs#L98-L145)) keeps only head 75% + tail 25% of `1500` chars, modifying the middle of `cli::run` by **`+148 -16` lines** produced **`semantic_drift = 0.0000`** in `lat drift HEAD~3..HEAD`!

---

## 4. Memory, Allocation & Hot-Path Waste

### 4.1 Critical Performance Cliff: `lat mcp` Reloads GGUF Model Per Request
- **Where:** [`src/mcp.rs:578-606`](file:///Users/a01milner/Documents/lattice/src/mcp.rs#L578-L606) (`execute_query`, `execute_drift`)
- **Problem:** Every single JSON-RPC `tools/call` calls `default_embedder()?`, which reads disk config and creates a fresh `LazyLlamaEmbedder`. On every uncached query or drift call, `llama.cpp` **mmaps weights, initializes Metal shaders, embeds 1 query, and tears the model down (~150–300 ms wasted per call)** — AND re-opens `GitRepo` + `Store` on every request!
- **Fix:** Hold `embedder: Box<dyn Embedder>` (already lazy!) and a cached `(PathBuf, GitRepo, Store)` inside `run_mcp_server` across requests.

### 4.2 Redundant Subprocess Spawns & Double Git Tree Walks
- **Where:** [`src/drift.rs:3855-3856`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3855-L3856) (`run_status`), [`src/drift.rs:1362-1380`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L1362-L1380) (`run_drift_with_options`), [`src/git.rs:453-668`](file:///Users/a01milner/Documents/lattice/src/git.rs#L453-L668)
- **Problems:**
  1. `run_status` calls `repo.git_health()` (spawns `git status --porcelain=v1 -z --untracked-files=all`) and immediately calls `repo.resolve_snapshot(...)` (spawns `git status` a **2nd time**).
  2. `run_drift_with_options` calls `repo.has_dirty_worktree()` (spawns `git status` #1), then `repo.list_source_blobs(&rev_a)` (walks entire `HEAD` tree #1), then `repo.resolve_snapshot(Some("HEAD"), true, false)` (walks entire `HEAD` tree #2 AND spawns `git status` #2!).
  3. `resolve_snapshot` ([`src/git.rs:605-608`](file:///Users/a01milner/Documents/lattice/src/git.rs#L605-L608)) moves every `TreeBlob` into a `BTreeMap` cloning every `b.path` even when `use_worktree == false` — just return `base_blobs` directly when `!use_worktree`.
  4. `worktree_status` ([`src/git.rs:477-478`](file:///Users/a01milner/Documents/lattice/src/git.rs#L477-L478)) uses `BTreeMap<String, ()>` instead of `BTreeSet<String>`.

### 4.3 `BlobRef` / Dirty-File / Hot-Loop Allocation Churn in [`src/drift.rs`](file:///Users/a01milner/Documents/lattice/src/drift.rs)
1. **6x full-repo `TreeBlob` -> `BlobRef` cloning** ([`L800`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L800), [`L954`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L954), [`L2635`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2635), [`L3275`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3275), [`L3643`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3643)): Delete `BlobRef`; pass `&[TreeBlob]` directly into `ensure_blobs_parsed` and `ensure_blob_edges_indexed`.
2. **Unconditional dirty-file cloning:**
   - [`L2733`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2733) (`run_trace_radial`) & [`L3550`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3550) (`run_trace_path`): `let mut blob_cache = snapshot.dirty_blobs.clone();` clones every dirty file in memory **even when `include_source == false`**!
   - [`L267`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L267) (`read_cached_blob`) and [`L383`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L383) (`ensure_blobs_parsed` rayon worker) clone full dirty `Vec<u8>` buffers instead of borrowing `&[u8]` via `Cow<[u8]>`.
3. **Per-symbol allocations inside tight loops:**
   - `matches_path_prefix` ([`L227`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L227)) and `matches_kind_filter` ([`L238`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L238)) re-parse/allocate `String` and `Vec<String>` on **every symbol in the repo** instead of pre-compiling `PathFilter` / `KindFilter` once before the loop.
   - [`run_map:3761`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L3761): `test_src_keys.contains(&(e.blob_oid.clone(), e.src_symbol.clone(), e.src_start_line))` allocates **2 `String`s per edge** across all 3,011+ edges! Store `HashSet<(&str, &str, usize)>`.
   - [`run_trace_radial:2769-2780`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2769-L2780): `caller_imports_target` recomputes `resolve_neighbor_files(...)` (allocating a `HashSet` + sorting a `Vec`) on every single candidate edge without memoizing per `src_oid` — AND [`L2763`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2763) loads `file_imports` for **every file in the repo** up front instead of lazily for touched caller OIDs.
4. **400x oversized LCS DP matrix + cryptographic BLAKE3 per line ([`L2034-L2071`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L2034-L2071)):**
   - `lcs_line_delta` allocates `vec![0usize; (m + 1) * (n + 1)]` (up to **1.28 MB** per modified symbol) when LCS length only needs 2 rolling rows (`2 * (n + 1)` ≈ **3 KB**).
   - `extract_line_hashes` runs cryptographic **BLAKE3** (`[u8; 32]`) on every single line just to test equality! Compare `&str` slices directly (or `u64` FNV-1a).
5. **Vector cloning in `ensure_local_vectors` ([`L586-L593`](file:///Users/a01milner/Documents/lattice/src/drift.rs#L586-L593)):**
   Clones every `QuantizedVec` into `persist: Vec<(String, QuantizedVec)>` just to pass a slice to SQLite; pass `&[(&str, &QuantizedVec)]` (or borrow references).

### 4.4 SQLite & Embedder Hot-Path Waste ([`src/store.rs`](file:///Users/a01milner/Documents/lattice/src/store.rs), [`src/embed.rs`](file:///Users/a01milner/Documents/lattice/src/embed.rs))
- **Zero-copy SQLite reads/writes:**
  - [`store.rs:297, 481, 716`](file:///Users/a01milner/Documents/lattice/src/store.rs#L297): `row.get::<_, Vec<u8>>(0)?` allocates a heap `Vec<u8>` on **every skipped row** during full-table scans. Use `row.get_ref(0)?.as_blob()?` (zero alloc!).
  - [`store.rs:874, 938`](file:///Users/a01milner/Documents/lattice/src/store.rs#L874): `let vec_bytes: Vec<u8> = qv.data.iter().map(|&v| v as u8).collect();` allocates a copy of every vector just to cast `&[i8]` -> `&[u8]`. Use a tiny safe helper or `bytemuck`/slice view; on read ([`L486, 543, 906`](file:///Users/a01milner/Documents/lattice/src/store.rs#L486)), use `row.get_ref(2)?.as_blob()?` directly into `FlatQuantizedVectors::insert_bytes`.
- **Skip redundant schema PRAGMAs on open ([`store.rs:158-164`](file:///Users/a01milner/Documents/lattice/src/store.rs#L158-L164)):**
  `Store::open` runs `PRAGMA table_info(symbol_vectors)` and `PRAGMA table_info(blob_symbols)` on **every CLI call** even when `user_version == 5`. Gate under `if user_version < 5`.
- **`FastFeatTable` per-symbol allocations ([`src/embed.rs:517-536`](file:///Users/a01milner/Documents/lattice/src/embed.rs#L517-L536)):**
  Allocates 3 separate `Vec`s (`keys`, `weights`, `counts` = 4 KB) on **every call** to `embed_text_fast`. Combine into a single `Vec<FeatSlot>` (AoS for better cache locality during linear probing) and reuse it via `thread_local!`.
- **Heap `String` for 4-variant `edge_kind`:**
  `ExtractedEdge.edge_kind` ([`src/ast/mod.rs:80`](file:///Users/a01milner/Documents/lattice/src/ast/mod.rs#L80)) and `StoredEdge.edge_kind` ([`src/store.rs:35`](file:///Users/a01milner/Documents/lattice/src/store.rs#L35)) only ever take 4 values (`"calls"`, `"implements"`, `"tested_by"`, `"configures"`). Replacing `String` with a 1-byte `EdgeKind` enum (or `&'static str`) eliminates ~3,000+ heap allocations per snapshot.

---

## 5. Prioritized Cut-List — Top 10 Highest-ROI Simplifications

| Rank | Refactor | Target File(s) | Est. LOC Deleted | Complexity / Perf Impact | Risk |
|---:|---|---|---:|---|---|
| **1** | **Declarative `define_extractor!` macro + pattern-derived `matches_path`** | `src/ast/mod.rs`, all 24 `src/ast/*.rs` | **~850 LOC** | Eliminates 25x trait/struct/extract ceremony; single source of truth for file extensions | **Low** |
| **2** | **Split `src/drift.rs` god-file into `src/drift/{pipeline,query,diff,imports,graph,map,status}.rs` + deduplicate `run_query`, `DriftEntry`, `SymbolIndex`** | `src/drift.rs` -> `src/drift/*.rs` | **~750 LOC** | Breaks 4,011-line monolith into ~130–520 L modules; deletes 3x scoring/6x entry/2x symbol-index clones | **Low–Med** |
| **3** | **Shared `walk_declarative` table-driven walker for 12 brace/config AST extractors + `&mut Vec<String>` scope + `EdgeKind`** | 12 `src/ast/*.rs`, `src/ast/common.rs` | **~1,200–1,500 LOC** | Cuts 50%+ of `src/ast/` walker boilerplate; kills 13x `scope.to_vec()` + 3,000+ `edge_kind` allocs | **Med** |
| **4** | **Collapse 10x SQL chunk/scan bifurcations in `Store` + zero-copy `ValueRef::Blob` + skip `user_version == 5` PRAGMAs** | `src/store.rs` | **~350 LOC** | Restores SQLite `prepare_cached`, removes full scans & per-row `Vec<u8>` allocs | **Low–Med** |
| **5** | **Rewrite `src/mcp.rs` with `#[derive(Deserialize)]` params + persistent `McpSession` caching `LazyLlamaEmbedder`** | `src/mcp.rs` | **~280 LOC** | **10x+ faster MCP queries** (stops reloading GGUF per call); kills double JSON serialization | **Low** |
| **6** | **Flatten `clap::Args` structs in `src/cli.rs` + static `HELP_TOPICS` + remove `unsafe set_var` + feature-gate `EmbedBatch`/`TokenAudit`** | `src/cli.rs`, `src/embed.rs`, `src/llama_embed.rs` | **~380 LOC** | Removes `unsafe`, eliminates 80+ help allocs, shrinks `Commands` and `run()` by ~40% | **Low** |
| **7** | **Delete `BlobRef`, pre-compile `PathFilter`/`KindFilter`, remove unconditional `dirty_blobs.clone()`, memoize `caller_imports_target`, fix `lcs_line_delta` to 2-row buffer** | `src/drift/*`, `src/git.rs` | **~150 LOC** | **400x smaller LCS RAM**, kills 6x repo OID clones + O(E) `String` allocs in `map`/`trace` | **Low** |
| **8** | **Eliminate duplicate `git status` spawns & double `HEAD` tree walk + unify `HookInstallResult`/`HookStatusInfo`** | `src/git.rs`, `src/drift/{status,diff}.rs` | **~110 LOC** | Cuts `lat status` & `lat drift` Git overhead by ~50%; cleaner worktree diff API | **Low** |
| **9** | **Immediate Dead-Code & Latent-Bug Sweep** (all 13 dead items in §3.1 + 5 logic bugs in §3.3 + `active_feature_mode` + `parse_blob*` collapse) | `src/ast/{mod,common,java}.rs`, `src/git.rs`, `src/drift.rs`, `src/store.rs`, `src/llama_embed.rs` | **~200 LOC** | Zero-risk cleanup; fixes `matches_path_prefix`, `run_index` stats, `read_symbol_signature` dirty bug, `status`/`map` count mismatch | **Very Low** |
| **10** | **Deduplicate `install_model`/`import_model` staging + thread-local AoS `FastFeatTable`** | `src/model_registry.rs`, `src/embed.rs` | **~90 LOC** | Removes duplicate GGUF install/smoke-test flow; faster lexical fallback with 0 per-call table allocs | **Low** |

**Estimated Cumulative Deletion:** **~4,160–4,660 LOC** (down from 17,647 LOC to ~13,000 LOC) with **zero lost functionality**.

### Verification Blueprint (When Approved for Execution)
After each cut-list step:
```bash
cargo test --all-features
cargo clippy --all-features --all-targets -- -D warnings
lat status && lat map --top 15 && lat drift HEAD~1..HEAD
```
All 44 existing tests (`33` integration + `11` unit) must pass unchanged (except where Step 9 explicitly updates internal unit test calls to consolidated `parse_blob`).

---

## Dogfooding Commentary: What It Was Actually Like Using `lat`

### What Genuinely Saved Time & Tokens
1. **`lat query --raw` was the MVP of this entire audit (1–2 ms per query).**
   Running SQL directly over `rev_files`, `blob_symbols`, and `blob_edges` surfaced all 48 functions >= 80 LOC, the complete 77-symbol table of contents of 4,011-line `src/drift.rs`, the exact 792-line `LanguageExtractor` method duplication tally across 25 files, and all 44 test locations in **under 5 ms total**. Doing that with `rg` + Python/awk would have burned 6+ turns and far more context tokens.
2. **`lat map --top 20` (20.9 ms) gave an instant architectural x-ray.**
   On turn 1, before opening a single file, it pointed straight at the exact hubs (`node_text` in 24 files, `LanguageExtractor` in 24 files, `Store::open` in 5 files) and the exact god-functions (`run_drift_with_options`, `run_trace_radial`, `run`, `run_trace_path`, `handle_tool_call`).
3. **`lat trace` (17–25 ms) beat manual grep for structural coupling.**
   `lat trace ensure_blobs_parsed --hops 1` immediately confirmed all 6 callers inside `src/drift.rs`. `lat trace LanguageExtractor --hops 1` enumerated all 25 trait implementors cleanly. And `lat trace run_query embed_batch_inner --max-hops 6` crossed the `Embedder` trait boundary in 3 hops (`run_query` -> `embed_missing_incrementally` -> `LlamaCppEmbedder::Embedder::embed_documents` -> `embed_batch_inner`) in 22.5 ms — genuinely impressive.

### Where `lat` Felt Clunky, Noisy, or Misleading
Be ruthless — every single one of these bit me *during this exact session*:

1. **`lat query` spams the full file `imports:` list on EVERY hit (huge token waste!).**
   When I queried `src/drift.rs` with `--top-k 10`, all 10 hits were in `src/drift.rs`, and `lat` printed the **exact same 30-import (~800-byte) line 10 times in a row** — inflating 30 compact hits to **23.4 KB** (~85% duplicated noise) even *without* `--include-source`!
2. **`lat trace --include-source` blew up on a single huge callee.**
   Running `lat trace run_blast --hops 1 --include-source` traced an 8-line wrapper into its 612-line callee (`run_trace_radial`) and dumped ~15 KB of raw source code straight into stdout, immediately triggering output truncation. Without a per-symbol line cap, one god-function monopolizes the entire `--max-tokens` budget.
3. **Inconsistent CLI flags + missing filters on `lat drift`.**
   - `lat map` takes `--top 20`, while `lat query` takes `--top-k 10` — I literally hit a clap error (`unexpected argument '--top'`) on my very first `lat query` call.
   - `lat drift HEAD~3..HEAD` has **no `--path`, `--kind`, `--top`, or `--no-tests` flags**, so it dumped all 151 changed symbols (19.6 KB!), drowning real Rust changes under dozens of `Added` Markdown benchmark sections (`SUBAGENT_BENCHMARK.md`, `SKILL.md`) and integration tests.
4. **Misleading metrics & subtle blind spots:**
   - **`lat status` vs `lat map` disagreed on symbol count on a clean `HEAD`** (`870` vs `900`) because `status` sums unique blob OIDs while `map` sums per-file paths.
   - **`lat map`'s "Largest Untested Production Functions" is noisy/misleading:** It flagged `run_drift_with_options`, `run_trace_radial`, `run`, `run_trace_path`, `handle_tool_call`, and `dispatch_request` as "untested" because it only checks 1-hop direct test callers (missing tests that call `run_drift`, `run_blast`, or spawn the CLI binary) — and it polluted "Top Modules" with root `.md`/`.json` files (`BENCHMARK_REPORT_V5.md`, `benchmark_results.json`) and `scripts/*.py`.
   - **`lat drift` gave `0.0000` semantic drift for a `+148 -16` line edit to `src/cli.rs::run`:** Because `embed_text` truncates to 1,500 chars (head + tail), edits in the middle of large functions are completely invisible to embedding drift!
   - **Dead-code SQL via `lat query --raw` hit false positives on trait impls and constructors:** `blob_symbols` qualifies trait methods as `Type::Trait::method`, while `is_noise_callee` strips *any* callee whose bare name is `"new"`, `"get"`, `"len"`, or `"insert"` — even qualified calls like `FastFeatTable::new` or `FlatQuantizedVectors::get` — making live constructors look orphaned until verified with `git grep`.

### 3 Concrete UX Fixes for `lat` (High-Leverage, Small Patch)

1. **Deduplicate `imports:` in `lat query` & add `--max-source-lines <N>` (default `60`) to `--include-source`:**
   In human output, omit file-level `imports:` by default (add `--show-imports` or print once per unique file at the bottom), and cap each embedded symbol body to ~60 lines (head + tail ellipsis) so a single 600-line callee can never starve the `--max-tokens` budget for all other hits.
2. **Unify flags across ALL read commands (`--top` alias on `query`, plus `--path`/`--kind`/`--top`/`--no-tests` on `drift` and `--code-only` on `map`):**
   Accept `--top` as a clap alias for `--top-k` on `lat query`; add `--path`, `--kind`, `--top`, and `--no-tests` to `lat drift`; and filter non-code doc/config files (`markdown`, `json`, `toml`) out of `lat map`'s Top Modules / Untested Functions unless `--all-langs` is passed.
3. **Fix `is_noise_callee` over-filtering + add pre-joined `TEMP.v_symbols` / `TEMP.v_edges` views in `--raw`:**
   In [`src/ast/common.rs:428-581`](file:///Users/a01milner/Documents/lattice/src/ast/common.rs#L428-L581), only treat `"new"`, `"default"`, `"from"`, `"get"`, `"len"`, `"insert"` as noise when **unqualified** or on known stdlib receivers (`Vec::new`, `HashMap::new`, `String::from`) — never strip `MyStruct::new`. And in `execute_readonly_raw_sql`, create `TEMP VIEW v_symbols` (pre-joining `rev_files` + `blob_symbols` with computed `lines`) and `TEMP VIEW v_edges` so structural SQL audits drop from 12 lines of join boilerplate to 2-line queries.
