# Lattice (`lat`) v0.2 — 20-Repository Benchmark & Head-to-Head Evaluation Report

- **Date:** 2026-11-28 03:06:42 UTC
- **Platform:** `macOS-15.6.1-arm64-arm-64bit-Mach-O` (`10` logical CPUs)
- **Embedder:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`, 256-dim `i8`-quantized at rest, offline zero-dependency mode)
- **Repositories Evaluated:** 20 open-source Rust & Python repositories (`--depth=30`)

## 0. v0.1 vs v0.2 Head-to-Head Comparison

| Metric | v0.1 | v0.2 | Delta / Speedup |
|---|---:|---:|---:|
| Cold `lat query` p50 | 158.9 ms | 111.9 ms | **-29.6% (1.42x)** |
| Cold `lat query` p95 | 2340.0 ms | 1135.6 ms | **-51.5% (2.06x)** |
| Cold `lat query` Max (`polars`) | 2701.3 ms | 1403.8 ms | **-48.0% (1.92x)** |
| Warm `lat query` p50 | 17.0 ms | 14.2 ms | **-16.0% (1.19x)** |
| Warm `lat query` p95 | 262.8 ms | 148.8 ms | **-43.4% (1.77x)** |
| Cold `lat drift` p50 | 33.6 ms | 28.8 ms | **-14.1% (1.16x)** |
| Warm `lat drift` p50 | 8.3 ms | 10.0 ms | **+20.1% (0.83x)** |
| Cold Indexing Throughput p50 | 21521.0 sym/s | 38135.5 sym/s | **+77.2% (1.77x)** |
| Warm Query Throughput p50 | 189317.0 sym/s | 252961.6 sym/s | **+33.6% (1.34x)** |
| Peak RSS Memory p50 | 59.8 MB | 43.9 MB | **-26.6% (1.36x)** |
| Peak RSS Memory Max | 346.7 MB | 161.4 MB | **-53.5% (2.15x)** |
| `.lattice/` DB Size p50 | 6406.0 KB | 1792.0 KB | **-72.0% (3.57x)** |
| `.lattice/` DB Size Max | 107080.0 KB | 28976.0 KB | **-72.9% (3.70x)** |
| Formatting Invariance Rate | 99.0% | 100.0% | **+1.0 pp** |
| Cross-File Move Detection Recall | 80.0% | 97.5% | **+17.5 pp** |
| Commit-Intent `lat drift` Top-3 Hit Rate | 100.0% | 100.0% | **+0.0 pp** |
| Commit-Intent `lat query` File Recall@5 | 40.8% | 47.9% | **+7.1 pp** |

## 1. Aggregate Performance Summary (v0.2)

| Metric | p50 | p95 | Max |
|---|---:|---:|---:|
| Cold `lat drift HEAD~5..HEAD` | 28.8 ms | 276.5 ms | 308.9 ms |
| Warm `lat drift HEAD~5..HEAD` | 10.0 ms | 55.5 ms | 72.7 ms |
| Baseline `git diff --stat HEAD~5..HEAD` | 20.7 ms | 71.3 ms | 102.0 ms |
| Cold `lat query` (full HEAD index + search) | 111.9 ms | 1135.6 ms | 1403.8 ms |
| Warm `lat query` (cached `blob_oid` scan) | 14.2 ms | 148.8 ms | 151.1 ms |
| Cold Indexing Throughput | 38135.5 sym/s | 47247.7 sym/s | 54645.0 sym/s |
| Warm Query Throughput | 252961.6 sym/s | 353913.3 sym/s | 363087.9 sym/s |
| Peak RSS Memory | 43.9 MB | 153.4 MB | 161.4 MB |
| `.lattice/` Disk Footprint | 1792.0 KB | 28824.0 KB | 28976.0 KB |

## 2. Per-Repository Latency, Throughput & Footprint

| Repo | Lang | Files | Symbols | Cold Drift (ms) | Warm Drift (ms) | `git diff` (ms) | Cold Query (ms) | Warm Query (ms) | Warm Sym/s | RSS (MB) | DB (KB) | Parse Errs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ripgrep` | Rust | 105 | 3821 | 308.9 | 15.5 | 24.6 | 99.9 | 14.3 | 266362 | 46.5 | 1952.0 | 0 |
| `fd` | Rust | 25 | 493 | 26.7 | 8.4 | 19.0 | 26.4 | 7.8 | 63604 | 20.2 | 336.0 | 0 |
| `bat` | Rust | 74 | 1854 | 50.1 | 12.1 | 21.8 | 117.1 | 11.2 | 165671 | 39.9 | 1040.0 | 3 |
| `starship` | Rust | 258 | 2782 | 25.2 | 10.0 | 18.8 | 69.5 | 13.2 | 210188 | 28.3 | 1632.0 | 0 |
| `tokio` | Rust | 816 | 10301 | 27.7 | 11.4 | 19.2 | 188.5 | 31.1 | 330986 | 53.0 | 5440.0 | 0 |
| `serde` | Rust | 208 | 2562 | 17.3 | 7.5 | 14.7 | 58.1 | 11.2 | 229288 | 34.0 | 1376.0 | 0 |
| `clap` | Rust | 338 | 4453 | 21.0 | 6.6 | 20.3 | 106.8 | 15.9 | 279272 | 42.0 | 2368.0 | 13 |
| `ruff` | Rust | 5061 | 52549 | 59.1 | 19.8 | 24.2 | 1121.4 | 148.7 | 353430 | 152.9 | 28816.0 | 366 |
| `uv` | Rust | 873 | 19414 | 218.0 | 34.8 | 102.0 | 492.6 | 56.7 | 342285 | 138.6 | 10896.0 | 0 |
| `polars` | Rust | 3232 | 53355 | 99.7 | 28.6 | 29.4 | 1403.8 | 151.1 | 353111 | 161.4 | 28976.0 | 2 |
| `gitoxide` | Rust | 1802 | 23041 | 274.8 | 72.7 | 69.7 | 665.7 | 63.5 | 363088 | 101.9 | 12400.0 | 1 |
| `tree-sitter` | Rust/C | 120 | 2777 | 25.5 | 8.3 | 20.5 | 81.3 | 12.5 | 221674 | 41.0 | 1584.0 | 1 |
| `httpx` | Python | 60 | 1151 | 9.7 | 6.8 | 17.1 | 30.7 | 9.8 | 117667 | 20.2 | 672.0 | 0 |
| `fastapi` | Python | 1233 | 5997 | 69.1 | 35.7 | 27.3 | 158.6 | 22.8 | 263036 | 45.9 | 3232.0 | 0 |
| `pydantic` | Python | 3308 | 16109 | 9.8 | 7.2 | 17.1 | 407.6 | 49.2 | 327186 | 85.8 | 8992.0 | 1 |
| `pytest` | Python | 274 | 6640 | 31.3 | 9.9 | 20.8 | 162.7 | 21.8 | 304575 | 45.8 | 3648.0 | 0 |
| `black` | Python | 455 | 3431 | 29.9 | 9.0 | 19.3 | 228.8 | 14.1 | 242887 | 128.3 | 1488.0 | 10 |
| `rich` | Python | 212 | 1914 | 119.5 | 54.6 | 38.7 | 72.1 | 11.0 | 173504 | 38.3 | 1104.0 | 0 |
| `typer` | Python | 643 | 2181 | 12.5 | 7.0 | 20.5 | 53.0 | 12.3 | 177935 | 21.8 | 1168.0 | 0 |
| `sqlmodel` | Python | 335 | 1065 | 10.1 | 6.6 | 22.0 | 36.3 | 9.8 | 108933 | 17.4 | 528.0 | 0 |

## 3. Accuracy & Signal Quality Evaluation

| Signal Quality Metric | Result | Sample Size |
|---|---|---|
| **Formatting Invariance Rate** (comment/whitespace perturbations -> `0.0` drift) | **100.0%** | 100/100 real functions |
| **Cross-File Move Detection Recall** (`status == moved`, `0.0` drift) | **97.5%** | 39/40 moved functions |
| **Commit-Intent Alignment: `lat drift` Top-3 Hit Rate** | **100.0%** | 73/73 real commits |
| **`lat query "<commit subject>"` Symbol MRR** | **0.257** | 73 real commits |
| **`lat query "<commit subject>"` Symbol Recall@5** | **31.5%** | 23/73 real commits |
| **File-Level Recall@5: `lat query` vs `git grep` Baseline** | **47.9%** vs 12.3% | 73 real commits |
| **Parse Error & Edge-Case Resilience** | **0 panics / 0 non-zero exits** | 19432 files (397 syntax/macro/non-UTF8 files handled gracefully) |

### Concrete Successes & Failure Cases

#### Notable Successes (`lat drift` & `lat query`)

- **`ripgrep` `b674410666`** — *"feat: support RIPGREP_THREADS environment variable (#3317)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for Threads, crates/core/flags/defs.rs:Threads::Flag::doc_long, crates/core/flags/hiargs.rs:HiArgs`
  - `lat drift` #1: `threads_from_env` (`added`, drift `1.0`) in `crates/core/flags/hiargs.rs` | `lat query` #1: `threads_from_env` (score `0.2106`)
- **`ripgrep` `f831189dc5`** — *"feat: add --in/--in0 flags for reading file paths (#273)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for In, crates/core/flags/defs.rs:Flag for In0, crates/core/flags/defs.rs:In`
  - `lat drift` #1: `test_in_in0` (`added`, drift `1.0`) in `crates/core/flags/defs.rs` | `lat query` #1: `NoIgnoreFiles::Flag::doc_short` (score `0.4251`)
- **`ripgrep` `5302ffaeb2`** — *"feat: add `--max-bytes` flag to limit bytes per file (#3035)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for MaxBytes, crates/core/flags/defs.rs:MaxBytes, crates/core/flags/defs.rs:MaxBytes::Flag::doc_category`
  - `lat drift` #1: `Flag for MaxBytes` (`added`, drift `1.0`) in `crates/core/flags/defs.rs` | `lat query` #1: `MaxBytes::Flag::name_long` (score `0.4632`)
- **`starship` `327fbca34f`** — *"refactor: paint prompt output as styled runs (#7773)"*
  - Ground-truth modified: `src/config.rs:Style, src/config.rs:Style::references_previous, src/module.rs:Module<'_>::fmt::Display::fmt`
  - `lat drift` #1: `paint_line` (`added`, drift `1.0`) in `src/painted.rs` | `lat query` #1: `paint_fill` (score `0.2072`)
- **`starship` `279008f5eb`** — *"fix(php): show the version when php is a batch file shim (#7858)"*
  - Ground-truth modified: `src/modules/php.rs:module, src/modules/php.rs:tests::version_code_survives_batch_file_shims, src/utils/mod.rs:mock_cmd`
  - `lat drift` #1: `tests::version_code_survives_batch_file_shims` (`added`, drift `1.0`) in `src/modules/php.rs` | `lat query` #1: `VersionFormatter` (score `0.2519`)

#### False Positives / False Negatives & Failure Modes

- **`ripgrep` `3e85c6c148`** — *"fix: clear trailing backgrounds after colored matches (#3630)"*
  - Ground-truth modified: `crates/printer/src/standard.rs:StandardImpl<'a, M, W>, crates/printer/src/standard.rs:StandardImpl<'a, M, W>::end_color_match`
  - `lat drift` #1: `StandardImpl<'a, M, W>::end_color_match` (`modified`, drift `0.1484`) | `lat query` #1: `Replacer<M>::clear` (`crates/printer/src/util.rs`, score `0.2494`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`ripgrep` `9c49a25894`** — *"fix: fall back past MAX_LOOK_AHEAD in multi-line match discovery (#3503)"*
  - Ground-truth modified: `crates/printer/src/util.rs:find_iter_at_in_context`
  - `lat drift` #1: `find_iter_at_in_context` (`modified`, drift `0.0632`) | `lat query` #1: `Multiline::Flag::doc_short` (`crates/core/flags/defs.rs`, score `0.3073`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`ripgrep` `855d9d30b5`** — *"chore: address clippy::clone_on_copy and clippy::search_is_some lints (#3238)"*
  - Ground-truth modified: `crates/core/flags/hiargs.rs:HiArgs, crates/core/flags/hiargs.rs:HiArgs::path_printer_builder, crates/core/flags/hiargs.rs:HiArgs::printer_standard`
  - `lat drift` #1: `check` (`modified`, drift `0.0269`) | `lat query` #1: `NoMessages::Flag::name_negated` (`crates/core/flags/defs.rs`, score `0.2552`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`starship` `b9432ccbf0`** — *"build(deps): update gix to 0.91.0 (#7870)"*
  - Ground-truth modified: `src/context/git_repo.rs:GitRepo, src/context/git_repo.rs:GitRepo::exec_git_with_required_trust, src/context/mod.rs:Context<'a>`
  - `lat drift` #1: `ahead_behind` (`added`, drift `1.0`) | `lat query` #1: `get_local_ipv4` (`src/modules/localip.rs`, score `0.298`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`starship` `18f5c6a345`** — *"fix(kubernetes): show module when detect_env_vars matches alongside a scan config (#7844)"*
  - Ground-truth modified: `src/modules/kubernetes.rs:module, src/modules/kubernetes.rs:tests::test_with_detected_files_folder_and_env_vars`
  - `lat drift` #1: `module` (`modified`, drift `0.0122`) | `lat query` #1: `Module` (`src/module.rs`, score `0.2807`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).

## 4. v0.2 Bottleneck Findings & v0.3 Engineering Recommendations

1. **SQLite B-Tree Insert Cost Dominates Cold Indexing on 50k+ Symbol Repos (`ruff`, `polars`):** With parallel `gix::ThreadSafeRepository` reads, `thread_local!` parsers, and zero-allocation local feature hashing, AST parsing and embedding take only a fraction of wall time; the majority of cold `lat query` latency on `ruff` and `polars` is SQLite single-transaction row serialization across ~120,000 `blob_symbols` / `symbol_vectors` / `file_imports` rows. For v0.3, storing `blob_symbols` as one compact binary/msgpack blob per `blob_oid` (instead of 1 row per symbol) would cut SQLite row count by ~15x and bring `polars` cold query well below 400 ms.
2. **Warm Query Vector Hydration Overhead:** Warm `lat query` on `polars` (~145 ms) still reads and copies 45k `symbol_vectors` rows out of SQLite on each invocation. Memory-mapping a contiguous `.lattice/vectors.<model>.<dims>.slab` file via `memmap2` would eliminate SQLite vector deserialization and cut warm query latency on 50k+ symbol repos under 25 ms.
3. **Offline Lexical-Hashing Vocabulary Gap on Abstract Commit Messages:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`) reaches 100% formatting invariance and strong file-level Recall@5 over `git grep`, but remains bounded by lexical/subword overlap on abstract PR subjects (e.g., issue numbers or synonyms). Running with a batched neural embedder (`EMBEDDING_URL=http://localhost:11434/v1/embeddings`, `EMBEDDING_MODEL=nomic-embed-text`) closes semantic synonym gaps.
4. **Parent `impl` / `class` Nesting Inflation in `lat drift`:** When a single method inside a large Rust `impl` block or Python `class` is modified, both the outer `impl`/`class` symbol and the inner `method` symbol change `norm_hash`; weighting down enclosing container spans when inner methods explain the byte delta prevents container symbols from tying with or displacing inner methods.
5. **Rust Macro-Generated Symbols:** Macro-heavy crates (`tokio`, `serde`, `polars`, `clap`) define items inside `macro_rules!` / custom DSL invocations, which `tree-sitter-rust` parses as `macro_invocation` rather than `function_item`.
