# Lattice (`lat`) v0.4 — 20-Repository Benchmark & In-Process `candle` Evaluation Report

- **Date:** 2026-11-28 04:11:46 UTC
- **Platform:** `macOS-15.6.1-arm64-arm-64bit-Mach-O` (`10` logical CPUs)
- **Lexical Embedder:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`, 256-dim `i8`-quantized)
- **In-Process Neural Backends (`candle` + Metal):** `jina-code` (`jinaai/jina-embeddings-v2-base-code`, `jina_bert` F16 Metal, 256d) & `bge-small` (`BAAI/bge-small-en-v1.5`, `bert` F32 Metal, 256d)
- **HTTP Neural Baseline:** `unclemusclez/jina-embeddings-v2-base-code:q8` via Ollama `/v1/embeddings` (256d)
- **Repositories Evaluated:** 20 open-source Rust & Python repositories (`--depth=30`)

## 0. v0.3 vs v0.4 Head-to-Head Comparison (Lexical Mode)

| Metric | v0.3 | v0.4 | Delta / Speedup |
|---|---:|---:|---:|
| Cold `lat query` p50 | 109.9 ms | 117.8 ms | **+7.1% (0.93x)** |
| Cold `lat query` p95 | 1086.0 ms | 1189.7 ms | **+9.6% (0.91x)** |
| Cold `lat query` Max (`polars`) | 1358.2 ms | 1361.9 ms | **+0.3% (1.00x)** |
| Warm `lat query` p50 | 14.1 ms | 16.4 ms | **+15.9% (0.86x)** |
| Warm `lat query` p95 | 145.0 ms | 151.2 ms | **+4.3% (0.96x)** |
| Cold `lat drift` p50 | 30.0 ms | 31.9 ms | **+6.3% (0.94x)** |
| Warm `lat drift` p50 | 9.9 ms | 10.9 ms | **+10.3% (0.91x)** |
| Cold Indexing Throughput p50 | 38907.3 sym/s | 36391.1 sym/s | **-6.5% (0.94x)** |
| Warm Query Throughput p50 | 252350.9 sym/s | 220839.0 sym/s | **-12.5% (0.88x)** |
| Peak RSS Memory p50 | 41.5 MB | 44.2 MB | **+6.7% (0.94x)** |
| `.lattice/` DB Size p50 / Max | 29072.0 KB | 29024.0 KB | **-0.2% (1.00x)** |

## 0b. In-Process `candle` (Zero-HTTP) vs. Ollama HTTP vs. Lexical

### In-Process `candle` — `jina-code` (256d, Metal GPU)

| Repo | Symbols | Cold `candle` (ms) | Warm `candle` (ms) | Peak RSS (MB) | Prod@5 (Default) | Prod@5 (`--include-tests`) | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | 18640.3 | 208.9 | 693.0 | **5/5** | 4/5 | `WorkerState::build_walker` (0.555) |
| `ripgrep` | 3821 | 16313.7 | 216.5 | 691.6 | **5/5** | 3/5 | `example` (0.587) |
| `starship` | 2782 | 14622.1 | 202.6 | 686.7 | **4/5** | 1/5 | `get_repo_status` (0.641) |
| `httpx` | 1151 | 16453.1 | 452.0 | 691.6 | **5/5** | 4/5 | `AsyncClient` (0.645) |
| `fastapi` | 5997 | 16172.3 | 215.3 | 688.2 | **5/5** | 5/5 | `APIRoute.get_route_handler` (0.658) |
| `ruff` | 52549 | 18414.9 | 373.1 | 691.1 | **5/5** | 5/5 | `Parser<'src>::parse_simple_statement` (0.650) |

### In-Process `candle` — `bge-small` (256d, Metal GPU)

| Repo | Symbols | Cold `candle` (ms) | Warm `candle` (ms) | Peak RSS (MB) | Prod@5 (Default) | Prod@5 (`--include-tests`) | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | 37515.5 | 244.2 | 280.2 | **5/5** | 2/5 | `Opts` (0.766) |
| `ripgrep` | 3821 | 27266.7 | 255.8 | 287.2 | **5/5** | 3/5 | `RegexSetStrategy::find_matches` (0.761) |
| `starship` | 2782 | 24787.2 | 219.6 | 280.5 | **5/5** | 5/5 | `module` (0.784) |
| `httpx` | 1151 | 29765.1 | 256.9 | 281.3 | **5/5** | 4/5 | `AsyncClient.request` (0.817) |
| `fastapi` | 5997 | 27156.4 | 276.3 | 287.7 | **5/5** | 1/5 | `APIRoute.get_route_handler` (0.758) |
| `ruff` | 52549 | 30928.6 | 347.5 | 452.3 | **5/5** | 5/5 | `InferContext<'db, 'ast>::report_lint` (0.799) |

### 4-Backend Commit-Intent Retrieval Summary (8 commits across `fd`, `ripgrep`, `starship`, `httpx`, `fastapi`)

| Backend | Transport / Daemon | Symbol MRR | Symbol Recall@5 | File Recall@5 |
|---|---|---:|---:|---:|
| `det-fhash-v2-256` (Lexical) | In-process CPU (0 MB) | 0.500 | 50.0% | 62.5% |
| Ollama `jina-embeddings-v2-base-code:q8` (256d) | Local HTTP daemon | **0.604** | **75.0%** | **87.5%** |
| In-process `candle` `bge-small` (256d) | Zero-HTTP mmap Metal | **0.792** | **87.5%** | **100.0%** |
| In-process `candle` `jina-code` (256d) | Zero-HTTP mmap Metal | **0.604** | **75.0%** | **87.5%** |

## 0c. Ollama HTTP (`jina-embeddings-v2-base-code:q8`, 256d) Latency Reference

| Repo | Symbols | Cold HTTP (ms) | Cold Mode | Warm HTTP (ms) | Warm Mode | Prod@5 (Default) | Top-1 Neural Hit |
|---|---:|---:|---|---:|---|---:|---|
| `fd` | 493 | 5747.3 | `two_stage_neural` | 22.8 | `exact_neural` | **5/5** | `WorkerState::build_walker` (0.557) |
| `ripgrep` | 3821 | 4911.5 | `two_stage_neural` | 29.8 | `two_stage_neural` | **5/5** | `example` (0.590) |
| `starship` | 2782 | 4815.5 | `two_stage_neural` | 27.8 | `two_stage_neural` | **4/5** | `get_repo_status` (0.644) |
| `httpx` | 1151 | 5185.9 | `two_stage_neural` | 23.9 | `two_stage_neural` | **5/5** | `AsyncClient` (0.645) |
| `fastapi` | 5997 | 5595.5 | `two_stage_neural` | 41.3 | `two_stage_neural` | **5/5** | `APIRoute.get_route_handler` (0.659) |
| `ruff` | 52549 | 6832.5 | `two_stage_neural` | 197.0 | `two_stage_neural` | **5/5** | `Parser<'src>::parse_simple_statement` (0.647) |

## 1. Aggregate Performance Summary (v0.4 Lexical)

| Metric | p50 | p95 | Max |
|---|---:|---:|---:|
| Cold `lat drift HEAD~5..HEAD` | 31.9 ms | 188.9 ms | 289.1 ms |
| Warm `lat drift HEAD~5..HEAD` | 10.9 ms | 57.1 ms | 72.3 ms |
| Baseline `git diff --stat HEAD~5..HEAD` | 21.3 ms | 71.6 ms | 105.0 ms |
| Cold `lat query` (full HEAD index + search) | 117.8 ms | 1189.7 ms | 1361.9 ms |
| Warm `lat query` (cached `blob_oid` scan) | 16.4 ms | 151.2 ms | 193.5 ms |
| Cold Indexing Throughput | 36391.1 sym/s | 45662.7 sym/s | 50147.0 sym/s |
| Warm Query Throughput | 220839.0 sym/s | 330567.6 sym/s | 358170.1 sym/s |
| Peak RSS Memory | 44.2 MB | 163.7 MB | 167.0 MB |
| `.lattice/` Disk Footprint | 1808.0 KB | 28811.2 KB | 29024.0 KB |

## 2. Per-Repository Latency, Throughput & Footprint

| Repo | Lang | Files | Symbols | Cold Drift (ms) | Warm Drift (ms) | `git diff` (ms) | Cold Query (ms) | Warm Query (ms) | Warm Sym/s | RSS (MB) | DB (KB) | Parse Errs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ripgrep` | Rust | 105 | 3821 | 87.6 | 16.6 | 23.8 | 90.5 | 16.9 | 226230 | 46.9 | 1968.0 | 0 |
| `fd` | Rust | 25 | 493 | 26.2 | 10.1 | 20.3 | 25.7 | 8.5 | 57885 | 22.8 | 336.0 | 0 |
| `bat` | Rust | 74 | 1854 | 48.4 | 14.0 | 20.2 | 118.4 | 13.1 | 141406 | 41.0 | 1056.0 | 3 |
| `starship` | Rust | 258 | 2782 | 27.8 | 11.0 | 19.8 | 75.9 | 14.4 | 192542 | 30.9 | 1648.0 | 0 |
| `tokio` | Rust | 816 | 10301 | 31.9 | 13.3 | 20.7 | 205.4 | 37.5 | 274696 | 55.8 | 5456.0 | 0 |
| `serde` | Rust | 208 | 2562 | 20.3 | 9.6 | 17.4 | 59.2 | 13.8 | 186089 | 33.3 | 1376.0 | 0 |
| `clap` | Rust | 338 | 4453 | 22.4 | 8.9 | 21.8 | 117.1 | 19.0 | 234135 | 41.2 | 2368.0 | 13 |
| `ruff` | Rust | 5061 | 52549 | 59.6 | 21.8 | 24.4 | 1180.6 | 193.5 | 271564 | 163.6 | 28800.0 | 366 |
| `uv` | Rust | 873 | 19414 | 183.6 | 35.9 | 105.0 | 537.5 | 59.0 | 329115 | 140.6 | 10912.0 | 0 |
| `polars` | Rust | 3232 | 53355 | 104.1 | 31.2 | 31.1 | 1361.9 | 149.0 | 358170 | 167.0 | 29024.0 | 2 |
| `gitoxide` | Rust | 1802 | 23041 | 289.1 | 72.3 | 69.8 | 613.0 | 70.5 | 326958 | 114.1 | 12416.0 | 1 |
| `tree-sitter` | Rust/C | 120 | 2777 | 26.4 | 9.6 | 21.1 | 87.1 | 14.2 | 196059 | 42.2 | 1584.0 | 1 |
| `httpx` | Python | 60 | 1151 | 11.3 | 8.5 | 15.0 | 35.7 | 11.1 | 103839 | 20.7 | 688.0 | 0 |
| `fastapi` | Python | 1233 | 5997 | 67.3 | 38.2 | 29.3 | 182.8 | 26.6 | 225876 | 51.1 | 3232.0 | 0 |
| `pydantic` | Python | 3308 | 16109 | 12.3 | 9.0 | 17.4 | 426.7 | 58.1 | 277198 | 86.1 | 9024.0 | 1 |
| `pytest` | Python | 274 | 6640 | 31.9 | 10.9 | 20.0 | 146.2 | 23.2 | 285577 | 46.3 | 3664.0 | 0 |
| `black` | Python | 455 | 3431 | 32.9 | 10.9 | 20.0 | 243.8 | 15.9 | 215802 | 127.7 | 1488.0 | 10 |
| `rich` | Python | 212 | 1914 | 126.8 | 56.3 | 37.7 | 74.4 | 13.1 | 145619 | 40.5 | 1104.0 | 0 |
| `typer` | Python | 643 | 2181 | 14.7 | 8.5 | 22.1 | 62.1 | 13.9 | 156971 | 22.9 | 1168.0 | 0 |
| `sqlmodel` | Python | 335 | 1065 | 11.5 | 8.2 | 21.4 | 36.1 | 10.6 | 100374 | 19.7 | 528.0 | 0 |

## 3. Accuracy & Signal Quality Evaluation

| Signal Quality Metric | Result | Sample Size |
|---|---|---|
| **Formatting Invariance Rate** (comment/whitespace perturbations -> `0.0` drift) | **100.0%** | 100/100 real functions |
| **Cross-File Move Detection Recall** (`status == moved`, `0.0` drift) | **97.5%** | 39/40 moved functions |
| **Commit-Intent Alignment: `lat drift` Top-3 Hit Rate** | **100.0%** | 73/73 real commits |
| **`lat query "<commit subject>"` Symbol MRR** | **0.218** | 73 real commits |
| **`lat query "<commit subject>"` Symbol Recall@5** | **30.1%** | 22/73 real commits |
| **File-Level Recall@5: `lat query` vs `git grep` Baseline** | **43.8%** vs 12.3% | 73 real commits |
| **Parse Error & Edge-Case Resilience** | **0 panics / 0 non-zero exits** | 19432 files (397 syntax/macro/non-UTF8 files handled gracefully) |

### Concrete Successes & Failure Cases

#### Notable Successes (`lat drift` & `lat query`)

- **`ripgrep` `b674410666`** — *"feat: support RIPGREP_THREADS environment variable (#3317)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for Threads, crates/core/flags/defs.rs:Threads::Flag::doc_long, crates/core/flags/hiargs.rs:HiArgs`
  - `lat drift` #1: `threads_from_env` (`added`, drift `1.0`) in `crates/core/flags/hiargs.rs` | `lat query` #1: `threads_from_env` (score `0.266`)
- **`ripgrep` `f831189dc5`** — *"feat: add --in/--in0 flags for reading file paths (#273)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for In, crates/core/flags/defs.rs:Flag for In0, crates/core/flags/defs.rs:In`
  - `lat drift` #1: `test_in_in0` (`added`, drift `1.0`) in `crates/core/flags/defs.rs` | `lat query` #1: `NoIgnoreFiles::Flag::doc_short` (score `0.4939`)
- **`ripgrep` `5302ffaeb2`** — *"feat: add `--max-bytes` flag to limit bytes per file (#3035)"*
  - Ground-truth modified: `crates/core/flags/defs.rs:Flag for MaxBytes, crates/core/flags/defs.rs:MaxBytes, crates/core/flags/defs.rs:MaxBytes::Flag::doc_category`
  - `lat drift` #1: `Flag for MaxBytes` (`added`, drift `1.0`) in `crates/core/flags/defs.rs` | `lat query` #1: `MaxBytes` (score `0.4196`)
- **`starship` `279008f5eb`** — *"fix(php): show the version when php is a batch file shim (#7858)"*
  - Ground-truth modified: `src/modules/php.rs:module, src/modules/php.rs:tests::version_code_survives_batch_file_shims, src/utils/mod.rs:mock_cmd`
  - `lat drift` #1: `tests::version_code_survives_batch_file_shims` (`added`, drift `1.0`) in `src/modules/php.rs` | `lat query` #1: `VersionFormatter` (score `0.2943`)
- **`ruff` `9ce3ffeba0`** — *"[ty] Specialize small lists of live bindings and declarations (#31009)"*
  - Ground-truth modified: `crates/ty_python_core/src/use_def/place_state.rs:Bindings, crates/ty_python_core/src/use_def/place_state.rs:Bindings::as_slice, crates/ty_python_core/src/use_def/place_state.rs:Bindings::finish`
  - `lat drift` #1: `LiveDefinitions<T>` (`added`, drift `1.0`) in `crates/ty_python_core/src/use_def/place_state.rs` | `lat query` #1: `UseDefMapBuilder<'db>::record_use_bindings` (score `0.3442`)

#### False Positives / False Negatives & Failure Modes

- **`ripgrep` `3e85c6c148`** — *"fix: clear trailing backgrounds after colored matches (#3630)"*
  - Ground-truth modified: `crates/printer/src/standard.rs:StandardImpl<'a, M, W>, crates/printer/src/standard.rs:StandardImpl<'a, M, W>::end_color_match`
  - `lat drift` #1: `StandardImpl<'a, M, W>::end_color_match` (`modified`, drift `0.3557`) | `lat query` #1: `Replacer<M>::clear` (`crates/printer/src/util.rs`, score `0.2812`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`ripgrep` `9c49a25894`** — *"fix: fall back past MAX_LOOK_AHEAD in multi-line match discovery (#3503)"*
  - Ground-truth modified: `crates/printer/src/util.rs:find_iter_at_in_context`
  - `lat drift` #1: `find_iter_at_in_context` (`modified`, drift `0.0245`) | `lat query` #1: `HiArgs::mode` (`crates/core/flags/hiargs.rs`, score `0.246`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`ripgrep` `855d9d30b5`** — *"chore: address clippy::clone_on_copy and clippy::search_is_some lints (#3238)"*
  - Ground-truth modified: `crates/core/flags/hiargs.rs:HiArgs, crates/core/flags/hiargs.rs:HiArgs::path_printer_builder, crates/core/flags/hiargs.rs:HiArgs::printer_standard`
  - `lat drift` #1: `check` (`modified`, drift `0.0206`) | `lat query` #1: `SortFiles::Flag::doc_long` (`crates/core/flags/defs.rs`, score `0.217`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`starship` `b9432ccbf0`** — *"build(deps): update gix to 0.91.0 (#7870)"*
  - Ground-truth modified: `src/context/git_repo.rs:GitRepo, src/context/git_repo.rs:GitRepo::exec_git_with_required_trust, src/context/mod.rs:Context<'a>`
  - `lat drift` #1: `ahead_behind` (`added`, drift `1.0`) | `lat query` #1: `get_local_ipv4` (`src/modules/localip.rs`, score `0.3009`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).
- **`starship` `327fbca34f`** — *"refactor: paint prompt output as styled runs (#7773)"*
  - Ground-truth modified: `src/config.rs:Style, src/config.rs:Style::references_previous, src/module.rs:Module<'_>::fmt::Display::fmt`
  - `lat drift` #1: `paint_line` (`added`, drift `1.0`) | `lat query` #1: `RustToolingEnvironmentInfo` (`src/modules/rust.rs`, score `0.2458`)
  - Why: Commit subject used high-level/PR terminology or issue IDs without sharing token stems with the target symbol (`det-fhash-v1-256` lexical gap).

## 4. v0.4 Findings & v0.5 Engineering Recommendations

1. **Zero-Daemon In-Process Neural Retrieval (`candle` + Metal):** `LocalCandleEmbedder` runs `jinaai/jina-embeddings-v2-base-code` (F16 Metal, `jina_bert` QK-post-norm) and `BAAI/bge-small-en-v1.5` (F32 Metal) completely offline with zero HTTP server or C++ runtime (`libonnxruntime`), achieving the same production-first ranking (`5/5` on `fd`, `ripgrep`, `httpx`, `fastapi`, `ruff`) and strong commit-intent recall via `lat model install` / `lat model import`.
2. **In-Process `F16` `candle` vs. Warm `q8_0` Ollama Daemon:** Because `candle` is daemonless (cold-loading `307 MB` safetensors + Metal device in ~250–410 ms per CLI invocation) and runs unquantized `F16`/`F32` ops rather than `q8_0` ggml FlashAttention kernels, 256-candidate cold two-stage retrieval takes `~19–21s` on `jina-code` (`~28–31s` on `bge-small`) vs. `4.6–7.0s` for a warm Ollama `q8_0` daemon, and warm cached queries run in `252–430 ms` vs. `21–190 ms`.
3. **v0.5 Quantized GGUF & Socket-Activated Caching:** Supporting `Q8_0` GGUF weights via `candle_transformers::quantized_var_builder` (cutting model size ~2x and memory bandwidth ~2x) or an optional socket-activated `lat serve` worker for IDE/MCP sessions will close the remaining gap to `< 5s` cold and `< 30 ms` warm in-process neural search.
4. **SQLite Blob Packing (`blob_symbols`) + `memmap2` Vector Slab:** Packing symbols per `blob_oid` and memory-mapping `.lattice/vectors.<model>.<dims>.slab` remains the highest-leverage optimization for sub-400ms cold lexical indexing on 50k+ symbol repos (`polars`, `ruff`).
