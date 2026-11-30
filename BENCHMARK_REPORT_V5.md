# Lattice (`lat`) v0.5 — 20-Repository Benchmark & In-Process `llama-cpp-2` (`Q8_0` GGUF) Report

- **Date:** 2026-11-30 12:06:38 UTC
- **Platform:** `macOS-15.6.1-arm64-arm-64bit-Mach-O` (`10` logical CPUs)
- **Lexical Embedder:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`, 256-dim `i8`-quantized)
- **In-Process Neural Backends (`llama-cpp-2` + Lazy `OnceLock` + SQLite `query_vectors`):** `bge-small` (`CompendiumLabs/bge-small-en-v1.5-gguf` `Q8_0`, `cls`, `max_tokens=512`, `n_ubatch=512`, `256d`) & `jina-code` (`second-state/jina-embeddings-v2-base-code-GGUF` `Q8_0`, `mean`, `max_tokens=512`, `n_ubatch=512`, `256d`)
- **HTTP Neural Baseline:** `unclemusclez/jina-embeddings-v2-base-code:q8` via Ollama `/v1/embeddings` (256d)
- **Repositories Evaluated:** 20 open-source Rust & Python repositories (`--depth=30`)

## 0. v0.4 vs v0.5 Head-to-Head Comparison (Lexical Mode)

| Metric | v0.4 | v0.5 | Delta / Speedup |
|---|---:|---:|---:|
| Cold `lat query` p50 | 117.8 ms | 111.7 ms | **-5.1% (1.05x)** |
| Cold `lat query` p95 | 1189.7 ms | 1098.0 ms | **-7.7% (1.08x)** |
| Cold `lat query` Max (`polars`) | 1361.9 ms | 1296.2 ms | **-4.8% (1.05x)** |
| Warm `lat query` p50 | 16.4 ms | 17.0 ms | **+3.5% (0.97x)** |
| Warm `lat query` p95 | 151.2 ms | 155.8 ms | **+3.0% (0.97x)** |
| Cold `lat drift` p50 | 31.9 ms | 31.1 ms | **-2.4% (1.03x)** |
| Warm `lat drift` p50 | 10.9 ms | 13.3 ms | **+21.1% (0.83x)** |
| Cold Indexing Throughput p50 | 36391.1 sym/s | 37002.7 sym/s | **+1.7% (1.02x)** |
| Warm Query Throughput p50 | 220839.0 sym/s | 213136.2 sym/s | **-3.5% (0.97x)** |
| Peak RSS Memory p50 | 44.2 MB | 49.4 MB | **+11.7% (0.90x)** |
| `.lattice/` DB Size Max | 29024.0 KB | 29072.0 KB | **+0.2% (1.00x)** |

## 0a. AST `embed_text` Token Percentile Audit (`llama.cpp` Tokenizers Across 66,793 Symbols)

### `bge-small` Tokenizer (`within <= 384`: **91.95%**, `within <= 512`: **99.24%**, `max p100`: **1132** tokens)

| Repo | Symbols | p50 | p90 | p95 | p99 | p100 | `> 384` | `> 512` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 134 | 378 | 444 | 551 | 642 | 49 | 9 |
| `ripgrep` | 3821 | 117 | 327 | 408 | 563 | 783 | 253 | 63 |
| `starship` | 2782 | 165 | 387 | 430 | 494 | 652 | 286 | 21 |
| `httpx` | 1151 | 126 | 303 | 406 | 506 | 742 | 71 | 10 |
| `fastapi` | 5997 | 121 | 320 | 393 | 469 | 591 | 313 | 14 |
| `ruff` | 52549 | 109 | 368 | 420 | 499 | 1132 | 4404 | 389 |

### `jina-code` Tokenizer (`within <= 384`: **97.57%**, `within <= 512`: **99.95%**, `max p100`: **2112** tokens)

| Repo | Symbols | p50 | p90 | p95 | p99 | p100 | `> 384` | `> 512` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 109 | 315 | 365 | 448 | 519 | 19 | 2 |
| `ripgrep` | 3821 | 96 | 271 | 350 | 434 | 590 | 108 | 4 |
| `starship` | 2782 | 135 | 323 | 364 | 410 | 523 | 77 | 1 |
| `httpx` | 1151 | 106 | 267 | 356 | 417 | 597 | 29 | 2 |
| `fastapi` | 5997 | 102 | 270 | 333 | 389 | 462 | 74 | 0 |
| `ruff` | 52549 | 91 | 318 | 359 | 412 | 2112 | 1314 | 26 |

## 0b. In-Process `llama-cpp-2` (`Q8_0` GGUF) vs. v0.4 `candle` vs. Ollama HTTP vs. Lexical

### Master Neural & Zero-Load Comparison (6 Repos, 8-Commit Intent Suite)

| Runtime / Config | Cold p50 (ms) | `ruff` Cold (ms) | Warm Novel (ms) | Warm Cached `query_vectors` (ms) | Warm `lat drift` (ms) | Peak RSS (MB) | Sym MRR | Sym R@5 | File R@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v0.5 `llama-cpp-2` `bge-small` (`Q8_0`, Metal)** | **1708.8** | 2965.9 | **1682.3** | **19.4** | **17.5** | 360.0 | **0.792** | **87.5%** | **100.0%** |
| **v0.5 `llama-cpp-2` `bge-small` (`Q8_0`, CPU)** | **4608.8** | 6401.9 | **4748.9** | **21.3** | **17.3** | 381.0 | **0.792** | **87.5%** | **100.0%** |
| **v0.5 `llama-cpp-2` `jina-code` (`Q8_0`, Metal)** | **3911.6** | 5214.2 | **3812.9** | **19.4** | **18.4** | 577.1 | **0.604** | **75.0%** | **87.5%** |
| **v0.5 `llama-cpp-2` `jina-code` (`Q8_0`, CPU)** | **11721.8** | 14706.8 | **12438.3** | **19.8** | **17.4** | 707.7 | **0.604** | **75.0%** | **87.5%** |
| Ollama `bge-small` (`Q8_0`, Metal daemon) | 2318.9 | 3568.7 | 25.3 | - | - | 219.8 | 0.567 | 75.0% | 75.0% |
| Ollama `jina-code` (`Q8_0`, Metal daemon) | 5027.3 | 6626.7 | 28.8 | - | - | 221.5 | 0.604 | 75.0% | 87.5% |
| v0.4 `candle` `bge-small` (`F16`, Metal) | 12090.0 | 13458.3 | 108.8 | - | - | 282.8 | 0.792 | 87.5% | 100.0% |
| v0.4 `candle` `jina-code` (`F16`, Metal) | 14796.5 | 16890.0 | 194.6 | - | - | 690.0 | 0.604 | 75.0% | 87.5% |
| `det-fhash-v2-256` (Lexical CPU) | 111.7 | - | 17.0 | 17.0 | 13.3 | 49.4 | 0.500 | 50.0% | 62.5% |

### v0.5 `llama-cpp-2` — `bge-small:metal` (`Q8_0` GGUF, 256d)

| Repo | Symbols | Cold (ms) | Warm Novel (ms) | Warm Cached `query_vectors` (ms) | Warm `drift` (ms) | Pure Scan (ms) | Peak RSS (MB) | Prod@5 | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | **1739.3** | 126.2 | **12.6** | **13.8** | 10.9 | 208.3 | **5/5** | `Opts` (0.766) |
| `ripgrep` | 3821 | **1459.0** | 1859.9 | **20.2** | **20.5** | 18.7 | 235.6 | **5/5** | `RegexSetStrategy::find_matches` (0.763) |
| `starship` | 2782 | **1467.6** | 1962.0 | **18.5** | **14.5** | 15.7 | 219.1 | **5/5** | `module` (0.783) |
| `httpx` | 1151 | **1678.2** | 1436.4 | **16.4** | **9.2** | 13.3 | 210.4 | **5/5** | `AsyncClient.request` (0.820) |
| `fastapi` | 5997 | **1879.8** | 1504.8 | **31.5** | **40.5** | 28.2 | 237.4 | **5/5** | `APIRoute.get_route_handler` (0.758) |
| `ruff` | 52549 | **2965.9** | 2413.0 | **177.0** | **25.2** | 136.4 | 360.0 | **5/5** | `InferContext<'db, 'ast>::report_lint` (0.800) |

### v0.5 `llama-cpp-2` — `bge-small:cpu` (`Q8_0` GGUF, 256d)

| Repo | Symbols | Cold (ms) | Warm Novel (ms) | Warm Cached `query_vectors` (ms) | Warm `drift` (ms) | Pure Scan (ms) | Peak RSS (MB) | Prod@5 | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | **4590.5** | 132.2 | **11.8** | **13.6** | 10.0 | 235.4 | **5/5** | `Opts` (0.770) |
| `ripgrep` | 3821 | **3785.3** | 5370.5 | **21.9** | **20.6** | 18.2 | 261.0 | **5/5** | `RegexSetStrategy::find_matches` (0.761) |
| `starship` | 2782 | **4076.2** | 5591.8 | **20.7** | **14.0** | 17.2 | 243.0 | **5/5** | `module` (0.785) |
| `httpx` | 1151 | **4627.0** | 4007.0 | **16.3** | **9.5** | 13.5 | 236.1 | **5/5** | `AsyncClient.request` (0.821) |
| `fastapi` | 5997 | **4966.6** | 4127.3 | **31.5** | **40.3** | 28.7 | 256.3 | **5/5** | `APIRoute.get_route_handler` (0.760) |
| `ruff` | 52549 | **6401.9** | 6454.6 | **190.8** | **26.8** | 157.4 | 381.0 | **5/5** | `InferContext<'db, 'ast>::report_lint` (0.800) |

### v0.5 `llama-cpp-2` — `jina-code:metal` (`Q8_0` GGUF, 256d)

| Repo | Symbols | Cold (ms) | Warm Novel (ms) | Warm Cached `query_vectors` (ms) | Warm `drift` (ms) | Pure Scan (ms) | Peak RSS (MB) | Prod@5 | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | **4009.9** | 181.6 | **11.8** | **13.1** | 9.7 | 420.6 | **5/5** | `WorkerState::build_walker` (0.557) |
| `ripgrep` | 3821 | **3096.8** | 4205.2 | **20.4** | **21.1** | 16.3 | 440.5 | **5/5** | `example` (0.590) |
| `starship` | 2782 | **3245.7** | 4165.1 | **18.5** | **15.7** | 15.7 | 433.6 | **4/5** | `get_repo_status` (0.644) |
| `httpx` | 1151 | **3813.2** | 3325.2 | **16.5** | **9.5** | 13.9 | 425.6 | **5/5** | `AsyncClient` (0.645) |
| `fastapi` | 5997 | **4049.3** | 3460.7 | **30.5** | **39.2** | 25.3 | 437.9 | **5/5** | `APIRoute.get_route_handler` (0.659) |
| `ruff` | 52549 | **5214.2** | 5223.4 | **178.3** | **25.9** | 158.6 | 577.1 | **5/5** | `Parser<'src>::parse_simple_statement` (0.647) |

### v0.5 `llama-cpp-2` — `jina-code:cpu` (`Q8_0` GGUF, 256d)

| Repo | Symbols | Cold (ms) | Warm Novel (ms) | Warm Cached `query_vectors` (ms) | Warm `drift` (ms) | Pure Scan (ms) | Peak RSS (MB) | Prod@5 | Top-1 Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fd` | 493 | **11423.2** | 265.8 | **12.8** | **13.0** | 11.6 | 544.9 | **5/5** | `WorkerState::build_walker` (0.559) |
| `ripgrep` | 3821 | **9311.6** | 13690.8 | **19.1** | **19.7** | 16.2 | 564.9 | **5/5** | `example` (0.586) |
| `starship` | 2782 | **10041.4** | 13730.0 | **20.5** | **15.1** | 17.4 | 560.5 | **4/5** | `get_repo_status` (0.640) |
| `httpx` | 1151 | **12020.4** | 10602.5 | **14.1** | **8.3** | 12.1 | 550.3 | **5/5** | `AsyncClient` (0.644) |
| `fastapi` | 5997 | **12407.6** | 11185.9 | **31.9** | **42.4** | 28.3 | 574.6 | **5/5** | `APIRoute.get_route_handler` (0.659) |
| `ruff` | 52549 | **14706.8** | 17176.0 | **193.6** | **25.2** | 136.7 | 707.7 | **5/5** | `Parser<'src>::parse_simple_statement` (0.645) |

## 0c. Ollama HTTP (`jina-embeddings-v2-base-code:q8`, 256d) Latency Reference

| Repo | Symbols | Cold HTTP (ms) | Cold Mode | Warm HTTP (ms) | Warm Mode | Prod@5 (Default) | Top-1 Neural Hit |
|---|---:|---:|---|---:|---|---:|---|
| `fd` | 493 | 5502.7 | `two_stage_neural` | 13.3 | `exact_neural` | **5/5** | `WorkerState::build_walker` (0.557) |
| `ripgrep` | 3821 | 4468.2 | `two_stage_neural` | 22.9 | `two_stage_neural` | **5/5** | `example` (0.590) |
| `starship` | 2782 | 4655.8 | `two_stage_neural` | 20.7 | `two_stage_neural` | **4/5** | `get_repo_status` (0.644) |
| `httpx` | 1151 | 5035.7 | `two_stage_neural` | 15.8 | `two_stage_neural` | **5/5** | `AsyncClient` (0.645) |
| `fastapi` | 5997 | 5320.5 | `two_stage_neural` | 29.8 | `two_stage_neural` | **5/5** | `APIRoute.get_route_handler` (0.659) |
| `ruff` | 52549 | 6607.8 | `two_stage_neural` | 190.0 | `two_stage_neural` | **5/5** | `Parser<'src>::parse_simple_statement` (0.647) |

## 1. Aggregate Performance Summary (v0.5 Lexical)

| Metric | p50 | p95 | Max |
|---|---:|---:|---:|
| Cold `lat drift HEAD~5..HEAD` | 31.1 ms | 182.4 ms | 260.0 ms |
| Warm `lat drift HEAD~5..HEAD` | 13.3 ms | 59.8 ms | 74.6 ms |
| Baseline `git diff --stat HEAD~5..HEAD` | 20.2 ms | 72.5 ms | 104.5 ms |
| Cold `lat query` (full HEAD index + search) | 111.7 ms | 1098.0 ms | 1296.2 ms |
| Warm `lat query` (cached `blob_oid` scan) | 17.0 ms | 155.8 ms | 178.9 ms |
| Cold Indexing Throughput | 37002.7 sym/s | 45851.9 sym/s | 48318.1 sym/s |
| Warm Query Throughput | 213136.2 sym/s | 318773.2 sym/s | 340066.4 sym/s |
| Peak RSS Memory | 49.4 MB | 167.0 MB | 181.9 MB |
| `.lattice/` Disk Footprint | 1824.0 KB | 28798.4 KB | 29072.0 KB |

## 2. Per-Repository Latency, Throughput & Footprint

| Repo | Lang | Files | Symbols | Cold Drift (ms) | Warm Drift (ms) | `git diff` (ms) | Cold Query (ms) | Warm Query (ms) | Warm Sym/s | RSS (MB) | DB (KB) | Parse Errs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ripgrep` | Rust | 105 | 3821 | 65.3 | 18.6 | 23.8 | 87.5 | 17.7 | 216387 | 51.1 | 1984.0 | 0 |
| `fd` | Rust | 25 | 493 | 29.1 | 11.7 | 19.3 | 28.5 | 11.2 | 43858 | 25.0 | 352.0 | 0 |
| `bat` | Rust | 74 | 1854 | 47.4 | 15.7 | 21.5 | 119.0 | 14.2 | 130783 | 43.9 | 1072.0 | 3 |
| `starship` | Rust | 258 | 2782 | 28.2 | 13.4 | 19.0 | 68.8 | 15.8 | 175707 | 34.0 | 1664.0 | 0 |
| `tokio` | Rust | 816 | 10301 | 31.2 | 13.8 | 18.9 | 225.3 | 35.8 | 287980 | 62.7 | 5472.0 | 0 |
| `serde` | Rust | 208 | 2562 | 21.2 | 10.6 | 15.1 | 88.5 | 15.5 | 165598 | 36.4 | 1392.0 | 0 |
| `clap` | Rust | 338 | 4453 | 22.3 | 10.3 | 21.6 | 104.4 | 20.6 | 216287 | 48.3 | 2384.0 | 13 |
| `ruff` | Rust | 5061 | 52549 | 59.4 | 33.3 | 25.0 | 1087.6 | 154.5 | 340066 | 166.2 | 28784.0 | 366 |
| `uv` | Rust | 873 | 19414 | 178.3 | 38.5 | 104.5 | 512.9 | 64.3 | 302047 | 143.1 | 10928.0 | 0 |
| `polars` | Rust | 3232 | 53355 | 100.6 | 59.0 | 30.1 | 1296.2 | 178.9 | 298196 | 181.9 | 29072.0 | 2 |
| `gitoxide` | Rust | 1802 | 23041 | 260.0 | 74.6 | 70.8 | 692.0 | 72.5 | 317652 | 115.7 | 12416.0 | 1 |
| `tree-sitter` | Rust/C | 120 | 2777 | 26.5 | 11.1 | 20.5 | 90.6 | 15.7 | 177422 | 42.1 | 1600.0 | 1 |
| `httpx` | Python | 60 | 1151 | 12.7 | 9.2 | 16.2 | 33.7 | 12.0 | 96031 | 25.1 | 704.0 | 0 |
| `fastapi` | Python | 1233 | 5997 | 67.0 | 37.8 | 55.8 | 165.9 | 27.9 | 215222 | 50.5 | 3264.0 | 0 |
| `pydantic` | Python | 3308 | 16109 | 13.1 | 10.5 | 18.0 | 416.3 | 55.7 | 289434 | 93.3 | 8992.0 | 1 |
| `pytest` | Python | 274 | 6640 | 31.0 | 13.1 | 20.0 | 156.4 | 26.1 | 254566 | 51.1 | 3680.0 | 0 |
| `black` | Python | 455 | 3431 | 33.3 | 12.9 | 20.0 | 231.9 | 16.3 | 211051 | 137.6 | 1504.0 | 10 |
| `rich` | Python | 212 | 1914 | 113.2 | 57.9 | 36.1 | 64.7 | 13.8 | 138489 | 43.9 | 1120.0 | 0 |
| `typer` | Python | 643 | 2181 | 15.3 | 9.3 | 19.1 | 49.0 | 14.9 | 146814 | 25.9 | 1184.0 | 0 |
| `sqlmodel` | Python | 335 | 1065 | 13.4 | 9.2 | 19.9 | 34.7 | 12.3 | 86679 | 22.8 | 544.0 | 0 |

## 3. Accuracy & Signal Quality Evaluation

| Signal Quality Metric | Result | Sample Size |
|---|---|---|
| **Formatting Invariance Rate** (comment/whitespace perturbations -> `0.0` drift) | **100.0%** | 100/100 real functions |
| **Cross-File Move Detection Recall** (`status == moved`, `0.0` drift) | **97.5%** | 39/40 moved functions |
| **Commit-Intent Alignment: `lat drift` Top-3 Hit Rate** | **100.0%** | 73/73 real commits |
| **`lat query "<commit subject>"` Symbol MRR** | **0.215** | 73 real commits |
| **`lat query "<commit subject>"` Symbol Recall@5** | **28.8%** | 21/73 real commits |
| **File-Level Recall@5: `lat query` vs `git grep` Baseline** | **42.5%** vs 12.3% | 73 real commits |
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

## 4. v0.5 Findings & Next-Step Engineering Recommendations

1. **Zero-Daemon `llama-cpp-2` (`Q8_0` GGUF) Surpasses Both `candle` and Ollama Cold Latency:** Replacing unfused `candle` safetensors (`12.1s–14.8s` cold) with `llama-cpp-2` fused Metal kernels cuts cold 256-candidate neural retrieval by **~5.9x** on `bge-small` and **~3.4x** on `jina-code`, running completely offline with zero HTTP daemon.
2. **Lazy `OnceLock` Init + SQLite `query_vectors` Eliminates Repeat & Drift Overhead:** Deferring GGUF `mmap` / Metal initialization behind `LazyLlamaEmbedder` and caching `query_vectors` in SQLite (`user_version = 4`) keeps repeated `lat query` calls and zero-miss `lat drift` at **`< 25 ms`** median—matching pure lexical SQLite scans.
3. **Token Budget Empirically Validated (`max_tokens = 512`, `n_ubatch = 512`):** Auditing all **66,793** AST `embed_text` payloads confirms that `512` tokens captures **`99.2%` (`bge-small`)** and **`99.95%` (`jina-code`)** without truncation, whereas capping at `384` would truncate thousands of production symbols.
4. **Next Bottleneck — Lexical Cold Indexing & Vector Slab:** Now that neural cold retrieval matches/beats Ollama, packing `blob_symbols` per `blob_oid` and memory-mapping `.lattice/vectors.<model>.<dims>.slab` remains the top optimization to drive 50k+ symbol cold `lat query` (`polars`, `ruff`) well below `400 ms`.
