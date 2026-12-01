# Lattice (`lat`) v1.1 — Multi-Language & `embeddinggemma-2` Benchmark Report

- **Date:** 2026-12-01 03:46:40 UTC
- **Platform:** `macOS-15.6.1-arm64-arm-64bit-Mach-O` (`10` logical CPUs)
- **Architecture:** Zero-overhead compile-time `LanguageExtractor` plugin registry (`src/ast/mod.rs`) with lazy per-thread `Parser` caching
- **Lexical Embedder:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`, 256-dim `i8`-quantized)
- **Neural Embedder:** `embeddinggemma-2-GGUF` (`unsloth/embeddinggemma-2-GGUF:embeddinggemma-2-UD-Q4_K_XL.gguf`, `mean` pooling, `256d`, Metal, `llama-cpp-4`)

## 1. Binary Size Comparison (Feature Matrix)

| Feature Profile | Cargo Flags | Extractors | Incremental Build (s) | Binary Size (MB) | Exact Size (Bytes) | Size Delta vs Minimal |
|---|---|---:|---:|---:|---:|---:|
| **minimal (rust + python)** | `--no-default-features --features lang-rust,lang-python` | 2 | 9.62 s | **25.64 MB** | 26,886,112 | 1.00x |
| **lang-infra** | `--no-default-features --features lang-infra` | 6 | 7.46 s | **25.80 MB** | 27,057,904 | 1.01x |
| **lang-web** | `--no-default-features --features lang-web` | 7 | 7.58 s | **40.07 MB** | 42,013,344 | 1.56x |
| **default (all-languages)** | `(default)` | 25 | 8.01 s | **73.45 MB** | 77,019,472 | 2.86x |

## 2. Multi-Language Repository Benchmark (`default` = `all-languages`, Lexical Mode)

**Aggregate (11 Repos):** Cold Query p50 **357.9 ms** (p95 3942.2 ms) | Warm Query p50 **40.7 ms** (p95 411.4 ms) | Cold Drift p50 **264.5 ms** | Warm Drift p50 **17.8 ms** | Cold Throughput p50 **13013.9 sym/s** | Warm Throughput p50 **70621.4 sym/s** | Peak RSS p50 **84.0 MB** | DB Footprint p50 **3008.0 KB**

| Repo | Languages | Files | Symbols | Cold Drift (ms) | Warm Drift (ms) | `git diff` (ms) | Cold Query (ms) | Warm Query (ms) | Cold Sym/s | Warm Sym/s | RSS (MB) | DB (KB) | Parse Errs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zod` | TypeScript/TSX | 630 | 4953 | 264.5 | 17.3 | 20.2 | 404.8 | 49.7 | 12234 | 99730 | 84.0 | 3280.0 | 0 |
| `cobra` | Go | 58 | 766 | 99.3 | 14.3 | 16.1 | 94.6 | 28.9 | 8098 | 26501 | 39.9 | 1008.0 | 0 |
| `terraform-aws-vpc` | Terraform/HCL | 108 | 2360 | 124.4 | 17.8 | 16.8 | 131.9 | 33.4 | 17891 | 70621 | 49.2 | 1168.0 | 0 |
| `traefik-helm-chart` | Helm/YAML | 195 | 1763 | 485.1 | 26.9 | 26.7 | 357.9 | 35.6 | 4926 | 49472 | 88.7 | 1216.0 | 0 |
| `awesome-compose` | Docker/YAML/Multi | 303 | 1469 | 1082.2 | 121.5 | 149.3 | 1825.3 | 82.5 | 805 | 17798 | 175.9 | 3008.0 | 0 |
| `fd` | Rust+TOML/MD | 47 | 780 | 83.9 | 16.3 | 19.4 | 72.1 | 29.9 | 10822 | 26091 | 38.6 | 768.0 | 0 |
| `ripgrep` | Rust+TOML/MD | 152 | 4004 | 224.9 | 21.2 | 23.4 | 217.3 | 40.7 | 18429 | 98348 | 69.7 | 3536.0 | 0 |
| `starship` | Rust+TOML/MD | 752 | 15109 | 417.7 | 17.7 | 19.4 | 765.0 | 75.6 | 19751 | 199972 | 198.5 | 8992.0 | 0 |
| `httpx` | Python+TOML/MD | 97 | 1590 | 109.6 | 14.9 | 16.2 | 122.2 | 33.8 | 13014 | 47024 | 45.7 | 1664.0 | 0 |
| `fastapi` | Python+YAML/MD | 3017 | 22517 | 1012.1 | 47.6 | 27.9 | 1291.2 | 128.5 | 17439 | 175232 | 167.7 | 15648.0 | 0 |
| `ruff` | Rust+Python+TOML/JSON | 7081 | 87534 | 2186.2 | 35.8 | 26.4 | 3942.2 | 411.4 | 22204 | 212759 | 378.9 | 74624.0 | 0 |

## 3. Multi-Language Semantic Retrieval (`embeddinggemma-2` Metal `UD-Q4_K_XL` `256d` vs Lexical)

**Aggregate (11 Repos):** Neural Cold p50 **7483.2 ms** (p95 23013.0 ms) | Neural Warm Cached p50 **52.5 ms** (p95 556.6 ms) | Peak RSS p50 **580.8 MB**

| Repo | Query | Lexical Top-1 | Neural `embeddinggemma-2` Top-1 (`path`, score) | Neural Cold (ms) | Neural Warm Cached (ms) | 1-Hop Neighbors |
|---|---|---|---|---:|---:|---|
| `zod` | `parse object schema validation error` | `Basic usage (0.372)` | `"parse (new obj)"` (`packages/bench/compile-validate-vs-parse.ts`, 0.8335) | 7683.2 | 56.7 | `packages/bench/metabench.ts` |
| `cobra` | `command flags persistent execute help` | `Command.Execute (0.453)` | `Command.execute` (`command.go`, 0.8670) | 6649.3 | 34.9 | - |
| `terraform-aws-vpc` | `nat gateway public subnet route table` | `Single NAT Gateway (0.446)` | `Single NAT Gateway` (`README.md`, 0.8406) | 4653.4 | 38.5 | `.github/contributing.md` |
| `traefik-helm-chart` | `deployment ingress service ports replicas` | `deployment.replicas (0.399)` | `providers.kubernetesIngressNGINX.namespaces` (`traefik/templates/_helpers.tpl`, 0.8126) | 6850.6 | 48.3 | - |
| `awesome-compose` | `postgres database service dockerfile port` | `PORT (0.385)` | `services.db` (`react-rust-postgres/compose.yaml`, 0.8911) | 23013.0 | 47.7 | - |
| `fd` | `directory walk ignore filter` | `OwnerFilter (0.337)` | `Features` (`CHANGELOG.md`, 0.8202) | 6085.5 | 205.9 | - |
| `ripgrep` | `regex pattern search matcher` | `PatternMatcher (0.515)` | `RegexMatcher` (`crates/searcher/src/testutil.rs`, 0.8791) | 5762.7 | 52.5 | - |
| `starship` | `git branch status prompt module` | `TransientPrompt и TransientRightPrompt в Cmd (0.338)` | `module` (`src/modules/git_status.rs`, 0.8756) | 12758.8 | 97.5 | `src/configs/git_status.rs`, `src/segment.rs` |
| `httpx` | `async http client request transport` | `Explicit transport instances (0.414)` | `API Differences` (`docs/async.md`, 0.8351) | 11569.4 | 38.5 | `docs/advanced/clients.md` |
| `fastapi` | `dependency injection route handler` | `Что такое инъекция зависимостей («Dependency Injection») { #what-is-dependency-injection } (0.426)` | `Dependency Injection` (`fastapi/.agents/skills/fastapi/SKILL.md`, 0.8428) | 9457.9 | 162.8 | `fastapi/.agents/skills/fastapi/references/dependencies.md`, `fastapi/.agents/skills/fastapi/references/fastapi-cloud.md`, `fastapi/.agents/skills/fastapi/references/other-tools.md` |
| `ruff` | `python lint ast rule diagnostic` | `BaselineDiagnostic::from_diagnostic (0.420)` | `Rule::lint_source` (`crates/ruff_linter/src/registry.rs`, 0.8613) | 7483.2 | 556.6 | `crates/ruff_linter/src/codes.rs`, `crates/ruff_linter/src/registry/rule_set.rs`, `crates/ty_python_semantic/resources/mdtest/class/super.md` |

## 4. Multi-Language Formatting Invariance Verification

| Repo | Language | Files Perturbed | Zero-Drift (`0.0`) Invariant |
|---|---|---:|---:|
| `zod` | TypeScript/TSX | 5 | **5/5** |
| `cobra` | Go | 5 | **5/5** |
| `terraform-aws-vpc` | Terraform/HCL | 5 | **5/5** |
| `traefik-helm-chart` | Helm/YAML | 5 | **5/5** |
| `fd` | Rust+TOML/MD | 5 | **5/5** |
| `httpx` | Python+TOML/MD | 3 | **3/3** |

**Overall Multi-Language Formatting Invariance Rate:** **100.0%** (28/28 real files across TypeScript, Go, Terraform, Helm/YAML, Rust, Python)

## 5. Minimal Build Regression Check: v0.5 vs v1.1 Minimal (`lang-rust` + `lang-python`)

| Repo | v0.5 Cold Query (ms) | v1.1 Minimal Cold Query (ms) | v0.5 Warm Query (ms) | v1.1 Minimal Warm Query (ms) | v0.5 Symbols | v1.1 Minimal Symbols |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 28.5 | 67.6 | 11.2 | 29.2 | 493 | 493 |
| `ripgrep` | 87.5 | 194.8 | 17.7 | 39.9 | 3821 | 3821 |
| `starship` | 68.8 | 182.9 | 15.8 | 43.7 | 2782 | 2782 |
| `httpx` | 33.7 | 85.0 | 12.0 | 30.9 | 1151 | 1151 |
| `fastapi` | 165.9 | 368.6 | 27.9 | 63.0 | 5997 | 5997 |
| `ruff` | 1087.6 | 2983.8 | 154.5 | 350.7 | 52549 | 74416 |

## 6. v1.1 Architecture Notes

1. **Zero-Overhead Modularity & Batteries-Included Default:** In v1.1.0, `default = ["all-languages"]` ships all **25 extractors across 24 grammar crates** (`73.45 MB`), while `--no-default-features --features lang-rust,lang-python` trims the release binary to **25.64 MB** with lazy per-thread parser instantiation.
2. **In-Process `llama-cpp-4` + `embeddinggemma-2` (`256d` Matryoshka):** `lattice` runs `embeddinggemma-2` natively on Metal (macOS) / CPU without an external daemon, slicing/L2-normalizing to `256` dimensions and quantizing to `i8` in `.lattice/index.db`.
3. **Helm Template Masking Without Tree-Sitter Errors:** Same-byte-length `{{ ... }}` masking allows `tree-sitter-yaml` to parse real-world Helm charts (`traefik-helm-chart`: 195 files, 1,763 symbols, 0 errors across `templates/*.yaml` and `.tpl` helpers) while resolving `Deployment/<name>`, `{{- define ... -}}` blocks, `.Values.*`, and `include` edges.
4. **Note on Multi-Format & `.pyi` Symbol Counts:** Under `default` (`all-languages`), Rust and Python repos also index `Cargo.toml`/`pyproject.toml`, `.json`, `.yaml`, `.md`, and `.sh` artifacts (for example, `ruff` indexes **87,534** symbols across **7,081** files vs **74,416** symbols in minimal `lang-rust,lang-python` mode, which also includes `.pyi` type stubs alongside `.rs`/`.py`).

---

## 7. v1.0.0 vs. v1.1.0 Engine, Retrieval & MCP Comparison

Measured via [`scripts/benchmark_v11_comparison.py`](scripts/benchmark_v11_comparison.py) on `/Users/a01milner/Documents/lattice` (archived v1.0.0 baseline: [`benchmarks/archive/BENCHMARK_REPORT_V1_0.md`](benchmarks/archive/BENCHMARK_REPORT_V1_0.md)).

### 7.1 Retrieval Quality, Latency & Footprint (15 Natural-Language Intent Queries)

| Metric | `v1.0.0` (`bge-small`, 384d) | `v1.1.0` (`embeddinggemma-2`, 256d MRL + `CodeRetrieval`) | Delta |
|---|---:|---:|---:|
| **MRR (15 queries)** | `0.9500` | `0.8889` | `-0.0611` |
| **Hit@1 / Hit@5** | `14 / 15` (`93.3%`) / `15 / 15` | `12 / 15` (`80.0%`) / `15 / 15` | `-2` / `0` |
| **Cold Query Latency / RSS** | `2,343.67 ms` / `223.44 MB` | `10,068.95 ms` / `574.98 MB` | `4.30x` / `2.57x` |
| **Cold Index Latency / RSS** | `7,426.74 ms` / `231.72 MB` | `32,559.45 ms` / `579.30 MB` | `4.38x` / `2.50x` |
| **Warm Query p50 / Mean** | `121.76 ms` / `121.40 ms` | `434.22 ms` / `435.88 ms` | `3.57x` |
| **Warm Query Peak RSS** | `15.39 MB` | `15.97 MB` | `+0.58 MB` |
| **Release Binary Size (`all-languages`)** | `70.74 MB` (`74,181,152 B`) | `73.52 MB` (`77,087,904 B`) | `+2.78 MB` (`+3.9%`) |

### 7.2 Dirty-Worktree `dirty_blob_cache` Micro-Cache & New v1.1.0 Commands

| Benchmark | `v1.0.0` | `v1.1.0` | Notes |
|---|---:|---:|---|
| **`lat trace compact_ws --json` (5 runs, 8 dirty files)** | `42.24 ms` median (`41.92 ms` repeat) | **`36.61 ms`** median (**`36.05 ms`** repeat) | **`-14.0%`** repeat latency via `dirty_blob_cache` (`PRAGMA user_version = 7`) |
| **`lat drift --json` (5 runs, 8 dirty files)** | `161.66 ms` median (`158.18 ms` repeat) | `501.68 ms` median (`502.66 ms` repeat) | Dirty behavioral symbols re-embed in-memory with `embeddinggemma-2` |
| **`lat check --min-drift 0.05 --json`** | N/A | `528.00 ms` (`risky_count: 3`) | Flags `compact_ws` + 2 unverified config/URL additions |
| **`lat query --literal "PRAGMA user_version" --json`** | N/A | `31.22 ms` (`10` results) | Single-call AST-attributed literal search |
| **`lat trace huggingface.co --json`** | N/A | `34.59 ms` (`7` callers) | `references_url` bare-host contract resolution |

### 7.3 MCP Payload Compaction (`max_tokens=2500` + Fused 1-Hop Trace)

| MCP Tool Call | `v1.0.0` (Uncapped, No 1-Hop) | `v1.1.0` (`max_tokens=2500`, `include_trace=true`) | Delta |
|---|---:|---:|---:|
| **`query_semantic_graph` (`top_k=8`, `include_source=true`)** | `26,343 B` (~`6,578` est. tok) | **`7,667 B`** (~`1,917` est. tok) | **-70.9%** payload even with 1-hop `callers` + `covering_tests` |
| **`get_semantic_drift` (`top=20`)** | `3,060 B` (~`765` est. tok, no callers/tests) | `7,255 B` (~`1,814` est. tok, with 1-hop callers/tests) | Single-turn drift + risk context under `2,500`-tok budget |
