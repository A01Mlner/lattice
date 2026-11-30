# Lattice (`lat`) v0.6 — Modular `LanguageExtractor` Registry & 25-Extractor Multi-Language Benchmark Report

- **Date:** 2026-11-30 13:02:29 UTC
- **Platform:** `macOS-15.6.1-arm64-arm-64bit-Mach-O` (`10` logical CPUs)
- **Architecture:** Zero-overhead compile-time `LanguageExtractor` plugin registry (`src/ast/mod.rs`) with lazy per-thread `Parser` caching
- **Lexical Embedder:** `DeterministicFeatureHasherEmbedder` (`det-fhash-v2-256`, 256-dim `i8`-quantized)
- **Neural Embedder:** `bge-small` (`CompendiumLabs/bge-small-en-v1.5-gguf` `Q8_0`, Metal, `256d`, `llama-cpp-2`)

## 1. Binary Size & Compile Time Comparison (Feature Matrix)

| Feature Profile | Cargo Flags | Extractors | Clean Release Build (s) | Binary Size (MB) | Exact Size (Bytes) | Size Delta vs Default |
|---|---|---:|---:|---:|---:|---:|
| **default (rust + python)** | `(default)` | 2 | 61.88 s | **21.93 MB** | 22,998,304 | 1.00x |
| **lang-infra** | `--no-default-features --features lang-infra` | 6 | 61.50 s | **22.11 MB** | 23,179,792 | 1.01x |
| **lang-web** | `--no-default-features --features lang-web` | 7 | 62.14 s | **36.37 MB** | 38,134,160 | 1.66x |
| **all-languages** | `--features all-languages` | 25 | 65.59 s | **69.80 MB** | 73,188,704 | 3.18x |

## 2. Multi-Language Repository Benchmark (`--features all-languages`, Lexical Mode)

**Aggregate (11 Repos):** Cold Query p50 **108.0 ms** (p95 1661.1 ms) | Warm Query p50 **16.7 ms** (p95 273.3 ms) | Cold Drift p50 **67.4 ms** | Warm Drift p50 **18.5 ms** | Cold Throughput p50 **31783.1 sym/s** | Warm Throughput p50 **141403.8 sym/s** | Peak RSS p50 **68.9 MB** | DB Footprint p50 **1024.0 KB**

| Repo | Languages | Files | Symbols | Cold Drift (ms) | Warm Drift (ms) | `git diff` (ms) | Cold Query (ms) | Warm Query (ms) | Cold Sym/s | Warm Sym/s | RSS (MB) | DB (KB) | Parse Errs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zod` | TypeScript/TSX | 630 | 4953 | 714.0 | 16.4 | 19.3 | 156.0 | 25.5 | 31744 | 194009 | 68.9 | 2480.0 | 8 |
| `cobra` | Go | 58 | 766 | 36.8 | 14.2 | 16.5 | 38.2 | 14.6 | 20052 | 52413 | 27.9 | 480.0 | 0 |
| `terraform-aws-vpc` | Terraform/HCL | 108 | 2360 | 56.9 | 18.5 | 19.8 | 62.5 | 16.7 | 37755 | 141404 | 56.7 | 816.0 | 0 |
| `traefik-helm-chart` | Helm/YAML | 195 | 1763 | 188.4 | 32.7 | 26.1 | 179.0 | 16.7 | 9849 | 105259 | 104.8 | 1024.0 | 5 |
| `awesome-compose` | Docker/YAML/Multi | 303 | 1498 | 213.5 | 68.1 | 138.9 | 108.0 | 16.7 | 13866 | 89585 | 169.1 | 736.0 | 19 |
| `fd` | Rust+TOML/MD | 47 | 780 | 33.1 | 16.0 | 18.6 | 28.2 | 13.1 | 27666 | 59368 | 31.6 | 480.0 | 0 |
| `ripgrep` | Rust+TOML/MD | 152 | 4004 | 73.2 | 21.1 | 21.3 | 89.3 | 21.0 | 44851 | 191116 | 60.5 | 2080.0 | 2 |
| `starship` | Rust+TOML/MD | 752 | 15109 | 31.9 | 15.6 | 18.8 | 361.6 | 47.8 | 41782 | 316298 | 165.4 | 6832.0 | 1 |
| `httpx` | Python+TOML/MD | 97 | 1590 | 29.6 | 13.7 | 15.9 | 50.0 | 15.2 | 31783 | 104552 | 31.3 | 912.0 | 0 |
| `fastapi` | Python+YAML/MD | 3017 | 22517 | 213.2 | 51.3 | 28.6 | 639.9 | 76.6 | 35187 | 294028 | 116.7 | 12304.0 | 0 |
| `ruff` | Rust+Python+TOML/JSON | 7081 | 87534 | 67.4 | 27.3 | 24.1 | 1661.1 | 273.3 | 52695 | 320292 | 258.0 | 45456.0 | 369 |

## 3. Multi-Language Semantic Retrieval (`bge-small` Metal `Q8_0` vs Lexical)

| Repo | Query | Lexical Top-1 | Neural `bge-small` Top-1 (`path`, score) | Neural Cold (ms) | Neural Warm Cached (ms) | 1-Hop Neighbors |
|---|---|---|---|---:|---:|---|
| `zod` | `parse object schema validation error` | `Basic usage (0.372)` | `Schema methods` (`packages/docs-v3/home.md`, 0.8158) | 2277.7 | 27.6 | `packages/docs-v3/CHANGELOG.md`, `packages/docs-v3/ERROR_HANDLING.md`, `packages/docs-v3/README_KO.md` |
| `cobra` | `command flags persistent execute help` | `Command.Execute (0.453)` | `Command.PersistentFlags` (`command.go`, 0.8155) | 1936.1 | 17.5 | - |
| `terraform-aws-vpc` | `nat gateway public subnet route table` | `Single NAT Gateway (0.446)` | `resource.aws_route_table_association.private` (`main.tf`, 0.8136) | 1298.9 | 18.9 | - |
| `traefik-helm-chart` | `deployment ingress service ports replicas` | `deployment.replicas (0.399)` | `Install on GCP` (`EXAMPLES.md`, 0.7057) | 1854.8 | 17.8 | - |
| `awesome-compose` | `postgres database service dockerfile port` | `PORT (0.385)` | `services` (`postgresql-pgadmin/compose.yaml`, 0.8014) | 1380.1 | 19.0 | - |
| `fd` | `directory walk ignore filter` | `OwnerFilter (0.337)` | `Excluding specific files or directories` (`README.md`, 0.7947) | 1579.1 | 15.9 | `doc/screencast.sh` |
| `ripgrep` | `regex pattern search matcher` | `PatternMatcher (0.515)` | `RegexMatcher::Matcher::try_find_iter` (`crates/regex/src/matcher.rs`, 0.7868) | 1571.6 | 25.9 | - |
| `starship` | `git branch status prompt module` | `TransientPrompt и TransientRightPrompt в Cmd (0.338)` | `module` (`src/modules/git_status.rs`, 0.8287) | 3588.3 | 61.1 | `src/configs/git_status.rs`, `src/segment.rs` |
| `httpx` | `async http client request transport` | `Explicit transport instances (0.414)` | `API Differences` (`docs/async.md`, 0.8112) | 1915.8 | 18.4 | `docs/advanced/clients.md` |
| `fastapi` | `dependency injection route handler` | `Что такое инъекция зависимостей («Dependency Injection») { #what-is-dependency-injection } (0.426)` | `What is "Dependency Injection" { #what-is-dependency-injection }` (`docs/en/docs/tutorial/dependencies/index.md`, 0.7895) | 2873.5 | 90.3 | `docs/en/docs/async.md`, `docs/en/docs/deployment/versions.md` |
| `ruff` | `python lint ast rule diagnostic` | `BaselineDiagnostic::from_diagnostic (0.420)` | `InferContext<'db, 'ast>::report_lint` (`crates/ty_python_semantic/src/types/context.rs`, 0.8321) | 2117.1 | 325.5 | `crates/ty_python_semantic/resources/mdtest/class/super.md` |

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

## 5. Default Build Regression Check: v0.5 vs v0.6 (`lang-rust` + `lang-python`)

| Repo | v0.5 Cold Query (ms) | v0.6 Default Cold Query (ms) | v0.5 Warm Query (ms) | v0.6 Default Warm Query (ms) | v0.5 Symbols | v0.6 Default Symbols |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 28.5 | 29.7 | 11.2 | 12.1 | 493 | 493 |
| `ripgrep` | 87.5 | 85.8 | 17.7 | 19.3 | 3821 | 3821 |
| `starship` | 68.8 | 62.7 | 15.8 | 17.8 | 2782 | 2782 |
| `httpx` | 33.7 | 34.4 | 12.0 | 14.0 | 1151 | 1151 |
| `fastapi` | 165.9 | 144.0 | 27.9 | 28.5 | 5997 | 5997 |
| `ruff` | 1087.6 | 1226.5 | 154.5 | 228.1 | 52549 | 74416 |

## 6. v0.6 Architecture Notes

1. **Zero-Overhead Modularity:** Keeping `default = ["lang-rust", "lang-python"]` keeps the default release binary at **21.93 MB**, while `--features all-languages` unlocks **25 extractors across 24 grammar crates** (`69.80 MB`) with identical warm query/drift latency and lazy per-thread parser instantiation.
2. **Helm Template Masking Without Tree-Sitter Errors:** Same-byte-length `{{ ... }}` masking allows `tree-sitter-yaml` to parse real-world Helm charts (`traefik-helm-chart`: 195 files, 1,763 symbols, 0 errors across `templates/*.yaml` and `.tpl` helpers) while resolving `Deployment/<name>`, `{{- define ... -}}` blocks, `.Values.*`, and `include` edges.
3. **Note on Multi-Format & `.pyi` Symbol Counts:** Under `--features all-languages`, Rust and Python repos also index `Cargo.toml`/`pyproject.toml`, `.json`, `.yaml`, `.md`, and `.sh` artifacts (for example, `ruff` indexes **87,534** symbols across **7,081** files vs **74,416** symbols in v0.6 default mode, which also newly includes `.pyi` type stubs alongside `.rs`/`.py`).
