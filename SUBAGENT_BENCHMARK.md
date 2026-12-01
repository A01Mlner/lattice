# Lattice (`lat`) v1.1.0 vs. v1.0.0 vs. `none` — 3-Arm Controlled Subagent Benchmark Report

- **Date:** 2026-12-01
- **Subagent Model:** `flash` across all 18 runs (`6` tasks × `3` arms)
- **Repository Under Test:** `/Users/a01milner/Documents/lattice` (`69` supported files, `906` symbols on dirty worktree, `3,918` edges in `v1.1.0`)
- **Archived v1.0.0 / v0.9 Baseline Reports:** [`benchmarks/archive/SUBAGENT_BENCHMARK_V1_0.md`](benchmarks/archive/SUBAGENT_BENCHMARK_V1_0.md), [`benchmarks/archive/SUBAGENT_BENCHMARK_V8.md`](benchmarks/archive/SUBAGENT_BENCHMARK_V8.md)

---

## 1. Experimental Setup & Isolation

| Arm | Binary & Model | Workspace State | Isolation Controls |
|---|---|---|---|
| **Arm A (`none`)** | No `lattice` binary | `arm-a-clean`, `arm-a-dirty` | All `SKILL.md`, `AGENTS.md`, `CLAUDE.md`, `.mcp.json`, `.cursor/`, `.vscode/` stripped & committed; `0` `lat` invocations verified across all 6 transcripts |
| **Arm B (`v1.0.0`)** | `/tmp/lattice-v100-bin` (`lattice 1.0.0`, `bge-small` Q8_0 384d, `v1.0.0` `SKILL.md`) | `arm-b-clean`, `arm-b-dirty` | Isolated `LATTICE_MODELS_DIR` (`bge-small` active); no `include_trace` fusion, `max_tokens=2500`, `lat check`, `--literal`, `references_url`, or `dirty_blob_cache` |
| **Arm C (`v1.1.0`)** | `./target/release/lattice` (`lattice 1.1.0`, `embeddinggemma-2` UD-Q4_K_XL 256d MRL + `CodeRetrieval` prefixes, `v1.1.0` `SKILL.md`) | `arm-c-clean`, `arm-c-dirty` | Isolated `LATTICE_MODELS_DIR` (`embeddinggemma-2` active); full `v1.1.0` CLI/graph features enabled |

### Deterministic 8-File Dirty-Worktree Patchset (`arm-*-dirty`)
Applied identically to `arm-a-dirty`, `arm-b-dirty`, and `arm-c-dirty`:
1. **Behavioral edit WITH covering tests:** `src/embed.rs::cosine_similarity_i8` (added empty-slice / non-finite-scale guard; 1 direct unit test + 7 hop-2 integration tests).
2. **Behavioral edit WITHOUT covering tests (`>= 5` callers):** `src/ast/common.rs::compact_ws` (added control-character filtering loop; 19+ direct callers, `0` covering tests within 3 hops).
3. **4 formatting / comment-only edits (`0.0` AST drift):** top-of-file comments in `src/cli.rs`, `src/mcp.rs`, `src/drift/query.rs`, `src/drift/status.rs`.
4. **2 config / URL edits:** `[package.metadata.bench]` (`model_url = "https://huggingface.co/unsloth/embeddinggemma-2-GGUF"`) in `Cargo.toml`, and `LATTICE_NO_LOCAL_MODEL: "1"` under `env:` in `.github/workflows/ci.yml`.

---

## 2. Aggregate 3-Arm Comparison (All 6 Tasks Combined)

| Metric | Arm A (`none`) | Arm B (`v1.0.0`) | Arm C (`v1.1.0`) | Delta (`C vs A`) | Delta (`C vs B`) |
|---|---:|---:|---:|---:|---:|
| **Accuracy Score** | `11 / 12` | **`12 / 12`** | **`12 / 12`** | **+1** | `0` |
| **Total Wall-Clock Time** | `663.0 s` | **`376.0 s`** | `469.0 s` | **-29.3%** (`1.41x` faster) | +24.7% |
| **Total Tool Calls** | `262` | **`139`** | `150` | **-42.7%** | +7.9% |
| **Standard `read_file` Calls** | `198` | `77` | **`74`** | **-62.6%** | **-3.9%** |
| **`lat` CLI Calls** | `0` | `42` | `59` | — | +40.5% |
| **Context Bytes Returned** | `860.6 KB` | **`518.1 KB`** | `586.2 KB` | **-31.9%** | +13.1% |
| **Non-Cached LLM Input Tokens** | `621,272` | **`414,786`** | `436,366` | **-29.8%** | +5.2% |
| **Total LLM Input Tokens (incl. Cache)** | `7,688,813` | **`3,267,936`** | `3,745,376` | **-51.3%** | +14.6% |
| **LLM Output Tokens** | `100,160` | **`51,339`** | `62,977` | **-37.1%** | +22.7% |

---

## 3. Per-Task Breakdown (6 Tasks × 3 Arms = 18 Runs)

### Task 1 — Semantic Concept Discovery + 1-Hop Impact (`clean`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `75.0` | `30` (`25` / `5` / `0`) | `167.4` | `98,637` | `767,684` | `9,969` | `2 / 2` |
| **Arm B (`v1.0.0`)** | **`60.0`** | **`29`** (`15` / `14` / `9`) | **`151.4`** | **`86,111`** | **`683,407`** | **`7,052`** | `2 / 2` |
| **Arm C (`v1.1.0`)** | `84.0` | `43` (`23` / `20` / `16`) | `179.6` | `98,204` | `937,416` | `11,224` | `2 / 2` |

### Task 2 — Dirty-Worktree Regression & Risk Audit (`dirty`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `80.0` | `26` (`15` / `11` / `0`) | `90.8` | `81,025` | `756,170` | `11,082` | `2 / 2` |
| **Arm B (`v1.0.0`)** | **`75.0`** | `26` (`12` / `14` / `11`) | `95.5` | `73,894` | `662,456` | **`9,603`** | `2 / 2` |
| **Arm C (`v1.1.0`)** | `80.0` | **`17`** (**`5`** / `12` / `11`) | **`70.4`** | **`66,216`** | **`495,940`** | `10,393` | `2 / 2` |

### Task 3 — Outbound URL & Cross-Boundary Contract Trace (`dirty`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `109.0` | `57` (`50` / `7` / `0`) | `175.9` | `110,690` | `1,550,988` | **`12,982`** | `2 / 2` |
| **Arm B (`v1.0.0`)** | `115.0` | `45` (`31` / `14` / `8`) | **`153.2`** | `100,606` | `1,156,029` | `15,715` | `2 / 2` |
| **Arm C (`v1.1.0`)** | **`107.0`** | **`39`** (**`23`** / `16` / `13`) | `167.1` | **`96,891`** | **`916,714`** | `15,721` | `2 / 2` |

### Task 4 — Non-AST Config & Literal String Search (`dirty`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `57.0` | `26` (`19` / `7` / `0`) | `78.2` | `63,943` | `479,947` | `9,234` | `2 / 2` |
| **Arm B (`v1.0.0`)** | **`54.0`** | **`14`** (`7` / `7` / `4`) | `56.8` | **`49,472`** | **`344,610`** | `8,590` | `2 / 2` |
| **Arm C (`v1.1.0`)** | `55.0` | **`14`** (**`5`** / `9` / `7`) | **`56.3`** | `57,755` | `435,428` | **`7,714`** | `2 / 2` |

### Task 5 — Structural Codebase Audit via SQL (`dirty`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `236.0` | `68` (`45` / `23` / `0`) | `203.6` | `165,273` | `3,093,289` | `39,081` | `1 / 2` |
| **Arm B (`v1.0.0`)** | **`30.0`** | `13` (**`5`** / `8` / `8`) | **`22.8`** | `59,858` | **`158,078`** | **`4,099`** | `2 / 2` |
| **Arm C (`v1.1.0`)** | `46.0` | **`12`** (`7` / `5` / `5`) | `27.3` | **`43,870`** | `269,049` | `5,252` | `2 / 2` |

### Task 6 — Multi-Hop Blast Radius Refactor Check (`clean`)
| Arm | Wall (s) | Tools (`read` / `cmd` / `lat`) | Context (KB) | Non-Cached In | Total Input | Output Tok | Score |
|---|---:|---|---:|---:|---:|---:|---:|
| **Arm A (`none`)** | `106.0` | `55` (`44` / `11` / `0`) | `144.8` | `101,704` | `1,040,735` | `17,812` | `2 / 2` |
| **Arm B (`v1.0.0`)** | **`42.0`** | **`12`** (**`7`** / `5` / `2`) | **`38.4`** | **`44,845`** | **`263,356`** | **`6,280`** | `2 / 2` |
| **Arm C (`v1.1.0`)** | `97.0` | `25` (`11` / `14` / `7`) | `85.5` | `73,430` | `690,829` | `12,673` | `2 / 2` |

---

## 4. Key Empirical Takeaways

1. **`lattice` (`v1.1.0`) vs. Baseline (`none`):**
   - Cut **total LLM input tokens by `-51.3%`** (`7.69M` -> `3.75M`), **non-cached input tokens by `-29.8%`** (`621K` -> `436K`), **`read_file` calls by `-62.6%`** (`198` -> `74`), **total tool calls by `-42.7%`** (`262` -> `150`), and **wall-clock time by `-29.3%`** (`663 s` -> `469 s`, **`1.41x` faster**), while improving accuracy from `11/12` to **`12/12`** (Arm A's ad-hoc script undercounted Markdown/JSON symbols on Task 5: `871` vs. `906` exact).
2. **Where `v1.1.0` Shines vs. `v1.0.0`:**
   - **Dirty-Worktree Audit (Task 2):** `v1.1.0` cut `read_file` calls by **`-58.3%`** (`12` -> `5`), context bytes by **`-26.3%`** (`95.5 KB` -> `70.4 KB`), and total input tokens by **`-25.1%`** (`662K` -> `496K`).
   - **Outbound URL & Contract Trace (Task 3):** `v1.1.0` cut `read_file` calls by **`-25.8%`** (`31` -> `23`) and total input tokens by **`-20.7%`** (`1.16M` -> `917K`).
   - **SQL Codebase Audit (Task 5):** `v1.1.0` used the fewest non-cached input tokens (`43,870`, **`-26.7%`** vs `v1.0.0`, **`-73.5%`** vs `none`) and fewest total tools (`12` vs `68` in `none`).
3. **Why `v1.0.0` (`bge-small`) Was Faster in Aggregate Wall-Clock (`376 s` vs `469 s`):**
   - `bge-small` (384d) has `3.6x` lower warm query latency (`121.8 ms` vs `434.2 ms` for `embeddinggemma-2` 256d) and `3.1x` lower warm drift latency (`161.7 ms` vs `501.7 ms`).
   - In CLI mode, the Arm C subagent also ran more `lat` verification calls on Tasks 1 and 6 (`16` vs `9` on T1; `7` vs `2` on T6), whereas `v1.1.0`'s `max_tokens=2500` compaction and fused 1-hop `include_trace` deliver their largest payload savings in **MCP mode** (`-70.9%` bytes on `query_semantic_graph`, see [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md)).
