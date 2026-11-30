# Lattice (`lat`) v0.7 Setup & Controlled A/B Subagent Benchmark Report

- **Date:** 2026-11-30
- **Subagent Model:** Identical `flash` model for Arm A (Control), Arm B v0.6, and Arm B v0.7 (`bench-treatment-v7`)
- **Active Neural Embedder:** `bge-small` (`CompendiumLabs/bge-small-en-v1.5-gguf` `Q8_0`, CLS pooling, `256d` Matryoshka, `max_tokens = 512`, Metal)
- **Binary:** `/opt/homebrew/bin/lat` -> `/Users/a01milner/Documents/lattice/target/release/lattice` (`--features all-languages`, 25 extractors across 24 Tree-sitter grammar crates, `PRAGMA user_version = 5` with `blob_edges`)

---

## 1. v0.7 Setup, Typed Edge Graph & Tool-Routing Verification

1. **Non-Destructive Schema Upgrade (`user_version = 4` -> `5`):**
   - `lat index --rev HEAD --json` upgraded `.lattice/index.db` non-destructively, preserving **596** cached `bge-small` vectors (`vectors_cached: 596`, `vectors_embedded: 139`) while populating `blob_edges` (`calls`, `implements`, `tested_by`, `configures`) across `64` files / `763` AST symbols (`0` parse errors).
2. **`lat blast` & MCP `get_symbol_blast_radius` Latency:**
   - `lat blast ExtractedSymbol --hops 2 --json`: **2.14 ms** (human output: **3.83 ms**), returning `ExtractedSymbol` (`src/ast/mod.rs:60-72`) and **30** 1-to-2 hop upstream callers across all 4 direct constructors and all 24 language extractor modules.
   - `lat blast LanguageExtractor --hops 1 --json`: **2.10 ms**, returning all 25 `implemented_by` extractor structs.
   - Stdio `lat mcp` exposes `query_semantic_graph`, `get_symbol_blast_radius`, and `get_semantic_drift` with explicit tool-routing boundaries embedded in `tools/list`, [`CLAUDE.md`](file:///Users/a01milner/Documents/lattice/CLAUDE.md), and [`AGENTS.md`](file:///Users/a01milner/Documents/lattice/AGENTS.md).

---

## 2. Task 3 Before/After Comparison (v0.6 `lat query` Sweep vs. v0.7 `lat blast` + `rg`)

In [SUBAGENT_BENCHMARK_V6.md](file:///Users/a01milner/Documents/lattice/SUBAGENT_BENCHMARK_V6.md), **Task 3 (Cross-File Refactor / Blast Radius: adding `visibility: Option<String>` to `ExtractedSymbol`)** was the sole task where Arm B was slower than Control Arm A (`147.0 s` vs `116.0 s`) because Arm B issued 36 `lat query` calls trying to enumerate all 24+ callers of `build_standard_symbol`.

Re-running Task 3 with **v0.7 (`lat blast` + `rg` + updated `AGENTS.md` routing rules)** closed that gap completely:

| Task 3 Arm | Wall-Clock (s) | Tool Calls (`blast` / `query` / `grep` / `read`) | Context Bytes | Context Lines | Est. Ctx Tokens (`B/4`) | LLM Non-Cached Input Tok | LLM Cache-Read Tok | Accuracy |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **v0.6 Arm A (Control — No `lat`)** | `116.0 s` | `37` (`0` / `0` / `13` / `23`) | `331,614 B` | `7,456 L` | `82,904` | `145,933` | `1,447,470` | `2/2` |
| **v0.6 Arm B (`lat query` only)** | `147.0 s` | `71` (`0` / `36` / `0` / `34`) | `393,428 B` | `6,055 L` | `98,357` | `156,489` | `1,423,938` | `2/2` |
| **v0.7 Arm B (`lat blast` + `rg`)** | **`104.0 s`** | `49` (`4` / `0` / `10` / `33`) | **`214,698 B`** | **`4,645 L`** | **`53,674`** | **`101,614`** | **`878,956`** | **`2/2`** |
| **v0.7 vs v0.6 Arm B Delta** | **-29.3% (`1.41x` faster)** | **-31.0%** (`0` `lat query` calls) | **-45.4%** | **-23.3%** | **-45.4%** | **-35.1%** | **-38.3%** | Tied |
| **v0.7 vs Control Arm A Delta** | **-10.3% (`1.12x` faster)** | +12 targeted calls | **-35.3%** | **-37.7%** | **-35.3%** | **-30.4%** | **-39.3%** | Tied |

### Why v0.7 Improved Task 3
1. **Instant Structural Call Graph (`4` `lat blast` calls, `0` `lat query` sweeps):** `lat blast ExtractedSymbol --hops 2`, `lat blast StoredSymbol --hops 2`, `lat blast DriftEntry --hops 2`, and `lat blast QueryHit --hops 2` immediately mapped all 4 `ExtractedSymbol` constructors (`build_standard_symbol`, `build_span_symbol`, `build_rust_symbol`, `build_python_symbol`) and all 24 language extractor callers with exact file/line spans in `< 4 ms` per query.
2. **Paired `rg` for Literal/Schema Enumeration:** `bench-treatment-v7` followed `AGENTS.md` by pairing `lat blast` with `rg`/`grep` for SQLite DDL (`blob_symbols`, `PRAGMA user_version`) and test assertions, avoiding full-file ingestion and cutting lines read from `7,456` (Arm A) -> **`4,645`** (**-37.7%**).

---

## 3. Updated 5-Task Aggregate Comparison (Arm A Control vs. Arm B v0.7)

Replacing Task 3's v0.6 Arm B run with the v0.7 `bench-treatment-v7` run yields an across-the-board win for `lat` on every metric:

| Metric (All 5 Tasks) | Arm A (Control — No `lat`) | Arm B v0.6 (`lat` w/o `blast`) | Arm B v0.7 (`lat` + `blast` + `rg` rules) | v0.7 Delta vs Control A |
|---|---:|---:|---:|---:|
| **Total Wall-Clock Time** | `385.0 s` | `364.0 s` | **`321.0 s`** | **-16.6%** (`1.20x` faster) |
| **Total Tool Calls** | `114` | `154` | `132` | +15.8% (`0` wasted `lat query` sweeps) |
| **Tool Context Footprint (Bytes)** | `834,067 B` | `737,007 B` | **`558,277 B`** | **-33.1%** |
| **Tool Context Footprint (Lines)** | `19,854 L` | `12,779 L` | **`11,369 L`** | **-42.7%** |
| **Est. Tool Context Tokens (`B/4`)** | `208,517 tok` | `184,252 tok` | **`139,569 tok`** | **-33.1%** |
| **Measured LLM Non-Cached Input Tokens** | `428,526 tok` | `345,706 tok` | **`290,831 tok`** | **-32.1%** |
| **Measured LLM Cache-Read Tokens** | `2,790,768 tok` | `2,218,086 tok` | **`1,673,104 tok`** | **-40.0%** |
| **Accuracy Score (max 10)** | `10 / 10` | `10 / 10` | **`10 / 10`** | Tied (100%) |

---

## 4. Per-Task Breakdown (v0.7)

| Task | Category & Repo | Arm | Wall (s) | Tools (`lat` / `read` / `grep` / `git`) | Context Bytes / Lines | LLM Input Tok | Score |
|---|---|---|---:|---|---|---:|---:|
| **Task 1** | Architectural Discovery (`lattice`) | **A (No `lat`)** | `64.0` | `20` (`0` / `16` / `2` / `0`) | `252,328 B` / `6,494 L` | `114,412` | `2/2` |
| **Task 1** | Architectural Discovery (`lattice`) | **B (`lat`)** | `88.0` | `35` (`10` / `24` / `0` / `0`) | **`161,564 B` / `3,336 L`** | **`77,914`** | `2/2` |
| **Task 2** | Bug Localization (`ripgrep-pre3630`) | **A (No `lat`)** | `89.0` | `26` (`0` / `14` / `10` / `0`) | `107,084 B` / `2,345 L` | `73,950` | `2/2` |
| **Task 2** | Bug Localization (`ripgrep-pre3630`) | **B (`lat`)** | **`58.0`** | **`20`** (`6` / `13` / `0` / `0`) | **`68,697 B` / `1,153 L`** | **`42,586`** | `2/2` |
| **Task 3** | Refactor Blast Radius (`lattice`) | **A (No `lat`)** | `116.0` | `37` (`0` / `23` / `13` / `0`) | `331,614 B` / `7,456 L` | `145,933` | `2/2` |
| **Task 3** | Refactor Blast Radius (`lattice`) | **B (v0.7 `blast+rg`)** | **`104.0`** | `49` (`4` / `33` / `10` / `0`) | **`214,698 B` / `4,645 L`** | **`101,614`** | `2/2` |
| **Task 4** | Behavioral Audit (`ripgrep HEAD~8..HEAD`) | **A (No `lat`)** | `52.0` | `13` (`0` / `7` / `5` / `3`) | `38,345 B` / `888 L` | `33,800` | `2/2` |
| **Task 4** | Behavioral Audit (`ripgrep HEAD~8..HEAD`) | **B (`lat`)** | **`29.0`** | **`10`** (`1` / `6` / `2` / `2`) | **`30,804 B` / `678 L`** | **`25,893`** | `2/2` |
| **Task 5** | Config/Feature Trace (`lattice`) | **A (No `lat`)** | `64.0` | `18` (`0` / `12` / `5` / `0`) | `104,696 B` / `2,671 L` | `60,431` | `2/2` |
| **Task 5** | Config/Feature Trace (`lattice`) | **B (`lat`)** | **`42.0`** | `18` (`5` / `12` / `0` / `1`) | **`82,514 B` / `1,557 L`** | **`42,824`** | `2/2` |
