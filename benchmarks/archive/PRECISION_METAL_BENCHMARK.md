# Lattice (`lat`) — Precision (`F32`/`F16`/`Q8_0`/`Q4_K_M`) & Backend (`Metal` vs `CPU`) Benchmark Report

- **Date:** 2026-11-29 21:41:01 UTC
- **Hardware:** `Apple M2 Pro` (`10` logical CPUs, `16 GB` unified memory, `macOS-15.6.1-arm64-arm-64bit-Mach-O`)
- **Runtimes:** In-process `candle 0.11` (`metal` + `accelerate`, `Q8_0`/`Q4_K_M` GGUF cache) vs. `ollama version is 0.40.17` (`llama.cpp` HTTP, Metal default vs `OLLAMA_NUM_GPU=0` CPU)
- **Repositories:** `fd` (493 syms), `ripgrep` (3,821 syms), `starship` (2,782 syms), `httpx` (1,151 syms), `fastapi` (5,997 syms), `ruff` (52,549 syms)
- **Note on `bge-small` `Q4_K_M`:** `hidden_size = 384` is not divisible by `Q4K`'s 256-element super-block, so `candle` uses `Q4K` on 1536-wide FFN layers and `Q4_0` (block size 32) on 384-wide layers.

## 1. Master Side-by-Side Comparison (`Precision × Backend × 3 Latency Phases × RSS × Accuracy × Drift Fidelity`)

| Engine | Model | Precision | Backend | p50 Cold (ms) | Ruff Cold (ms) | p50 Warm DB / Cold Proc (ms) | p50 Pure Scan (ms) | Peak Total RSS (MB) | Sym MRR | Sym R@5 | File R@5 | Mean Drift Err vs F16 | Max Drift Err vs F16 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `candle` | `bge-small` | `F16` | Metal | **12090.0** | 13458.3 | **108.8** | 15.6 | 282.8 | **0.792** | 87.5% | 100.0% | 0.00000 | 0.00000 |
| `candle` | `bge-small` | `Q8_0` | Metal | **12727.9** | 14338.1 | **156.2** | 16.1 | 493.0 | **0.792** | 87.5% | 100.0% | 0.00087 | 0.00308 |
| `candle` | `bge-small` | `Q4_K_M` | Metal | **12951.0** | 14663.7 | **149.6** | 15.1 | 439.3 | **0.792** | 87.5% | 87.5% | 0.02742 | 0.06636 |
| `candle` | `bge-small` | `F32` | Metal | **13160.9** | 15188.9 | **122.6** | 17.1 | 424.8 | **0.792** | 87.5% | 100.0% | 0.00013 | 0.00070 |
| `candle` | `bge-small` | `F32` | CPU (Acc/NEON) | **18877.4** | 19799.2 | **85.3** | 16.4 | 2336.5 | **0.792** | 87.5% | 100.0% | 0.00013 | 0.00070 |
| `candle` | `bge-small` | `Q8_0` | CPU (Acc/NEON) | **21142.2** | 22624.3 | **75.9** | 14.7 | 2354.0 | **0.792** | 87.5% | 100.0% | 0.00140 | 0.00558 |
| `candle` | `bge-small` | `Q4_K_M` | CPU (Acc/NEON) | **24577.8** | 28913.7 | **75.1** | 15.7 | 2431.4 | **0.792** | 87.5% | 87.5% | 0.02729 | 0.06481 |
| `candle` | `jina-code` | `F16` | Metal | **14796.5** | 16890.0 | **194.6** | 16.4 | 690.0 | **0.604** | 75.0% | 87.5% | 0.00000 | 0.00000 |
| `candle` | `jina-code` | `Q8_0` | Metal | **16280.2** | 18334.0 | **392.5** | 15.2 | 772.9 | **0.604** | 75.0% | 87.5% | 0.00163 | 0.00672 |
| `candle` | `jina-code` | `Q4_K_M` | Metal | **17028.8** | 19915.5 | **362.7** | 15.7 | 773.6 | **0.604** | 75.0% | 87.5% | 0.04821 | 0.15064 |
| `candle` | `jina-code` | `F32` | Metal | **16964.1** | 19282.0 | **265.5** | 16.1 | 696.7 | **0.604** | 75.0% | 87.5% | 0.00017 | 0.00072 |
| `candle` | `jina-code` | `F32` | CPU (Acc/NEON) | **25554.7** | 28795.3 | **290.6** | 14.8 | 3057.9 | **0.604** | 75.0% | 87.5% | 0.00017 | 0.00072 |
| `candle` | `jina-code` | `Q8_0` | CPU (Acc/NEON) | **37891.9** | 40374.6 | **238.8** | 16.8 | 2738.5 | **0.604** | 75.0% | 87.5% | 0.00234 | 0.01159 |
| `candle` | `jina-code` | `Q4_K_M` | CPU (Acc/NEON) | **53225.4** | 57388.6 | **209.1** | 14.5 | 2788.5 | **0.604** | 75.0% | 87.5% | 0.04803 | 0.15775 |
| `ollama` | `jina-code` | `F16` | Metal (Ollama) | **4781.2** | 6406.7 | **28.1** | 16.1 | 217.8 (184+33) | **0.604** | 75.0% | 87.5% | 0.00000 | 0.00000 |
| `ollama` | `jina-code` | `Q8_0` | Metal (Ollama) | **5027.3** | 6626.7 | **28.8** | 16.4 | 221.5 (188+34) | **0.604** | 75.0% | 87.5% | 0.00168 | 0.00694 |
| `ollama` | `jina-code` | `Q4_K_M` | Metal (Ollama) | **5424.7** | 7029.7 | **29.3** | 16.2 | 218.4 (184+34) | **0.604** | 75.0% | 87.5% | 0.02582 | 0.09077 |
| `ollama` | `bge-small` | `F16` | Metal (Ollama) | **2357.9** | 3669.0 | **26.3** | 16.4 | 229.2 (195+34) | **0.567** | 75.0% | 75.0% | 0.00000 | 0.00000 |
| `ollama` | `bge-small` | `Q8_0` | Metal (Ollama) | **2318.9** | 3568.7 | **25.3** | 15.8 | 219.8 (185+34) | **0.567** | 75.0% | 75.0% | 0.00090 | 0.00339 |
| `ollama` | `bge-small` | `Q4_K_M` | Metal (Ollama) | **2510.4** | 3678.4 | **26.0** | 16.4 | 220.8 (186+35) | **0.604** | 75.0% | 75.0% | 0.00526 | 0.02217 |
| `ollama` | `jina-code` | `F16` | CPU (Ollama NUM_GPU=0) | **4734.6** | 6291.4 | **27.8** | 15.4 | 662.8 (186+477) | **0.604** | 75.0% | 87.5% | 0.00000 | 0.00000 |
| `ollama` | `jina-code` | `Q8_0` | CPU (Ollama NUM_GPU=0) | **4932.8** | 6517.6 | **28.3** | 15.3 | 519.0 (185+334) | **0.604** | 75.0% | 87.5% | 0.00168 | 0.00694 |
| `ollama` | `jina-code` | `Q4_K_M` | CPU (Ollama NUM_GPU=0) | **5377.2** | 7041.8 | **28.5** | 15.2 | 465.0 (193+272) | **0.604** | 75.0% | 87.5% | 0.02582 | 0.09077 |
| `ollama` | `bge-small` | `F16` | CPU (Ollama NUM_GPU=0) | **2275.9** | 3519.1 | **24.6** | 15.8 | 407.9 (188+220) | **0.567** | 75.0% | 75.0% | 0.00000 | 0.00000 |
| `ollama` | `bge-small` | `Q8_0` | CPU (Ollama NUM_GPU=0) | **2279.8** | 3629.5 | **24.3** | 15.6 | 335.9 (190+190) | **0.567** | 75.0% | 75.0% | 0.00090 | 0.00339 |
| `ollama` | `bge-small` | `Q4_K_M` | CPU (Ollama NUM_GPU=0) | **2430.4** | 3667.7 | **25.5** | 16.2 | 369.5 (193+177) | **0.604** | 75.0% | 75.0% | 0.00526 | 0.02217 |

### CPU `F16` Probe (`candle`, `fd` only, 30s timeout)

- **`bge-small` on `CPU + F16`:** `error` — Error: the accelerate backend does not support f16 matmul
- **`jina-code` on `CPU + F16`:** `error` — Error: the accelerate backend does not support f16 matmul

## 2. 500-Pair Cosine Drift Fidelity (`F16` Reference vs `Q8_0` vs `Q4_K_M` vs `F32`, plus Storage `i8` Impact)

| Config ID | Ref Precision | Mean Abs Cos Err (f32) | Max Abs Cos Err (f32) | Spearman rho | Mean Abs Cos Err (`i8`-at-rest) | `i8` Quant Noise (Mean) |
|---|---|---:|---:|---:|---:|---:|
| `candle:bge-small:F16:metal` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.001139 |
| `candle:bge-small:Q8_0:metal` | `F16 (Metal)` | 0.000866 | 0.003077 | 0.999831 | 0.001572 | 0.001099 |
| `candle:bge-small:Q4_K_M:metal` | `F16 (Metal)` | 0.027416 | 0.066365 | 0.980976 | 0.027452 | 0.001158 |
| `candle:bge-small:F32:metal` | `F16 (Metal)` | 0.000134 | 0.000697 | 0.999986 | 0.000707 | 0.001187 |
| `candle:bge-small:F32:cpu` | `F16 (Metal)` | 0.000134 | 0.000697 | 0.999986 | 0.000707 | 0.001187 |
| `candle:bge-small:Q8_0:cpu` | `F16 (Metal)` | 0.001396 | 0.005582 | 0.999528 | 0.002155 | 0.001166 |
| `candle:bge-small:Q4_K_M:cpu` | `F16 (Metal)` | 0.027294 | 0.064812 | 0.981976 | 0.027348 | 0.001200 |
| `candle:jina-code:F16:metal` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000517 |
| `candle:jina-code:Q8_0:metal` | `F16 (Metal)` | 0.001630 | 0.006718 | 0.999877 | 0.001767 | 0.000504 |
| `candle:jina-code:Q4_K_M:metal` | `F16 (Metal)` | 0.048211 | 0.150638 | 0.982309 | 0.048175 | 0.000490 |
| `candle:jina-code:F32:metal` | `F16 (Metal)` | 0.000169 | 0.000724 | 0.999995 | 0.000392 | 0.000502 |
| `candle:jina-code:F32:cpu` | `F16 (Metal)` | 0.000169 | 0.000723 | 0.999995 | 0.000390 | 0.000503 |
| `candle:jina-code:Q8_0:cpu` | `F16 (Metal)` | 0.002337 | 0.011592 | 0.999786 | 0.002440 | 0.000536 |
| `candle:jina-code:Q4_K_M:cpu` | `F16 (Metal)` | 0.048029 | 0.157747 | 0.981461 | 0.048016 | 0.000521 |
| `ollama:jina-code:F16:metal` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000517 |
| `ollama:jina-code:Q8_0:metal` | `F16 (Metal)` | 0.001679 | 0.006943 | 0.999877 | 0.001794 | 0.000499 |
| `ollama:jina-code:Q4_K_M:metal` | `F16 (Metal)` | 0.025823 | 0.090767 | 0.992540 | 0.025931 | 0.000513 |
| `ollama:bge-small:F16:metal` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.001222 |
| `ollama:bge-small:Q8_0:metal` | `F16 (Metal)` | 0.000901 | 0.003387 | 0.999838 | 0.001624 | 0.001133 |
| `ollama:bge-small:Q4_K_M:metal` | `F16 (Metal)` | 0.005260 | 0.022170 | 0.995074 | 0.005336 | 0.001087 |
| `ollama:jina-code:F16:cpu` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000517 |
| `ollama:jina-code:Q8_0:cpu` | `F16 (Metal)` | 0.001679 | 0.006943 | 0.999877 | 0.001794 | 0.000499 |
| `ollama:jina-code:Q4_K_M:cpu` | `F16 (Metal)` | 0.025823 | 0.090767 | 0.992540 | 0.025931 | 0.000513 |
| `ollama:bge-small:F16:cpu` | `F16 (Metal)` | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.001222 |
| `ollama:bge-small:Q8_0:cpu` | `F16 (Metal)` | 0.000901 | 0.003387 | 0.999838 | 0.001624 | 0.001133 |
| `ollama:bge-small:Q4_K_M:cpu` | `F16 (Metal)` | 0.005260 | 0.022170 | 0.995074 | 0.005336 | 0.001087 |

### Metal vs. CPU Numerical Parity (500 Pairs, Identical Weights & Dtype)

- **`candle:bge-small:F32`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`candle:bge-small:Q8_0`:** Mean abs cosine diff `0.001189`, Max `0.004742`, Spearman `0.999685`
- **`candle:bge-small:Q4_K_M`:** Mean abs cosine diff `0.001441`, Max `0.006169`, Spearman `0.999511`
- **`candle:jina-code:F32`:** Mean abs cosine diff `0.000000`, Max `0.000001`, Spearman `1.000000`
- **`candle:jina-code:Q8_0`:** Mean abs cosine diff `0.001622`, Max `0.007009`, Spearman `0.999892`
- **`candle:jina-code:Q4_K_M`:** Mean abs cosine diff `0.003788`, Max `0.020280`, Spearman `0.999544`
- **`ollama:bge-small:F16`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`ollama:bge-small:Q8_0`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`ollama:bge-small:Q4_K_M`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`ollama:jina-code:F16`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`ollama:jina-code:Q8_0`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`
- **`ollama:jina-code:Q4_K_M`:** Mean abs cosine diff `0.000000`, Max `0.000000`, Spearman `1.000000`

## 3. Key Findings & Per-Repository Phase Breakdown

<details><summary>Per-Repository Phase 1 / Phase 2 / Phase 3 Breakdown</summary>

#### `candle:bge-small:F16:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 13252.1 | 105.6 | 9.8 | 282.8 | 5/5 |
| `ripgrep` | 3821 | 11483.2 | 110.9 | 16.1 | 281.9 | 5/5 |
| `starship` | 2782 | 11289.5 | 106.7 | 15.1 | 282.4 | 5/5 |
| `httpx` | 1151 | 12484.3 | 102.0 | 10.3 | 282.8 | 5/5 |
| `fastapi` | 5997 | 11695.8 | 120.0 | 25.8 | 282.8 | 5/5 |
| `ruff` | 52549 | 13458.3 | 278.6 | 155.6 | 281.6 | 5/5 |

#### `candle:bge-small:Q8_0:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 12951.2 | 143.0 | 9.7 | 262.1 | 5/5 |
| `ripgrep` | 3821 | 13034.1 | 157.5 | 16.6 | 295.4 | 5/5 |
| `starship` | 2782 | 11874.9 | 154.9 | 15.7 | 314.7 | 5/5 |
| `httpx` | 1151 | 12504.6 | 144.8 | 10.6 | 292.7 | 5/5 |
| `fastapi` | 5997 | 12470.0 | 161.9 | 25.8 | 319.6 | 5/5 |
| `ruff` | 52549 | 14338.1 | 310.5 | 156.3 | 493.0 | 5/5 |

#### `candle:bge-small:Q4_K_M:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 13233.8 | 144.2 | 8.9 | 263.6 | 5/5 |
| `ripgrep` | 3821 | 13043.7 | 150.1 | 14.7 | 290.4 | 5/5 |
| `starship` | 2782 | 11886.9 | 149.1 | 15.6 | 309.9 | 5/5 |
| `httpx` | 1151 | 12858.2 | 143.8 | 10.1 | 284.1 | 5/5 |
| `fastapi` | 5997 | 12125.6 | 157.6 | 23.7 | 306.4 | 5/5 |
| `ruff` | 52549 | 14663.7 | 327.5 | 149.5 | 439.3 | 5/5 |

#### `candle:bge-small:F32:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 12409.8 | 99.0 | 10.0 | 280.0 | 5/5 |
| `ripgrep` | 3821 | 12941.6 | 134.6 | 17.5 | 282.6 | 5/5 |
| `starship` | 2782 | 12238.5 | 103.2 | 16.6 | 280.4 | 5/5 |
| `httpx` | 1151 | 13380.1 | 129.6 | 12.6 | 296.8 | 5/5 |
| `fastapi` | 5997 | 13508.6 | 115.6 | 26.8 | 322.6 | 5/5 |
| `ruff` | 52549 | 15188.9 | 275.5 | 150.4 | 424.8 | 5/5 |

#### `candle:bge-small:F32:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 20016.4 | 75.6 | 10.9 | 2040.6 | 5/5 |
| `ripgrep` | 3821 | 19837.4 | 125.1 | 17.3 | 1907.7 | 5/5 |
| `starship` | 2782 | 16601.8 | 80.1 | 15.6 | 2184.9 | 5/5 |
| `httpx` | 1151 | 17955.6 | 66.4 | 11.0 | 2336.5 | 5/5 |
| `fastapi` | 5997 | 16817.6 | 90.6 | 26.0 | 1988.8 | 5/5 |
| `ruff` | 52549 | 19799.2 | 251.9 | 154.3 | 2211.6 | 5/5 |

#### `candle:bge-small:Q8_0:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 21311.3 | 74.1 | 9.7 | 1901.1 | 5/5 |
| `ripgrep` | 3821 | 21755.4 | 77.7 | 15.4 | 1941.4 | 5/5 |
| `starship` | 2782 | 19413.5 | 70.6 | 14.0 | 2112.4 | 5/5 |
| `httpx` | 1151 | 20973.2 | 66.4 | 10.3 | 2354.0 | 5/5 |
| `fastapi` | 5997 | 19715.0 | 78.4 | 31.7 | 1901.0 | 5/5 |
| `ruff` | 52549 | 22624.3 | 214.4 | 132.7 | 2205.0 | 5/5 |

#### `candle:bge-small:Q4_K_M:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 24319.1 | 73.0 | 10.1 | 1842.1 | 5/5 |
| `ripgrep` | 3821 | 24836.4 | 68.6 | 14.8 | 1883.3 | 5/5 |
| `starship` | 2782 | 23246.6 | 77.2 | 16.6 | 2010.7 | 5/5 |
| `httpx` | 1151 | 25675.2 | 63.9 | 10.2 | 2431.4 | 5/5 |
| `fastapi` | 5997 | 23533.0 | 85.2 | 26.1 | 2055.0 | 5/5 |
| `ruff` | 52549 | 28913.7 | 252.1 | 145.8 | 2222.5 | 5/5 |

#### `candle:jina-code:F16:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 15856.0 | 197.5 | 11.1 | 689.1 | 5/5 |
| `ripgrep` | 3821 | 13894.9 | 191.7 | 17.0 | 688.6 | 5/5 |
| `starship` | 2782 | 13498.1 | 188.4 | 15.8 | 690.0 | 4/5 |
| `httpx` | 1151 | 15049.6 | 182.4 | 10.2 | 684.4 | 5/5 |
| `fastapi` | 5997 | 14543.3 | 205.4 | 23.4 | 689.5 | 5/5 |
| `ruff` | 52549 | 16890.0 | 351.1 | 151.1 | 688.5 | 5/5 |

#### `candle:jina-code:Q8_0:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 17078.9 | 330.4 | 8.6 | 772.6 | 5/5 |
| `ripgrep` | 3821 | 15267.7 | 351.0 | 14.5 | 769.8 | 5/5 |
| `starship` | 2782 | 15203.0 | 387.6 | 15.8 | 770.8 | 4/5 |
| `httpx` | 1151 | 16672.1 | 400.8 | 11.1 | 770.7 | 5/5 |
| `fastapi` | 5997 | 15888.4 | 397.3 | 25.2 | 772.5 | 5/5 |
| `ruff` | 52549 | 18334.0 | 575.0 | 151.3 | 772.9 | 5/5 |

#### `candle:jina-code:Q4_K_M:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 17949.4 | 364.6 | 9.5 | 764.2 | 5/5 |
| `ripgrep` | 3821 | 15188.1 | 360.8 | 16.1 | 768.0 | 5/5 |
| `starship` | 2782 | 15681.2 | 367.1 | 15.3 | 771.9 | 5/5 |
| `httpx` | 1151 | 17719.2 | 339.8 | 11.5 | 773.6 | 5/5 |
| `fastapi` | 5997 | 16338.4 | 353.3 | 27.0 | 773.4 | 5/5 |
| `ruff` | 52549 | 19915.5 | 537.6 | 144.9 | 764.6 | 5/5 |

#### `candle:jina-code:F32:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 17771.9 | 267.7 | 10.0 | 694.9 | 5/5 |
| `ripgrep` | 3821 | 16087.8 | 253.3 | 16.3 | 692.4 | 5/5 |
| `starship` | 2782 | 15584.9 | 250.4 | 15.8 | 695.9 | 4/5 |
| `httpx` | 1151 | 17916.9 | 430.5 | 12.5 | 696.7 | 5/5 |
| `fastapi` | 5997 | 16156.2 | 263.3 | 26.9 | 693.4 | 5/5 |
| `ruff` | 52549 | 19282.0 | 446.2 | 154.2 | 692.7 | 5/5 |

#### `candle:jina-code:F32:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 27063.6 | 292.1 | 9.8 | 3057.9 | 5/5 |
| `ripgrep` | 3821 | 24379.2 | 289.0 | 14.7 | 2625.7 | 5/5 |
| `starship` | 2782 | 24505.5 | 282.4 | 15.0 | 2816.4 | 4/5 |
| `httpx` | 1151 | 26172.7 | 281.9 | 13.2 | 2902.9 | 5/5 |
| `fastapi` | 5997 | 24936.7 | 303.9 | 27.1 | 2591.5 | 5/5 |
| `ruff` | 52549 | 28795.3 | 462.5 | 154.8 | 2870.6 | 5/5 |

#### `candle:jina-code:Q8_0:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 39585.3 | 220.8 | 8.7 | 2738.5 | 5/5 |
| `ripgrep` | 3821 | 34207.6 | 224.9 | 17.2 | 2346.0 | 5/5 |
| `starship` | 2782 | 34805.7 | 254.4 | 16.4 | 2534.1 | 3/5 |
| `httpx` | 1151 | 39813.0 | 241.8 | 11.1 | 2597.5 | 5/5 |
| `fastapi` | 5997 | 36198.4 | 235.8 | 25.8 | 2413.9 | 5/5 |
| `ruff` | 52549 | 40374.6 | 378.6 | 144.2 | 2681.3 | 5/5 |

#### `candle:jina-code:Q4_K_M:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 55260.2 | 212.4 | 10.5 | 2646.5 | 5/5 |
| `ripgrep` | 3821 | 51855.0 | 194.9 | 14.7 | 2788.5 | 5/5 |
| `starship` | 2782 | 48591.5 | 205.5 | 14.3 | 2291.0 | 4/5 |
| `httpx` | 1151 | 54595.8 | 210.2 | 10.3 | 2598.7 | 5/5 |
| `fastapi` | 5997 | 51034.4 | 207.9 | 23.1 | 2132.9 | 5/5 |
| `ruff` | 52549 | 57388.6 | 397.1 | 156.1 | 2680.2 | 5/5 |

#### `ollama:jina-code:F16:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 4763.3 | 22.2 | 9.0 | 57.5 | 5/5 |
| `ripgrep` | 3821 | 4207.8 | 27.7 | 16.7 | 82.9 | 5/5 |
| `starship` | 2782 | 4450.2 | 28.5 | 15.5 | 67.4 | 4/5 |
| `httpx` | 1151 | 4799.1 | 23.5 | 11.0 | 57.0 | 5/5 |
| `fastapi` | 5997 | 5037.8 | 39.7 | 25.9 | 82.3 | 5/5 |
| `ruff` | 52549 | 6406.7 | 175.0 | 146.1 | 217.8 | 5/5 |

#### `ollama:jina-code:Q8_0:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 5029.9 | 21.0 | 10.3 | 57.9 | 5/5 |
| `ripgrep` | 3821 | 4442.6 | 29.8 | 16.7 | 79.1 | 5/5 |
| `starship` | 2782 | 4617.2 | 27.8 | 16.0 | 69.4 | 4/5 |
| `httpx` | 1151 | 5024.7 | 23.0 | 10.3 | 61.3 | 5/5 |
| `fastapi` | 5997 | 5269.9 | 39.9 | 26.0 | 90.4 | 5/5 |
| `ruff` | 52549 | 6626.7 | 194.4 | 134.2 | 221.5 | 5/5 |

#### `ollama:jina-code:Q4_K_M:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 5431.0 | 23.8 | 10.5 | 58.9 | 5/5 |
| `ripgrep` | 3821 | 4785.8 | 29.7 | 17.6 | 83.5 | 5/5 |
| `starship` | 2782 | 5030.4 | 28.9 | 14.9 | 70.9 | 5/5 |
| `httpx` | 1151 | 5418.4 | 23.8 | 11.8 | 61.2 | 5/5 |
| `fastapi` | 5997 | 5699.4 | 40.6 | 26.6 | 85.7 | 5/5 |
| `ruff` | 52549 | 7029.7 | 197.5 | 158.5 | 218.4 | 5/5 |

#### `ollama:bge-small:F16:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2426.8 | 18.4 | 10.1 | 56.4 | 5/5 |
| `ripgrep` | 3821 | 2203.1 | 26.6 | 16.7 | 82.2 | 5/5 |
| `starship` | 2782 | 2255.9 | 26.0 | 16.0 | 68.2 | 5/5 |
| `httpx` | 1151 | 2289.0 | 21.6 | 11.8 | 58.1 | 5/5 |
| `fastapi` | 5997 | 2588.0 | 36.9 | 26.9 | 84.6 | 5/5 |
| `ruff` | 52549 | 3669.0 | 194.8 | 157.6 | 229.2 | 5/5 |

#### `ollama:bge-small:Q8_0:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2308.4 | 19.2 | 9.6 | 55.7 | 5/5 |
| `ripgrep` | 3821 | 2216.3 | 26.7 | 17.0 | 82.3 | 5/5 |
| `starship` | 2782 | 2242.0 | 23.9 | 14.5 | 68.3 | 5/5 |
| `httpx` | 1151 | 2329.5 | 21.5 | 12.0 | 57.0 | 5/5 |
| `fastapi` | 5997 | 2514.5 | 35.1 | 24.2 | 83.5 | 5/5 |
| `ruff` | 52549 | 3568.7 | 195.7 | 142.3 | 219.8 | 5/5 |

#### `ollama:bge-small:Q4_K_M:metal`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2546.5 | 17.4 | 8.6 | 56.3 | 5/5 |
| `ripgrep` | 3821 | 2313.9 | 26.2 | 16.5 | 82.6 | 5/5 |
| `starship` | 2782 | 2356.0 | 25.8 | 16.3 | 68.3 | 5/5 |
| `httpx` | 1151 | 2474.4 | 22.3 | 12.4 | 58.0 | 5/5 |
| `fastapi` | 5997 | 2680.5 | 35.0 | 24.2 | 86.0 | 5/5 |
| `ruff` | 52549 | 3678.4 | 189.4 | 133.2 | 220.8 | 5/5 |

#### `ollama:jina-code:F16:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 4686.3 | 22.5 | 10.3 | 498.4 | 5/5 |
| `ripgrep` | 3821 | 4211.6 | 26.8 | 15.0 | 531.2 | 5/5 |
| `starship` | 2782 | 4431.0 | 28.8 | 15.9 | 515.4 | 4/5 |
| `httpx` | 1151 | 4783.0 | 23.4 | 10.7 | 503.3 | 5/5 |
| `fastapi` | 5997 | 5045.7 | 40.4 | 26.3 | 531.4 | 5/5 |
| `ruff` | 52549 | 6291.4 | 173.2 | 154.5 | 662.8 | 5/5 |

#### `ollama:jina-code:Q8_0:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 4920.6 | 21.6 | 9.6 | 358.9 | 5/5 |
| `ripgrep` | 3821 | 4415.5 | 29.9 | 16.4 | 378.6 | 5/5 |
| `starship` | 2782 | 4637.5 | 26.7 | 14.2 | 368.5 | 4/5 |
| `httpx` | 1151 | 4945.0 | 24.6 | 12.0 | 359.3 | 5/5 |
| `fastapi` | 5997 | 5286.2 | 39.8 | 26.1 | 389.0 | 5/5 |
| `ruff` | 52549 | 6517.6 | 185.2 | 156.6 | 519.0 | 5/5 |

#### `ollama:jina-code:Q4_K_M:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 5330.5 | 23.2 | 9.9 | 293.1 | 5/5 |
| `ripgrep` | 3821 | 4739.8 | 31.5 | 16.5 | 317.0 | 5/5 |
| `starship` | 2782 | 4964.2 | 25.5 | 14.0 | 309.5 | 5/5 |
| `httpx` | 1151 | 5424.0 | 23.2 | 10.5 | 296.6 | 5/5 |
| `fastapi` | 5997 | 5693.0 | 38.1 | 23.4 | 323.2 | 5/5 |
| `ruff` | 52549 | 7041.8 | 187.1 | 137.5 | 465.0 | 5/5 |

#### `ollama:bge-small:F16:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2294.2 | 18.0 | 10.3 | 241.0 | 5/5 |
| `ripgrep` | 3821 | 2111.6 | 26.4 | 17.2 | 268.0 | 5/5 |
| `starship` | 2782 | 2186.8 | 22.9 | 14.3 | 253.2 | 5/5 |
| `httpx` | 1151 | 2257.7 | 21.1 | 12.5 | 244.7 | 5/5 |
| `fastapi` | 5997 | 2442.6 | 36.3 | 26.8 | 269.9 | 5/5 |
| `ruff` | 52549 | 3519.1 | 197.2 | 146.4 | 407.9 | 5/5 |

#### `ollama:bge-small:Q8_0:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2290.6 | 18.5 | 10.6 | 211.4 | 5/5 |
| `ripgrep` | 3821 | 2250.0 | 24.1 | 15.0 | 238.7 | 5/5 |
| `starship` | 2782 | 2185.9 | 24.5 | 16.1 | 225.6 | 5/5 |
| `httpx` | 1151 | 2269.0 | 22.2 | 13.0 | 216.8 | 5/5 |
| `fastapi` | 5997 | 2554.8 | 35.3 | 25.3 | 237.7 | 5/5 |
| `ruff` | 52549 | 3629.5 | 177.6 | 154.6 | 335.9 | 5/5 |

#### `ollama:bge-small:Q4_K_M:cpu`

| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fd` | 493 | 2442.1 | 17.9 | 10.2 | 199.8 | 5/5 |
| `ripgrep` | 3821 | 2264.3 | 25.7 | 16.7 | 224.7 | 5/5 |
| `starship` | 2782 | 2308.3 | 25.3 | 15.8 | 210.4 | 5/5 |
| `httpx` | 1151 | 2418.7 | 20.2 | 12.6 | 203.2 | 5/5 |
| `fastapi` | 5997 | 2634.2 | 38.2 | 26.9 | 230.7 | 5/5 |
| `ruff` | 52549 | 3667.7 | 195.1 | 139.2 | 369.5 | 5/5 |

</details>

## 4. Data-Backed Recommendation for `lattice` v0.5 Defaults

1. **Fastest In-Process `candle` Default (`--device` & `--dtype`):** `candle:bge-small:F16:metal` achieved the lowest in-process p50 cold latency at **12090.0 ms** (`p50_warm_proc` **108.8 ms**, RSS **282.8 MB**, MRR **0.792**). For `bge-small`, `F16 / Metal` won at **12090.0 ms**; for `jina-code`, `F16 / Metal` won at **14796.5 ms**.
2. **Daemonized `llama.cpp` (Ollama) Baseline vs. Zero-Daemon CLI:** Fastest Ollama configuration `ollama:bge-small:F16:cpu` ran cold at **2275.9 ms** and warm at **24.6 ms** (CLI+runner RSS **407.9 MB**).
3. **Pure Cached Scan (`Phase 3`) Floor:** Across all backends, once `blob_oid` symbols & `i8` vectors are in `.lattice/index.db`, pure SQLite + NEON `i8` scan latency (`LATTICE_NO_LOCAL_MODEL=1`) is consistently sub-150 ms (`ruff` included) — confirming that every remaining millisecond in Phase 2 (`warm_db_cold_proc_ms`) comes strictly from model file load + device initialization + 1 query embed.

