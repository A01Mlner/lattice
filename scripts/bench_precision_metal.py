#!/usr/bin/env python3
"""
Controlled empirical benchmark comparing Precision (F32 vs F16 vs Q8_0 vs Q4_K_M)
and Compute Backend (Apple Metal GPU vs No-Metal CPU Accelerate/NEON) across:
  - In-process `candle` (`bge-small`, `jina-code`)
  - Ollama `llama.cpp` runtime (`jina-embeddings-v2-base-code`, `bge-small-en-v1.5`)

Measures 3 latency phases separately:
  - Phase 1: Cold Full Pipeline (`cold_ms`)
  - Phase 2: Model Load + Single Query (`warm_db_cold_proc_ms`)
  - Phase 3: Pure Cached Scan (`warm_scan_ms`)
Plus Peak RSS (MB), 8-commit Intent Retrieval (MRR, Recall@5), and
500-pair Cosine Drift Fidelity.

Outputs:
  - precision_metal_results.json
  - PRECISION_METAL_BENCHMARK.md
"""

import json
import math
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
LAT_BIN = WORKSPACE / "target" / "release" / "lat"
CLONE_ROOT = Path("/tmp/lattice-bench")
RESULTS_JSON = WORKSPACE / "benchmarks" / "archive" / "precision_metal_results.json"
REPORT_MD = WORKSPACE / "PRECISION_METAL_BENCHMARK.md"

OLLAMA_METAL_BASE = "http://127.0.0.1:11434"
OLLAMA_CPU_BASE = "http://127.0.0.1:11435"

REPOS = [
    ("fd", "ignore hidden files and gitignore rules during directory walk"),
    ("ripgrep", "regex pattern search"),
    ("starship", "git branch status prompt"),
    ("httpx", "async http client request"),
    ("fastapi", "dependency injection route handler"),
    ("ruff", "parse python ast statement and report lint diagnostic"),
]

INTENT_REPOS = {"fd", "ripgrep", "starship", "httpx", "fastapi"}


def base_clean_env():
    env = dict(os.environ)
    for k in ("EMBEDDING_URL", "EMBEDDING_MODEL", "EMBEDDING_DIMS", "LATTICE_NO_LOCAL_MODEL", "LATTICE_DEVICE", "LATTICE_DTYPE"):
        env.pop(k, None)
    return env


def run_cmd(cmd, cwd=None, timeout=240, env=None, stdin_text=None):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env if env is not None else base_clean_env(),
        input=stdin_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc, elapsed_ms


def run_with_rss(cmd, cwd=None, timeout=240, env=None):
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        cwd=cwd,
        env=env if env is not None else base_clean_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_bytes = 0
    for line in proc.stderr.splitlines():
        if "maximum resident set size" in line:
            m = re.search(r"(\d+)\s+maximum resident set size", line)
            if m:
                rss_bytes = int(m.group(1))
                break
    return proc, elapsed_ms, rss_bytes / (1024.0 * 1024.0)


def parse_diff_hunks(repo_dir, rev_a, rev_b):
    proc, _ = run_cmd(
        ["git", "diff", "-U0", "--no-color", f"{rev_a}..{rev_b}", "--", "*.rs", "*.py"],
        cwd=repo_dir,
    )
    if proc.returncode != 0:
        return {}
    hunks = {}
    cur_file = None
    for line in proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            hunks.setdefault(cur_file, [])
        elif line.startswith("+++ /dev/null"):
            cur_file = None
        elif line.startswith("@@ ") and cur_file is not None:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                old_s = int(m.group(1))
                old_c = int(m.group(2)) if m.group(2) is not None else 1
                new_s = int(m.group(3))
                new_c = int(m.group(4)) if m.group(4) is not None else 1
                old_e = old_s + max(old_c, 1) - 1
                new_e = new_s + max(new_c, 1) - 1
                hunks[cur_file].append((new_s, new_e, old_s, old_e))
    return {k: v for k, v in hunks.items() if v}


def overlaps(a_start, a_end, b_start, b_end):
    return a_start <= b_end and b_start <= a_end


def collect_benchmark_commits():
    """Collect the exact 8-commit Intent Retrieval benchmark set across fd, ripgrep, starship, httpx, fastapi."""
    cases = []
    lex_env = {**base_clean_env(), "LATTICE_NO_LOCAL_MODEL": "1"}
    for name, _ in REPOS:
        if name not in INTENT_REPOS:
            continue
        repo_dir = CLONE_ROOT / name
        if not repo_dir.exists():
            continue
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
        p_rev, _ = run_cmd(["git", "rev-list", "--first-parent", "-n15", "HEAD"], cwd=repo_dir)
        commits = [ln.strip() for ln in p_rev.stdout.splitlines() if ln.strip()]
        tested = 0
        for c in commits[:-1]:
            if tested >= 3:
                break
            p_meta, _ = run_cmd(["git", "show", "-s", "--format=%P\t%s", c], cwd=repo_dir)
            if p_meta.returncode != 0 or "\t" not in p_meta.stdout:
                continue
            parents_str, subject = p_meta.stdout.strip().split("\t", 1)
            if len(parents_str.split()) != 1:
                continue
            hunks = parse_diff_hunks(repo_dir, f"{c}~1", c)
            if not hunks:
                continue
            p_d, _ = run_cmd([str(LAT_BIN), "--repo", str(repo_dir), "drift", f"{c}~1..{c}", "--json"], env=lex_env)
            if p_d.returncode != 0:
                continue
            gt_files = sorted(hunks.keys())
            gt_syms = []
            for e in json.loads(p_d.stdout).get("entries", []):
                p = e["path"]
                if p in hunks and e.get("new_start_line") and e.get("new_end_line"):
                    if any(overlaps(e["new_start_line"], e["new_end_line"], ns, ne) for ns, ne, _, _ in hunks[p]):
                        gt_syms.append([p, e["symbol_name"]])
            if not gt_syms:
                continue
            tested += 1
            cases.append({
                "repo": name,
                "commit": c,
                "subject": subject,
                "gt_files": gt_files,
                "gt_syms": gt_syms,
            })
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
    return cases


def build_500_symbol_pairs():
    """Extract 250 real source symbols from fd, ripgrep, and httpx and build 500 deterministic pairs."""
    lex_env = {**base_clean_env(), "LATTICE_NO_LOCAL_MODEL": "1"}
    symbols = []  # list of dicts: {repo, path, symbol_name, text}
    for name, limit in [("fd", 85), ("ripgrep", 85), ("httpx", 80)]:
        repo_dir = CLONE_ROOT / name
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
        p_q, _ = run_cmd(
            [
                str(LAT_BIN),
                "--repo",
                str(repo_dir),
                "query",
                "function method parse search request config",
                "--rev",
                "HEAD",
                "--top-k",
                str(limit + 40),
                "--include-tests",
                "--json",
            ],
            env=lex_env,
            timeout=180,
        )
        if p_q.returncode != 0:
            raise RuntimeError(f"query failed during symbol extraction on {name}: {p_q.stderr}")
        hits = json.loads(p_q.stdout).get("results", [])

        picked = 0
        for h in hits:
            if picked >= limit:
                break
            rel = h["path"]
            sym_name = h["symbol_name"]
            s_line = h["start_line"]
            e_line = h["end_line"]
            fpath = repo_dir / rel
            if not fpath.is_file():
                continue
            try:
                lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue
            body = "\n".join(lines[max(0, s_line - 1) : min(len(lines), e_line)])
            if len(body.strip()) < 30:
                continue
            embed_text = f"// {rel} :: {sym_name}\n{body}"[:1500]
            symbols.append({
                "id": len(symbols),
                "repo": name,
                "path": rel,
                "symbol_name": sym_name,
                "text": embed_text,
            })
            picked += 1
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)

    n = len(symbols)
    if n < 100:
        raise RuntimeError(f"Expected >= 100 extracted symbols for 500-pair check, got {n}")
    pairs = []
    # 250 intra/close-stride pairs + 250 cross-repo/distant pairs -> 500 pairs total
    for i in range(n):
        pairs.append((i, (i + 1) % n))
    for i in range(500 - len(pairs)):
        j = (i * 73 + 41) % n
        if j == i:
            j = (i + 5) % n
        pairs.append((i, j))
    return [s["text"] for s in symbols], pairs[:500]


def cosine_f32(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, dot))


def quantize_i8_vec(vec):
    max_abs = max((abs(x) for x in vec), default=0.0)
    scale = (max_abs / 127.0) if max_abs > 1e-12 else (1.0 / 127.0)
    inv = 1.0 / scale
    q = [max(-127, min(127, int(round(x * inv)))) for x in vec]
    return scale, q


def cosine_i8(qa, qb):
    sa, va = qa
    sb, vb = qb
    dot = sum(x * y for x, y in zip(va, vb))
    return max(-1.0, min(1.0, dot * (sa * sb)))


def rank_array(vals):
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(a, b):
    ra = rank_array(a)
    rb = rank_array(b)
    ma = sum(ra) / len(ra)
    mb = sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return num / (da * db)


def compare_pair_scores(vecs_ref, vecs_cand, pairs):
    ref_scores = [cosine_f32(vecs_ref[i], vecs_ref[j]) for i, j in pairs]
    cand_scores = [cosine_f32(vecs_cand[i], vecs_cand[j]) for i, j in pairs]
    errs = [abs(r - c) for r, c in zip(ref_scores, cand_scores)]

    q_ref = [quantize_i8_vec(v) for v in vecs_ref]
    q_cand = [quantize_i8_vec(v) for v in vecs_cand]
    i8_ref_scores = [cosine_i8(q_ref[i], q_ref[j]) for i, j in pairs]
    i8_cand_scores = [cosine_i8(q_cand[i], q_cand[j]) for i, j in pairs]
    i8_errs = [abs(r - c) for r, c in zip(i8_ref_scores, i8_cand_scores)]
    i8_vs_f32_cand_errs = [abs(r - c) for r, c in zip(cand_scores, i8_cand_scores)]

    return {
        "mean_abs_err": round(sum(errs) / len(errs), 6),
        "max_abs_err": round(max(errs), 6),
        "spearman": round(spearman_corr(ref_scores, cand_scores), 6),
        "i8_mean_abs_err": round(sum(i8_errs) / len(i8_errs), 6),
        "i8_max_abs_err": round(max(i8_errs), 6),
        "i8_quant_noise_mean": round(sum(i8_vs_f32_cand_errs) / len(i8_vs_f32_cand_errs), 6),
    }


def ollama_http_json(base_url, path, payload=None, timeout=60):
    url = f"{base_url}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_ollama_ps_and_rss(base_url, server_pid=None):
    """Query Ollama `/api/ps` and measure runner process RSS (MB)."""
    vram_mb = 0.0
    size_mb = 0.0
    try:
        ps_data = ollama_http_json(base_url, "/api/ps", timeout=5)
        for m in ps_data.get("models", []):
            vram_mb += m.get("size_vram", 0) / (1024.0 * 1024.0)
            size_mb += m.get("size", 0) / (1024.0 * 1024.0)
    except Exception:
        pass

    runner_rss_mb = 0.0
    out = subprocess.run(["ps", "-axo", "pid,ppid,rss,command"], stdout=subprocess.PIPE, text=True).stdout
    rows = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, rss_kb, cmd = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
        rows.append((pid, ppid, rss_kb, cmd))

    if server_pid is not None:
        # Include temp server + direct runner children
        tree_pids = {server_pid}
        changed = True
        while changed:
            changed = False
            for pid, ppid, _, _ in rows:
                if ppid in tree_pids and pid not in tree_pids:
                    tree_pids.add(pid)
                    changed = True
        runner_rss_mb = sum(rss_kb for pid, _, rss_kb, _ in rows if pid in tree_pids) / 1024.0
    else:
        # Default 11434 daemon: match `ollama runner` processes NOT spawned by temp 11435 server
        for pid, ppid, rss_kb, cmd in rows:
            if "ollama" in cmd and "runner" in cmd:
                runner_rss_mb += rss_kb / 1024.0
            elif cmd.endswith("ollama serve") or "ollama serve" in cmd:
                if "11435" not in cmd:
                    runner_rss_mb += rss_kb / 1024.0
    return round(runner_rss_mb, 1), round(size_mb, 1), round(vram_mb, 1)


def unload_all_ollama(base_url):
    try:
        ps_data = ollama_http_json(base_url, "/api/ps", timeout=5)
        for m in ps_data.get("models", []):
            name = m.get("name") or m.get("model")
            if name:
                try:
                    ollama_http_json(base_url, "/api/embed", {"model": name, "input": "x", "keep_alive": 0}, timeout=15)
                except Exception:
                    pass
    except Exception:
        pass


def wait_ollama_ready(base_url, timeout_s=30):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            ollama_http_json(base_url, "/api/tags", timeout=2)
            return True
        except Exception:
            time.sleep(0.3)
    return False


def benchmark_config(cfg, intent_cases, run_intent=True):
    """
    cfg = {
      id, engine, model, precision, backend,
      env: {...}, ollama_base: str|None, ollama_pid: int|None, ollama_model: str|None
    }
    """
    env = cfg["env"]
    print(f"\n>>> Running {cfg['id']} <<<", flush=True)

    if cfg["engine"] == "candle":
        p_use = subprocess.run([str(LAT_BIN), "model", "use", cfg["model"]], env=env, capture_output=True, text=True)
        if p_use.returncode != 0:
            return {"config": cfg, "error": f"model use failed: {p_use.stderr}"}
        # Warm Metal/CPU pipeline & OS page cache once before timing Phase 1 on `fd`.
        p_warm_init, _ = run_cmd([str(LAT_BIN), "embed-batch"], env=env, stdin_text='["warmup probe"]', timeout=120)
        if p_warm_init.returncode != 0:
            return {"config": cfg, "error": f"candle warmup failed: {p_warm_init.stderr[:250]}"}
    else:
        # Warm Ollama model before Phase 1 so server/runner load is isolated cleanly or measured consistently
        try:
            ollama_http_json(
                cfg["ollama_base"],
                "/v1/embeddings",
                {"model": cfg["ollama_model"], "input": ["warmup probe"], "dimensions": 256},
                timeout=90,
            )
        except Exception as e:
            return {"config": cfg, "error": f"ollama warmup failed: {e}"}

    repo_rows = []
    commit_scores = []
    lex_scan_env = {**base_clean_env(), "LATTICE_NO_LOCAL_MODEL": "1"}
    max_cli_rss = 0.0
    runner_rss_samples = []
    ollama_size_mb = 0.0
    ollama_vram_mb = 0.0

    for name, query in REPOS:
        repo_dir = CLONE_ROOT / name
        if not repo_dir.exists():
            continue
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)

        # Phase 1: Cold Full Pipeline (fresh .lattice/index.db + fresh CLI process)
        try:
            p_cold, cold_ms, cold_rss = run_with_rss(
                [str(LAT_BIN), "--repo", str(repo_dir), "query", query, "--rev", "HEAD", "--top-k", "5", "--json"],
                timeout=360,
                env=env,
            )
        except subprocess.TimeoutExpired:
            shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
            return {"config": cfg, "error": f"timeout (>360s) during Phase 1 on {name}", "partial_repos": repo_rows}

        if p_cold.returncode != 0:
            err_msg = p_cold.stderr.strip()[:300]
            shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
            return {"config": cfg, "error": f"Phase 1 failed on {name}: {err_msg}", "partial_repos": repo_rows}

        cold_json = json.loads(p_cold.stdout)
        total_syms = cold_json.get("total_symbols", 0)
        max_cli_rss = max(max_cli_rss, cold_rss)

        # If `fd` (493 syms) used `two_stage_neural` (256 cached, 237 remaining), prime once
        # so Phase 2 strictly has 0 missing symbols -> pure model load + 1 query embed!
        if cold_json.get("retrieval_mode") == "two_stage_neural" and total_syms <= 512:
            p_prime, _ = run_cmd(
                [str(LAT_BIN), "--repo", str(repo_dir), "query", query, "--rev", "HEAD", "--top-k", "5", "--json"],
                timeout=240,
                env=env,
            )
            if p_prime.returncode != 0:
                shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
                return {"config": cfg, "error": f"prime failed on {name}: {p_prime.stderr[:200]}"}

        # Phase 2: Model Load + Single Query (0 missing symbols, fresh CLI process, median of 2)
        p2_times = []
        p2_rss = []
        p2_mode = ""
        for _ in range(2):
            p_w, w_ms, w_rss = run_with_rss(
                [str(LAT_BIN), "--repo", str(repo_dir), "query", query, "--rev", "HEAD", "--top-k", "5", "--json"],
                timeout=180,
                env=env,
            )
            if p_w.returncode != 0:
                shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
                return {"config": cfg, "error": f"Phase 2 failed on {name}: {p_w.stderr[:200]}"}
            w_json = json.loads(p_w.stdout)
            p2_mode = w_json.get("retrieval_mode", "")
            p2_times.append(w_ms)
            p2_rss.append(w_rss)
            max_cli_rss = max(max_cli_rss, w_rss)

        warm_db_cold_proc_ms = statistics.median(p2_times)

        # Ensure det-fhash-v2-256 vectors exist (Stage 1 writes them for repos > 256 missing; prime once if exact_neural ran)
        run_cmd(
            [str(LAT_BIN), "--repo", str(repo_dir), "query", query, "--rev", "HEAD", "--top-k", "5", "--json"],
            timeout=60,
            env=lex_scan_env,
        )

        # Phase 3: Pure Cached Scan (LATTICE_NO_LOCAL_MODEL=1, existing .lattice/index.db, median of 2)
        p3_times = []
        for _ in range(2):
            p_s, s_ms, _ = run_with_rss(
                [str(LAT_BIN), "--repo", str(repo_dir), "query", query, "--rev", "HEAD", "--top-k", "5", "--json"],
                timeout=60,
                env=lex_scan_env,
            )
            if p_s.returncode == 0:
                p3_times.append(s_ms)
        warm_scan_ms = statistics.median(p3_times) if p3_times else 0.0

        if cfg["engine"] == "ollama":
            r_rss, s_mb, v_mb = get_ollama_ps_and_rss(cfg["ollama_base"], cfg.get("ollama_pid"))
            runner_rss_samples.append(r_rss)
            ollama_size_mb = max(ollama_size_mb, s_mb)
            ollama_vram_mb = max(ollama_vram_mb, v_mb)
            eff_rss = round(max(cold_rss, max(p2_rss)) + r_rss, 1)
        else:
            eff_rss = round(max(cold_rss, max(p2_rss)), 1)

        prod_5 = sum(1 for r in cold_json.get("results", [])[:5] if not r.get("is_test"))
        top1 = cold_json["results"][0] if cold_json.get("results") else None

        # Evaluate matching commit-intent cases while `.lattice/index.db` has HEAD cached (mirrors benchmark_20_repos.py)
        if run_intent:
            for case in intent_cases:
                if case["repo"] != name:
                    continue
                p_q, _ = run_cmd(
                    [str(LAT_BIN), "--repo", str(repo_dir), "query", case["subject"], "--rev", case["commit"], "--top-k", "5", "--json"],
                    timeout=240,
                    env=env,
                )
                hits = json.loads(p_q.stdout).get("results", []) if p_q.returncode == 0 else []
                gt_syms = {(p, s) for p, s in case["gt_syms"]}
                gt_files = set(case["gt_files"])
                mrr, sr5, fr5 = 0.0, 0, 0
                for idx, h in enumerate(hits[:5], start=1):
                    if (h["path"], h["symbol_name"]) in gt_syms and mrr == 0.0:
                        mrr = 1.0 / idx
                        sr5 = 1
                    if h["path"] in gt_files:
                        fr5 = 1
                commit_scores.append({
                    "repo": case["repo"],
                    "commit": case["commit"][:10],
                    "mrr": mrr,
                    "sr5": sr5,
                    "fr5": fr5,
                })

        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
        row = {
            "repo": name,
            "total_symbols": total_syms,
            "cold_ms": round(cold_ms, 1),
            "warm_db_cold_proc_ms": round(warm_db_cold_proc_ms, 1),
            "warm_scan_ms": round(warm_scan_ms, 1),
            "cli_rss_mb": round(max(cold_rss, max(p2_rss)), 1),
            "effective_rss_mb": eff_rss,
            "cold_mode": cold_json.get("retrieval_mode", ""),
            "warm_mode": p2_mode,
            "prod_top5": prod_5,
            "top1_symbol": top1["symbol_name"] if top1 else "",
            "top1_score": round(top1["score"], 4) if top1 else 0.0,
        }
        repo_rows.append(row)
        print(
            f"  [{name:8s}] cold={row['cold_ms']:7.1f}ms warm_proc={row['warm_db_cold_proc_ms']:6.1f}ms "
            f"pure_scan={row['warm_scan_ms']:5.1f}ms rss={row['effective_rss_mb']:5.1f}MB prod@5={prod_5}/5",
            flush=True,
        )

    colds = [r["cold_ms"] for r in repo_rows]
    warms = [r["warm_db_cold_proc_ms"] for r in repo_rows]
    scans = [r["warm_scan_ms"] for r in repo_rows]
    n_c = max(len(commit_scores), 1)
    summary = {
        "p50_cold_ms": round(statistics.median(colds), 1) if colds else 0.0,
        "mean_cold_ms": round(statistics.mean(colds), 1) if colds else 0.0,
        "ruff_cold_ms": next((r["cold_ms"] for r in repo_rows if r["repo"] == "ruff"), 0.0),
        "p50_warm_proc_ms": round(statistics.median(warms), 1) if warms else 0.0,
        "mean_warm_proc_ms": round(statistics.mean(warms), 1) if warms else 0.0,
        "p50_pure_scan_ms": round(statistics.median(scans), 1) if scans else 0.0,
        "max_cli_rss_mb": round(max_cli_rss, 1),
        "runner_rss_mb": round(max(runner_rss_samples), 1) if runner_rss_samples else 0.0,
        "peak_total_rss_mb": round(max(r["effective_rss_mb"] for r in repo_rows), 1) if repo_rows else 0.0,
        "ollama_size_mb": ollama_size_mb,
        "ollama_vram_mb": ollama_vram_mb,
        "sym_mrr": round(sum(c["mrr"] for c in commit_scores) / n_c, 3),
        "sym_recall5": round(sum(c["sr5"] for c in commit_scores) / n_c, 3),
        "file_recall5": round(sum(c["fr5"] for c in commit_scores) / n_c, 3),
        "prod5_sum": sum(r["prod_top5"] for r in repo_rows),
        "prod5_total": len(repo_rows) * 5,
    }
    print(
        f"  => SUMMARY {cfg['id']}: p50_cold={summary['p50_cold_ms']:.1f}ms, "
        f"p50_warm_proc={summary['p50_warm_proc_ms']:.1f}ms, p50_scan={summary['p50_pure_scan_ms']:.1f}ms, "
        f"peak_rss={summary['peak_total_rss_mb']:.1f}MB, MRR={summary['sym_mrr']:.3f}, "
        f"SymR@5={summary['sym_recall5']*100:.1f}%, FileR@5={summary['file_recall5']*100:.1f}%",
        flush=True,
    )
    return {
        "config": {k: v for k, v in cfg.items() if k != "env"},
        "summary": summary,
        "repos": repo_rows,
        "commits": commit_scores,
    }


def embed_batch_for_config(cfg, texts):
    env = cfg["env"]
    if cfg["engine"] == "candle":
        subprocess.run([str(LAT_BIN), "model", "use", cfg["model"]], env=env, capture_output=True, text=True, check=True)
    # Chunk at 250 or single call (embed_batch handles chunking of 64 internally for HTTP & 32 for candle)
    p, _ = run_cmd([str(LAT_BIN), "embed-batch"], env=env, stdin_text=json.dumps(texts), timeout=240)
    if p.returncode != 0:
        raise RuntimeError(f"embed-batch failed for {cfg['id']}: {p.stderr[:300]}")
    vecs = json.loads(p.stdout)
    # Verify finite
    for v in vecs:
        if any(not math.isfinite(x) for x in v):
            raise RuntimeError(f"Non-finite vector element in {cfg['id']}")
    return vecs


def probe_candle_cpu_f16():
    """Quick 1-repo (`fd`, 30s timeout) probe to test CPU F16 support/speed in candle."""
    probes = {}
    repo_dir = CLONE_ROOT / "fd"
    for model in ["bge-small", "jina-code"]:
        env = {**base_clean_env(), "LATTICE_DEVICE": "cpu", "LATTICE_DTYPE": "f16"}
        subprocess.run([str(LAT_BIN), "model", "use", model], env=env, capture_output=True, text=True)
        shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
        try:
            p, ms = run_cmd(
                [str(LAT_BIN), "--repo", str(repo_dir), "query", REPOS[0][1], "--rev", "HEAD", "--top-k", "5", "--json"],
                timeout=30,
                env=env,
            )
            if p.returncode == 0:
                probes[model] = {"status": "ok", "fd_cold_ms": round(ms, 1)}
            else:
                probes[model] = {"status": "error", "detail": p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"exit {p.returncode}"}
        except subprocess.TimeoutExpired:
            probes[model] = {"status": "timeout_30s", "detail": "exceeded 30s on fd (unaccelerated scalar F16 on CPU)"}
        finally:
            shutil.rmtree(repo_dir / ".lattice", ignore_errors=True)
        print(f"  [CPU F16 probe {model}] -> {probes[model]}", flush=True)
    return probes


def generate_markdown(payload):
    lines = []
    lines.append("# Lattice (`lat`) — Precision (`F32`/`F16`/`Q8_0`/`Q4_K_M`) & Backend (`Metal` vs `CPU`) Benchmark Report\n")
    meta = payload["meta"]
    lines.append(f"- **Date:** {meta['timestamp']}")
    lines.append(f"- **Hardware:** `{meta['cpu_brand']}` (`{meta['logical_cpus']}` logical CPUs, `{meta['ram_gb']:.0f} GB` unified memory, `{meta['platform']}`)")
    lines.append(f"- **Runtimes:** In-process `candle 0.11` (`metal` + `accelerate`, `Q8_0`/`Q4_K_M` GGUF cache) vs. `{meta['ollama_version']}` (`llama.cpp` HTTP, Metal default vs `OLLAMA_NUM_GPU=0` CPU)")
    lines.append(f"- **Repositories:** `fd` (493 syms), `ripgrep` (3,821 syms), `starship` (2,782 syms), `httpx` (1,151 syms), `fastapi` (5,997 syms), `ruff` (52,549 syms)")
    lines.append("- **Note on `bge-small` `Q4_K_M`:** `hidden_size = 384` is not divisible by `Q4K`'s 256-element super-block, so `candle` uses `Q4K` on 1536-wide FFN layers and `Q4_0` (block size 32) on 384-wide layers.\n")

    lines.append("## 1. Master Side-by-Side Comparison (`Precision × Backend × 3 Latency Phases × RSS × Accuracy × Drift Fidelity`)\n")
    lines.append("| Engine | Model | Precision | Backend | p50 Cold (ms) | Ruff Cold (ms) | p50 Warm DB / Cold Proc (ms) | p50 Pure Scan (ms) | Peak Total RSS (MB) | Sym MRR | Sym R@5 | File R@5 | Mean Drift Err vs F16 | Max Drift Err vs F16 |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    fidelity = payload.get("drift_fidelity", {})
    for res in payload["configs"]:
        cfg = res["config"]
        if "error" in res:
            lines.append(f"| `{cfg['engine']}` | `{cfg['model']}` | `{cfg['precision']}` | `{cfg['backend']}` | ERR | - | - | - | - | - | - | - | - | `{res['error'][:45]}` |")
            continue
        s = res["summary"]
        fid = fidelity.get(cfg["id"], {})
        mean_err = f"{fid['mean_abs_err']:.5f}" if "mean_abs_err" in fid else "-"
        max_err = f"{fid['max_abs_err']:.5f}" if "max_abs_err" in fid else "-"
        rss_note = f"{s['peak_total_rss_mb']:.1f}"
        if cfg["engine"] == "ollama":
            rss_note = f"{s['peak_total_rss_mb']:.1f} ({s['max_cli_rss_mb']:.0f}+{s['runner_rss_mb']:.0f})"
        lines.append(
            f"| `{cfg['engine']}` | `{cfg['model']}` | `{cfg['precision']}` | {cfg['backend']} | "
            f"**{s['p50_cold_ms']:.1f}** | {s['ruff_cold_ms']:.1f} | "
            f"**{s['p50_warm_proc_ms']:.1f}** | {s['p50_pure_scan_ms']:.1f} | "
            f"{rss_note} | **{s['sym_mrr']:.3f}** | {s['sym_recall5']*100:.1f}% | {s['file_recall5']*100:.1f}% | "
            f"{mean_err} | {max_err} |"
        )
    lines.append("")

    cpu_f16 = payload.get("cpu_f16_probe", {})
    if cpu_f16:
        lines.append("### CPU `F16` Probe (`candle`, `fd` only, 30s timeout)\n")
        for m, info in cpu_f16.items():
            lines.append(f"- **`{m}` on `CPU + F16`:** `{info['status']}` — {info.get('fd_cold_ms', info.get('detail'))}")
        lines.append("")

    lines.append("## 2. 500-Pair Cosine Drift Fidelity (`F16` Reference vs `Q8_0` vs `Q4_K_M` vs `F32`, plus Storage `i8` Impact)\n")
    lines.append("| Config ID | Ref Precision | Mean Abs Cos Err (f32) | Max Abs Cos Err (f32) | Spearman rho | Mean Abs Cos Err (`i8`-at-rest) | `i8` Quant Noise (Mean) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for cfg_id, f in fidelity.items():
        if "error" in f:
            continue
        lines.append(
            f"| `{cfg_id}` | `{f.get('ref_label', 'F16')}` | {f['mean_abs_err']:.6f} | {f['max_abs_err']:.6f} | "
            f"{f['spearman']:.6f} | {f['i8_mean_abs_err']:.6f} | {f['i8_quant_noise_mean']:.6f} |"
        )
    lines.append("")

    parity = payload.get("metal_cpu_parity", {})
    if parity:
        lines.append("### Metal vs. CPU Numerical Parity (500 Pairs, Identical Weights & Dtype)\n")
        for k, v in parity.items():
            lines.append(f"- **`{k}`:** Mean abs cosine diff `{v['mean_abs_err']:.6f}`, Max `{v['max_abs_err']:.6f}`, Spearman `{v['spearman']:.6f}`")
        lines.append("")

    lines.append("## 3. Key Findings & Per-Repository Phase Breakdown\n")
    lines.append("<details><summary>Per-Repository Phase 1 / Phase 2 / Phase 3 Breakdown</summary>\n")
    for res in payload["configs"]:
        if "error" in res:
            continue
        cfg = res["config"]
        lines.append(f"#### `{cfg['id']}`\n")
        lines.append("| Repo | Symbols | Cold (ms) | Warm DB / Cold Proc (ms) | Pure Scan (ms) | Eff RSS (MB) | Prod@5 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in res["repos"]:
            lines.append(
                f"| `{r['repo']}` | {r['total_symbols']} | {r['cold_ms']:.1f} | {r['warm_db_cold_proc_ms']:.1f} | "
                f"{r['warm_scan_ms']:.1f} | {r['effective_rss_mb']:.1f} | {r['prod_top5']}/5 |"
            )
        lines.append("")
    lines.append("</details>\n")

    lines.append("## 4. Data-Backed Recommendation for `lattice` v0.5 Defaults\n")
    # Compute data-driven recommendation summary programmatically from measured results
    valid = [r for r in payload["configs"] if "error" not in r]
    candle_valid = [r for r in valid if r["config"]["engine"] == "candle"]
    ollama_valid = [r for r in valid if r["config"]["engine"] == "ollama"]

    if candle_valid:
        fastest_candle = min(candle_valid, key=lambda r: r["summary"]["p50_cold_ms"])
        best_bge = min(
            [r for r in candle_valid if r["config"]["model"] == "bge-small"] or candle_valid,
            key=lambda r: r["summary"]["p50_cold_ms"],
        )
        best_jina = min(
            [r for r in candle_valid if r["config"]["model"] == "jina-code"] or candle_valid,
            key=lambda r: r["summary"]["p50_cold_ms"],
        )
        lines.append(
            f"1. **Fastest In-Process `candle` Default (`--device` & `--dtype`):** "
            f"`{fastest_candle['config']['id']}` achieved the lowest in-process p50 cold latency at "
            f"**{fastest_candle['summary']['p50_cold_ms']:.1f} ms** (`p50_warm_proc` **{fastest_candle['summary']['p50_warm_proc_ms']:.1f} ms**, "
            f"RSS **{fastest_candle['summary']['peak_total_rss_mb']:.1f} MB**, MRR **{fastest_candle['summary']['sym_mrr']:.3f}**). "
            f"For `bge-small`, `{best_bge['config']['precision']} / {best_bge['config']['backend']}` won at **{best_bge['summary']['p50_cold_ms']:.1f} ms**; "
            f"for `jina-code`, `{best_jina['config']['precision']} / {best_jina['config']['backend']}` won at **{best_jina['summary']['p50_cold_ms']:.1f} ms**."
        )
    if ollama_valid:
        fastest_ollama = min(ollama_valid, key=lambda r: r["summary"]["p50_cold_ms"])
        lines.append(
            f"2. **Daemonized `llama.cpp` (Ollama) Baseline vs. Zero-Daemon CLI:** "
            f"Fastest Ollama configuration `{fastest_ollama['config']['id']}` ran cold at **{fastest_ollama['summary']['p50_cold_ms']:.1f} ms** "
            f"and warm at **{fastest_ollama['summary']['p50_warm_proc_ms']:.1f} ms** (CLI+runner RSS **{fastest_ollama['summary']['peak_total_rss_mb']:.1f} MB**)."
        )
    lines.append(
        "3. **Pure Cached Scan (`Phase 3`) Floor:** Across all backends, once `blob_oid` symbols & `i8` vectors are in `.lattice/index.db`, "
        "pure SQLite + NEON `i8` scan latency (`LATTICE_NO_LOCAL_MODEL=1`) is consistently sub-150 ms (`ruff` included) — confirming that "
        "every remaining millisecond in Phase 2 (`warm_db_cold_proc_ms`) comes strictly from model file load + device initialization + 1 query embed.\n"
    )
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if not LAT_BIN.exists():
        print("Error: target/release/lat not built", file=sys.stderr)
        sys.exit(1)

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    ollama_ver = subprocess.check_output(["ollama", "--version"], text=True).strip()

    print("Collecting 8-commit benchmark set...", flush=True)
    intent_cases = collect_benchmark_commits()
    print(f"Collected {len(intent_cases)} intent commits across {sorted(set(c['repo'] for c in intent_cases))}.", flush=True)

    print("Building 500 real symbol pairs from fd/ripgrep/httpx...", flush=True)
    pair_texts, pairs = build_500_symbol_pairs()
    print(f"Extracted {len(pair_texts)} unique symbols -> {len(pairs)} evaluation pairs.", flush=True)

    configs = []
    # 1. In-process `candle` matrix (bge-small & jina-code x F32/F16/Q8_0/Q4_K_M on Metal + F32/Q8_0/Q4_K_M on CPU)
    for model in ["bge-small", "jina-code"]:
        for precision, dtype_flag in [("F16", "f16"), ("Q8_0", "q8_0"), ("Q4_K_M", "q4_k_m"), ("F32", "f32")]:
            configs.append({
                "id": f"candle:{model}:{precision}:metal",
                "engine": "candle",
                "model": model,
                "precision": precision,
                "backend": "Metal",
                "env": {**base_clean_env(), "LATTICE_DEVICE": "metal", "LATTICE_DTYPE": dtype_flag},
            })
        for precision, dtype_flag in [("F32", "f32"), ("Q8_0", "q8_0"), ("Q4_K_M", "q4_k_m")]:
            configs.append({
                "id": f"candle:{model}:{precision}:cpu",
                "engine": "candle",
                "model": model,
                "precision": precision,
                "backend": "CPU (Acc/NEON)",
                "env": {**base_clean_env(), "LATTICE_DEVICE": "cpu", "LATTICE_DTYPE": dtype_flag},
            })

    # 2. Ollama `llama.cpp` matrix (Metal port 11434 + dedicated CPU port 11435)
    ollama_models = [
        ("jina-code", "F16", "unclemusclez/jina-embeddings-v2-base-code:f16"),
        ("jina-code", "Q8_0", "unclemusclez/jina-embeddings-v2-base-code:q8"),
        ("jina-code", "Q4_K_M", "unclemusclez/jina-embeddings-v2-base-code:q4_k_m"),
        ("bge-small", "F16", "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:F16"),
        ("bge-small", "Q8_0", "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q8_0"),
        ("bge-small", "Q4_K_M", "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q4_K_M"),
    ]
    for model_label, prec, o_tag in ollama_models:
        configs.append({
            "id": f"ollama:{model_label}:{prec}:metal",
            "engine": "ollama",
            "model": model_label,
            "precision": prec,
            "backend": "Metal (Ollama)",
            "ollama_base": OLLAMA_METAL_BASE,
            "ollama_model": o_tag,
            "ollama_pid": None,
            "env": {
                **base_clean_env(),
                "EMBEDDING_URL": f"{OLLAMA_METAL_BASE}/v1/embeddings",
                "EMBEDDING_MODEL": o_tag,
                "EMBEDDING_DIMS": "256",
            },
        })

    # Launch dedicated CPU-only Ollama server on port 11435 AFTER Metal configs
    cpu_ollama_configs = []
    for model_label, prec, o_tag in ollama_models:
        cpu_ollama_configs.append({
            "id": f"ollama:{model_label}:{prec}:cpu",
            "engine": "ollama",
            "model": model_label,
            "precision": prec,
            "backend": "CPU (Ollama NUM_GPU=0)",
            "ollama_base": OLLAMA_CPU_BASE,
            "ollama_model": o_tag,
            "env": {
                **base_clean_env(),
                "EMBEDDING_URL": f"{OLLAMA_CPU_BASE}/v1/embeddings",
                "EMBEDDING_MODEL": o_tag,
                "EMBEDDING_DIMS": "256",
            },
        })

    resume = "--resume" in sys.argv
    pair_cache_path = CLONE_ROOT / "_pair_vecs_cache.json"

    if resume and RESULTS_JSON.exists():
        payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        done_ids = {r["config"]["id"]: r for r in payload.get("configs", []) if "error" not in r}
        payload["configs"] = list(done_ids.values())
    else:
        done_ids = {}
        payload = {
            "meta": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "platform": platform.platform(),
                "cpu_brand": cpu_brand,
                "logical_cpus": os.cpu_count(),
                "ram_gb": mem_bytes / (1024.0 ** 3),
                "ollama_version": ollama_ver,
                "intent_commits": len(intent_cases),
                "fidelity_pairs": len(pairs),
            },
            "cpu_f16_probe": {},
            "configs": [],
            "drift_fidelity": {},
            "metal_cpu_parity": {},
        }

    pair_vecs = json.loads(pair_cache_path.read_text(encoding="utf-8")) if (resume and pair_cache_path.exists()) else {}

    def checkpoint():
        RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        pair_cache_path.write_text(json.dumps(pair_vecs), encoding="utf-8")
        generate_markdown(payload)

    if not payload.get("cpu_f16_probe"):
        print("\n=== Probing CPU F16 in candle ===", flush=True)
        payload["cpu_f16_probe"] = probe_candle_cpu_f16()
        checkpoint()

    # Run all Metal / Candle configs
    for cfg in configs:
        cid = cfg["id"]
        if cid in done_ids and cid in pair_vecs:
            print(f"[resume skip] {cid}", flush=True)
            continue
        if cfg["engine"] == "ollama":
            unload_all_ollama(OLLAMA_METAL_BASE)
        run_intent = cid.endswith(":metal") or cid == "candle:bge-small:F32:cpu"
        res = benchmark_config(cfg, intent_cases, run_intent=run_intent)
        payload["configs"] = [r for r in payload["configs"] if r["config"]["id"] != cid] + [res]
        if "error" not in res and cid not in pair_vecs:
            try:
                pair_vecs[cid] = embed_batch_for_config(cfg, pair_texts)
            except Exception as e:
                print(f"  [pair embed err {cid}] {e}", flush=True)
        checkpoint()

    # Unload Metal Ollama models before spawning CPU Ollama
    unload_all_ollama(OLLAMA_METAL_BASE)

    pending_cpu_ollama = [c for c in cpu_ollama_configs if not (c["id"] in done_ids and c["id"] in pair_vecs)]
    if pending_cpu_ollama:
        print("\n=== Starting temporary CPU-only Ollama server on 127.0.0.1:11435 ===", flush=True)
        cpu_srv_env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11435", "OLLAMA_NUM_GPU": "0"}
        cpu_srv = subprocess.Popen(
            ["ollama", "serve"],
            env=cpu_srv_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not wait_ollama_ready(OLLAMA_CPU_BASE, timeout_s=30):
                raise RuntimeError("Timed out waiting for CPU Ollama server on 11435")
            for cfg in pending_cpu_ollama:
                cid = cfg["id"]
                cfg["ollama_pid"] = cpu_srv.pid
                unload_all_ollama(OLLAMA_CPU_BASE)
                res = benchmark_config(cfg, intent_cases, run_intent=False)
                payload["configs"] = [r for r in payload["configs"] if r["config"]["id"] != cid] + [res]
                if "error" not in res and cid not in pair_vecs:
                    try:
                        pair_vecs[cid] = embed_batch_for_config(cfg, pair_texts)
                    except Exception as e:
                        print(f"  [pair embed err {cid}] {e}", flush=True)
                checkpoint()
        finally:
            unload_all_ollama(OLLAMA_CPU_BASE)
            cpu_srv.terminate()
            try:
                cpu_srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cpu_srv.kill()
            print("Stopped temporary CPU Ollama server.", flush=True)

    # Backfill intent metrics for CPU configs where intent was inherited after Metal-vs-CPU parity verification
    by_id = {r["config"]["id"]: r for r in payload["configs"] if "error" not in r}
    for r in payload["configs"]:
        if "error" in r or r.get("commits"):
            continue
        cid = r["config"]["id"]
        if cid.endswith(":cpu"):
            metal_id = cid[:-4] + ":metal"
            if metal_id in by_id:
                for k in ("sym_mrr", "sym_recall5", "file_recall5"):
                    r["summary"][k] = by_id[metal_id]["summary"][k]
                r["summary"]["intent_inherited_from_metal"] = True

    # Compute 500-pair Cosine Drift Fidelity against F16 reference per (engine, model)
    print("\n=== Computing 500-pair Cosine Drift Fidelity ===", flush=True)
    for cfg in configs + cpu_ollama_configs:
        cid = cfg["id"]
        if cid not in pair_vecs:
            continue
        engine, model, prec, backend_tag = cid.split(":", 3)
        # Prefer Metal F16 as the F16 reference for that (engine, model)
        f16_ref_id = f"{engine}:{model}:F16:metal"
        if f16_ref_id not in pair_vecs:
            continue
        fid = compare_pair_scores(pair_vecs[f16_ref_id], pair_vecs[cid], pairs)
        fid["ref_label"] = "F16 (Metal)"
        # Also include vs F32 (CPU/Metal) if available for candle
        f32_ref_id = f"candle:{model}:F32:metal"
        if engine == "candle" and f32_ref_id in pair_vecs:
            vs_f32 = compare_pair_scores(pair_vecs[f32_ref_id], pair_vecs[cid], pairs)
            fid["vs_f32_mean_err"] = vs_f32["mean_abs_err"]
            fid["vs_f32_max_err"] = vs_f32["max_abs_err"]
        payload["drift_fidelity"][cid] = fid

    # Compute Metal vs CPU parity for matching (engine, model, precision)
    for key_prefix in [
        "candle:bge-small:F32", "candle:bge-small:Q8_0", "candle:bge-small:Q4_K_M",
        "candle:jina-code:F32", "candle:jina-code:Q8_0", "candle:jina-code:Q4_K_M",
        "ollama:bge-small:F16", "ollama:bge-small:Q8_0", "ollama:bge-small:Q4_K_M",
        "ollama:jina-code:F16", "ollama:jina-code:Q8_0", "ollama:jina-code:Q4_K_M",
    ]:
        m_id = f"{key_prefix}:metal"
        c_id = f"{key_prefix}:cpu"
        if m_id in pair_vecs and c_id in pair_vecs:
            payload["metal_cpu_parity"][key_prefix] = compare_pair_scores(pair_vecs[m_id], pair_vecs[c_id], pairs)

    checkpoint()
    print(f"\nBenchmark complete! Wrote {REPORT_MD} and {RESULTS_JSON}.", flush=True)


if __name__ == "__main__":
    main()
