#!/usr/bin/env python3
"""Phase N7.1: Confirmatory n>=15 Counterbalanced AB/BA Evaluation (RC4 Candidate vs Immutable RC3).

Directly compares:
  - A = Immutable RC3 (releases/rc3-vulkan-bonsai, commit 714eb02c6, LLAMA_MTP_ADAPTIVE=1)
  - B = RC4 Candidate (releases/rc4-combined, commit 086933edd, LLAMA_MTP_ADAPTIVE=1 + draft_vocab_64k.bin + winning flags)

Counterbalanced AB/BA order across n pairs (pair 0: AB, pair 1: BA, ...):
  1. Single-slot 1x64K: 6 core workloads (hindsight_json_free, hindsight_json_schema, hermes_tool_call,
     code_python, math_reasoning, stochastic_open_T07) + multilingual_cjk_eu + rare_identifiers.
  2. Concurrent 2x64K (-np 2 -c 131072, slots=[0,1] asserted):
     - homog_json_pair (Hindsight JSON free + schema)
     - hetero_json_vs_T07 (Hindsight JSON free + Stochastic T=0.7)
     - hetero_code_vs_math (Code Python + Math reasoning)
     Measures strict total_generated_tokens / elapsed_wall_s and per-slot tok/s.

Computes marginal medians, IQRs, paired median ratios (B/A), 95% bootstrap CIs (10,000 resamples),
exact two-sided Wilcoxon signed-rank p-values, paired Cohen's d_z, and win/loss/tie counts.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
import uri_sprint4_n2_draft_vocab as n2  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv  # noqa: E402
from uri_vram_monitor import BenchmarkMemoryGuard, discover_amdgpu_card, read_mem_snapshot  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT_DIR = os.path.join(WS, "results/runs/sprint4_n7_confirmatory_ab")
os.makedirs(OUT_DIR, exist_ok=True)


def exact_wilcoxon_p(diffs: list[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value for n <= 20 (zero differences dropped)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[k] for k in range(n) if nz[k] > 0)
    w_neg = sum(ranks[k] for k in range(n) if nz[k] < 0)
    w_obs = min(w_pos, w_neg)
    # Exact enumeration over 2^n sign assignments (n <= 20 => <= 1M, fast for n=15 => 32768)
    total = 1 << n
    le = 0
    for mask in range(total):
        s = 0.0
        for b in range(n):
            if (mask >> b) & 1:
                s += ranks[b]
        if s <= w_obs + 1e-9:
            le += 1
    return min(1.0, 2.0 * le / total)


def paired_stats(a_vals: list[float], b_vals: list[float], higher_is_better: bool = True) -> dict:
    assert len(a_vals) == len(b_vals) and len(a_vals) >= 3
    n = len(a_vals)
    ratios = [b / a for a, b in zip(a_vals, b_vals)]
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    log_r = [math.log(r) for r in ratios]

    rng = random.Random(20261129)
    boot_med = []
    for _ in range(10000):
        samp = [ratios[rng.randrange(n)] for _ in range(n)]
        boot_med.append(statistics.median(samp))
    boot_med.sort()
    ci_lo = boot_med[int(0.025 * len(boot_med))]
    ci_hi = boot_med[int(0.975 * len(boot_med))]

    def q(vals, p):
        s = sorted(vals)
        idx = p * (len(s) - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return s[lo] + (idx - lo) * (s[hi] - s[lo])

    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    dz = (mean_d / sd_d) if sd_d > 1e-12 else 0.0
    wins = sum(1 for a, b in zip(a_vals, b_vals) if (b > a if higher_is_better else b < a))
    losses = sum(1 for a, b in zip(a_vals, b_vals) if (b < a if higher_is_better else b > a))
    ties = n - wins - losses
    p_w = exact_wilcoxon_p(diffs)
    med_ratio = statistics.median(ratios)
    return {
        "n": n,
        "a_median": round(statistics.median(a_vals), 3),
        "a_iqr": [round(q(a_vals, 0.25), 3), round(q(a_vals, 0.75), 3)],
        "b_median": round(statistics.median(b_vals), 3),
        "b_iqr": [round(q(b_vals, 0.25), 3), round(q(b_vals, 0.75), 3)],
        "paired_median_ratio": round(med_ratio, 5),
        "pct_change": round((med_ratio - 1.0) * 100.0, 2),
        "ci95_ratio": [round(ci_lo, 5), round(ci_hi, 5)],
        "ci95_pct": [round((ci_lo - 1.0) * 100.0, 2), round((ci_hi - 1.0) * 100.0, 2)],
        "wilcoxon_p": round(p_w, 6),
        "cohens_dz": round(dz, 3),
        "wins_losses_ties": [wins, losses, ties],
        "geomean_ratio": round(math.exp(statistics.mean(log_r)), 5),
    }


def run_1slot_pass(bin_dir: str, tag: str, extra: list[str], env: dict, pair_idx: int) -> dict:
    dev_dir = discover_amdgpu_card()
    lp = os.path.join(OUT_DIR, f"srv_1s_{tag}_p{pair_idx:02d}.log")
    monitor = BenchmarkMemoryGuard(dev_dir, lp + ".gpu.jsonl")
    proc, lf, url, info = start_true_srv(bin_dir, 65536, 1, extra, lp, extra_env=env)
    assert proc is not None, f"{tag} p{pair_idx} failed: {info}"
    try:
        monitor.start(proc)
        time.sleep(0.25)
        mem = read_mem_snapshot(dev_dir)
        bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0", "messages": [{"role": "user", "content": "OK"}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 6, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)
        res = {"vram_mib": mem.get("vram_used_mib"), "cases": {}}
        for cname, payload in n2.build_n2_workloads():
            pl = dict(payload)
            if pl.get("temperature", 0.0) > 0:
                pl["seed"] = 1000 + pair_idx
            t0 = time.perf_counter()
            resp, _ = bench.http_json(f"{url}/v1/chat/completions", pl, timeout=240.0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            tm = resp.get("timings", {})
            res["cases"][cname] = {
                "tg": round(float(tm.get("predicted_per_second", 0.0)), 3),
                "wall_ms": round(wall_ms, 2),
                "pred_n": int(tm.get("predicted_n", 0)),
                "draft_n": int(tm.get("draft_n", 0)),
                "draft_acc": int(tm.get("draft_n_accepted", 0)),
            }
        core = ["hindsight_json_free", "hindsight_json_schema", "hermes_tool_call", "code_python", "math_reasoning", "stochastic_open_T07"]
        res["core_gm"] = round(math.exp(sum(math.log(res["cases"][k]["tg"]) for k in core) / len(core)), 3)
        res["all_gm"] = round(math.exp(sum(math.log(res["cases"][k]["tg"]) for k in res["cases"]) / len(res["cases"])), 3)
        return res
    finally:
        try:
            monitor.stop()
        finally:
            stop_srv(proc, lf)
        monitor.verify_recovery()
        bench.ensure_port_free("127.0.0.1", int(url.rsplit(":", 1)[1]))


def run_2slot_pass(bin_dir: str, tag: str, extra: list[str], env: dict, pair_idx: int) -> dict:
    dev_dir = discover_amdgpu_card()
    lp = os.path.join(OUT_DIR, f"srv_2s_{tag}_p{pair_idx:02d}.log")
    monitor = BenchmarkMemoryGuard(dev_dir, lp + ".gpu.jsonl")
    proc, lf, url, info = start_true_srv(bin_dir, 131072, 2, extra, lp, extra_env=env)
    assert proc is not None, f"{tag} 2s p{pair_idx} failed: {info}"
    wl = dict(n2.build_n2_workloads())
    pairs = [
        ("homog_json_pair", wl["hindsight_json_free"], wl["hindsight_json_schema"]),
        ("hetero_json_vs_T07", wl["hindsight_json_free"], wl["stochastic_open_T07"]),
        ("hetero_code_vs_math", wl["code_python"], wl["math_reasoning"]),
    ]
    try:
        monitor.start(proc)
        time.sleep(0.3)
        mem = read_mem_snapshot(dev_dir)
        def warm(i: int):
            bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0", "messages": [{"role": "user", "content": f"W{i}"}],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 6, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=120.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(warm, [0, 1]))

        res = {"vram_mib": mem.get("vram_used_mib"), "pairs": {}}
        for pname, pl_a, pl_b in pairs:
            pa, pb = dict(pl_a), dict(pl_b)
            if pa.get("temperature", 0.0) > 0:
                pa["seed"] = 2000 + pair_idx
            if pb.get("temperature", 0.0) > 0:
                pb["seed"] = 3000 + pair_idx

            def fire(pl):
                t0 = time.perf_counter()
                resp, _ = bench.http_json(f"{url}/v1/chat/completions", pl, timeout=300.0)
                dt = (time.perf_counter() - t0) * 1000.0
                tm = resp.get("timings", {})
                return {
                    "id_slot": resp.get("id_slot", -1),
                    "wall_ms": round(dt, 2),
                    "pred_n": int(tm.get("predicted_n", 0)),
                    "tg": round(float(tm.get("predicted_per_second", 0.0)), 3),
                }

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa, fb = ex.submit(fire, pa), ex.submit(fire, pb)
                ra, rb = fa.result(), fb.result()
            wall_s = time.perf_counter() - t0
            lf.flush()
            slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp, errors="replace").read())))
            assert slots == [0, 1], f"{tag}/{pname} slots={slots}"
            agg = (ra["pred_n"] + rb["pred_n"]) / wall_s
            res["pairs"][pname] = {
                "agg_wall_tok_s": round(agg, 3),
                "per_slot_mean_tg": round(0.5 * (ra["tg"] + rb["tg"]), 3),
                "slot_a_tg": ra["tg"],
                "slot_b_tg": rb["tg"],
                "wall_s": round(wall_s, 3),
                "slots": slots,
            }
        res["conc_gm"] = round(math.exp(sum(math.log(v["agg_wall_tok_s"]) for v in res["pairs"].values()) / len(res["pairs"])), 3)
        return res
    finally:
        try:
            monitor.stop()
        finally:
            stop_srv(proc, lf)
        monitor.verify_recovery()
        bench.ensure_port_free("127.0.0.1", int(url.rsplit(":", 1)[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=15)
    ap.add_argument("--rc4-bin", default=os.path.join(WS, "releases/rc4-combined"))
    ap.add_argument("--draft-vocab-map", default=os.path.join(WS, "config/draft_vocab/draft_vocab_64k.bin"))
    ap.add_argument("--asym-mode", default="d1d1")
    ap.add_argument("--rc4-extra", nargs="*", default=[])
    args = ap.parse_args()

    rc3_bin = os.path.join(WS, "releases/rc3-vulkan-bonsai")
    rc3_extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]
    rc4_extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"] + list(args.rc4_extra)
    rc3_env = {"LLAMA_MTP_ADAPTIVE": "1"}
    rc4_env = {
        "LLAMA_MTP_ADAPTIVE": "1",
        "LLAMA_MTP_DRAFT_VOCAB_MAP": args.draft_vocab_map,
        "LLAMA_MTP_ASYM_MODE": args.asym_mode,
    }

    print(f"=== Phase N7.1: Confirmatory n={args.pairs} Counterbalanced AB/BA (RC4 vs Immutable RC3) ===", flush=True)
    print(f"  A (RC3): {rc3_bin} | env={rc3_env}", flush=True)
    print(f"  B (RC4): {args.rc4_bin} | env={rc4_env} | extra={args.rc4_extra}", flush=True)

    pairs_1s = []
    for p in range(args.pairs):
        order = ("AB" if p % 2 == 0 else "BA")
        if order == "AB":
            a = run_1slot_pass(rc3_bin, "rc3", rc3_extra, rc3_env, p)
            b = run_1slot_pass(args.rc4_bin, "rc4", rc4_extra, rc4_env, p)
        else:
            b = run_1slot_pass(args.rc4_bin, "rc4", rc4_extra, rc4_env, p)
            a = run_1slot_pass(rc3_bin, "rc3", rc3_extra, rc3_env, p)
        pairs_1s.append({"pair": p, "order": order, "rc3": a, "rc4": b})
        pct = (b["core_gm"] / a["core_gm"] - 1.0) * 100.0
        print(
            f"  [1x64K pair {p+1:02d}/{args.pairs} {order}] core_gm: RC3={a['core_gm']:5.2f} RC4={b['core_gm']:5.2f} ({pct:+.2f}%) | "
            f"math: {a['cases']['math_reasoning']['tg']:5.1f}->{b['cases']['math_reasoning']['tg']:5.1f} | "
            f"json: {a['cases']['hindsight_json_free']['tg']:5.1f}->{b['cases']['hindsight_json_free']['tg']:5.1f}",
            flush=True,
        )

    pairs_2s = []
    for p in range(args.pairs):
        order = ("AB" if p % 2 == 0 else "BA")
        if order == "AB":
            a = run_2slot_pass(rc3_bin, "rc3", rc3_extra, rc3_env, p)
            b = run_2slot_pass(args.rc4_bin, "rc4", rc4_extra, rc4_env, p)
        else:
            b = run_2slot_pass(args.rc4_bin, "rc4", rc4_extra, rc4_env, p)
            a = run_2slot_pass(rc3_bin, "rc3", rc3_extra, rc3_env, p)
        pairs_2s.append({"pair": p, "order": order, "rc3": a, "rc4": b})
        pct = (b["conc_gm"] / a["conc_gm"] - 1.0) * 100.0
        print(
            f"  [2x64K pair {p+1:02d}/{args.pairs} {order}] conc_gm: RC3={a['conc_gm']:5.2f} RC4={b['conc_gm']:5.2f} ({pct:+.2f}%) | "
            f"homog={a['pairs']['homog_json_pair']['agg_wall_tok_s']:5.1f}->{b['pairs']['homog_json_pair']['agg_wall_tok_s']:5.1f} | "
            f"hetero={a['pairs']['hetero_json_vs_T07']['agg_wall_tok_s']:5.1f}->{b['pairs']['hetero_json_vs_T07']['agg_wall_tok_s']:5.1f}",
            flush=True,
        )

    stats_1s = {
        "core_gm": paired_stats([x["rc3"]["core_gm"] for x in pairs_1s], [x["rc4"]["core_gm"] for x in pairs_1s]),
        "all_gm": paired_stats([x["rc3"]["all_gm"] for x in pairs_1s], [x["rc4"]["all_gm"] for x in pairs_1s]),
        "cases": {},
    }
    for cname in pairs_1s[0]["rc3"]["cases"]:
        stats_1s["cases"][cname] = paired_stats(
            [x["rc3"]["cases"][cname]["tg"] for x in pairs_1s],
            [x["rc4"]["cases"][cname]["tg"] for x in pairs_1s],
        )

    stats_2s = {
        "conc_gm": paired_stats([x["rc3"]["conc_gm"] for x in pairs_2s], [x["rc4"]["conc_gm"] for x in pairs_2s]),
        "pairs": {},
    }
    for pname in pairs_2s[0]["rc3"]["pairs"]:
        stats_2s["pairs"][pname] = paired_stats(
            [x["rc3"]["pairs"][pname]["agg_wall_tok_s"] for x in pairs_2s],
            [x["rc4"]["pairs"][pname]["agg_wall_tok_s"] for x in pairs_2s],
        )

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_pairs": args.pairs,
        "rc3_bin": rc3_bin,
        "rc4_bin": args.rc4_bin,
        "draft_vocab_map": args.draft_vocab_map,
        "asym_mode": args.asym_mode,
        "rc4_extra": args.rc4_extra,
        "summary_1x64k": stats_1s,
        "summary_2x64k": stats_2s,
        "raw_1x64k": pairs_1s,
        "raw_2x64k": pairs_2s,
    }
    p = os.path.join(OUT_DIR, "sprint4_n7_confirmatory_ab.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== Confirmatory AB/BA Summary ===", flush=True)
    print(f"  1x64K core_gm: {stats_1s['core_gm']['a_median']} -> {stats_1s['core_gm']['b_median']} ({stats_1s['core_gm']['pct_change']:+.2f}%, 95% CI {stats_1s['core_gm']['ci95_pct']}, p={stats_1s['core_gm']['wilcoxon_p']}, dz={stats_1s['core_gm']['cohens_dz']}, W/L/T={stats_1s['core_gm']['wins_losses_ties']})", flush=True)
    for k, s in stats_1s["cases"].items():
        print(f"    {k:24s}: {s['a_median']:6.2f} -> {s['b_median']:6.2f} ({s['pct_change']:+6.2f}%, p={s['wilcoxon_p']:.5f}, W/L={s['wins_losses_ties'][:2]})", flush=True)
    print(f"  2x64K conc_gm: {stats_2s['conc_gm']['a_median']} -> {stats_2s['conc_gm']['b_median']} ({stats_2s['conc_gm']['pct_change']:+.2f}%, 95% CI {stats_2s['conc_gm']['ci95_pct']}, p={stats_2s['conc_gm']['wilcoxon_p']}, dz={stats_2s['conc_gm']['cohens_dz']}, W/L/T={stats_2s['conc_gm']['wins_losses_ties']})", flush=True)
    for k, s in stats_2s["pairs"].items():
        print(f"    {k:24s}: {s['a_median']:6.2f} -> {s['b_median']:6.2f} ({s['pct_change']:+6.2f}%, p={s['wilcoxon_p']:.5f}, W/L={s['wins_losses_ties'][:2]})", flush=True)
    print(f"Saved: {p}", flush=True)


if __name__ == "__main__":
    main()
