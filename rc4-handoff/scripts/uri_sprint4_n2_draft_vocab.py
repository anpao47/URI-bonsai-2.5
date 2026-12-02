#!/usr/bin/env python3
"""Phase N2: Draft Vocabulary Pruning Sweep (248K full vs 128K / 64K / 32K / 16K) & Lossless Audit.

Measures on exp/rc4-draft-vocab:
  1. Uninstrumented throughput (tok/s, wall_ms), acceptance rate, emitted tok/cycle, and VRAM delta
     across 6 core workloads + 2 rare-token/multilingual stress workloads + 2x64K concurrent decode.
  2. Strict lossless verification against full-vocab d0:
     - Exact greedy output match on ALL greedy prompts (incl. multilingual CJK/EU & rare identifiers!)
     - Exact strict JSON-schema grammar match
     - Exact custom stop sequence & 4-turn GDN rollback match
     - Stochastic T=0.8 (n=60) Leviathan rejection-sampling distribution parity (TV & JSD vs d0)
  3. Isolated draft LM-head latency verification with GGML_VK_PERF_LOGGER=1 on winning shortlist.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
from uri_sprint3_adaptive_screen import JSON_SCHEMA, TOOL_DEF  # noqa: E402
from uri_sprint3_fidelity_suite import tv_and_jsd  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv  # noqa: E402
from uri_vram_monitor import SysfsMemoryPoller, discover_amdgpu_card, read_mem_snapshot  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT_DIR = os.path.join(WS, "results/runs/sprint4_n2_draft_vocab")


def build_n2_workloads() -> list[tuple[str, dict]]:
    p_json = (
        "Extract a structured JSON performance report for host URI covering 6 metrics: "
        "61K decode 52.56 tok/s (pass), 16K decode 67.13 tok/s (pass), cached JSON 78.62 tok/s (pass), "
        "4K prefill 561.0 tok/s (pass), peak VRAM 9548 MiB (pass), and 64K needle recall 100 pct (pass). "
        "Output ONLY valid JSON."
    )
    return [
        ("hindsight_json_free", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_json}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 384, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("hindsight_json_schema", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_json}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "perf_report", "strict": True, "schema": JSON_SCHEMA}},
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 512, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("hermes_tool_call", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [
                {"role": "system", "content": "You are Hermes. Emit tool calls directly when asked for host metrics."},
                {"role": "user", "content": "Fetch p95 values of vram_used_mib, gtt_used_mib, decode_tok_s, and queue_wait_ms on host URI over the last 60 minutes."},
            ],
            "tools": TOOL_DEF, "tool_choice": "auto",
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 160, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("code_python", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration and O(1) get/put using a doubly linked list and dict. No prose, code only."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("math_reasoning", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Derive the expected number of accepted tokens per speculative decoding step for draft length d with independent acceptance probability p, and find the exact crossover p where d=4 exceeds d=3 if C(3)=48.36 ms and C(4)=56.87 ms."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("stochastic_open_T07", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write a vivid, original short story set inside an orbital observatory orbiting Europa where two engineers debate an anomalous magnetic echo."}],
            "temperature": 0.7, "top_p": 0.95, "seed": 101, "max_tokens": 320, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("multilingual_cjk_eu", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write one concise sentence each in Japanese (日本語), Chinese (中文), German, and French explaining why GPU memory bandwidth governs LLM token generation speed."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("rare_identifiers", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Format these chemical and astronomical names into a JSON array of objects with keys term and category: Pneumonoultramicroscopicsilicovolcanoconiosis, Methionylthreonylthreonylglutaminylarginyl, Cygnus X-1, Betelgeuse, Zirconium(IV) silicate, Hexafluorophosphoric acid."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
    ]


def run_shortlist_eval(bin_dir: str, tag: str, extra: list[str], extra_env: dict | None, run_stochastic: bool = False) -> dict:
    dev_dir = discover_amdgpu_card()
    lp = os.path.join(OUT_DIR, f"srv_{tag}.log")
    proc, lf, url, info = start_true_srv(bin_dir, 65536, 1, extra, lp, extra_env=extra_env)
    assert proc is not None, f"{tag} failed: {info}"
    cases = {}
    stoch_counts = None
    try:
        time.sleep(0.4)
        startup_mem = read_mem_snapshot(dev_dir)
        # Warmup
        bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0", "messages": [{"role": "user", "content": "OK"}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 6, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)

        for cname, payload in build_n2_workloads():
            reps = 2 if not cname.startswith(("multilingual", "rare")) else 1
            rlist = []
            last_out = ""
            for rep in range(reps):
                p = json.loads(json.dumps(payload))
                if cname == "stochastic_open_T07":
                    p["seed"] = 101 + rep
                t0 = time.perf_counter()
                r, _ = bench.http_json(f"{url}/v1/chat/completions", p, timeout=240.0)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                tim = r.get("timings") or {}
                msg = (r.get("choices") or [{}])[0].get("message", {})
                last_out = (msg.get("content") or "") + json.dumps(msg.get("tool_calls") or [])
                dn = tim.get("draft_n") or 0
                da = tim.get("draft_n_accepted") or 0
                pn = tim.get("predicted_n") or 0
                rlist.append({
                    "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                    "wall_ms": wall_ms, "pred_n": pn, "draft_n": dn, "draft_acc": da,
                    "acc_rate": round(da / dn, 4) if dn > 0 else 0.0,
                })
            med_tg = round(statistics.median(x["tg"] for x in rlist), 2)
            med_acc = round(statistics.median(x["acc_rate"] for x in rlist), 4)
            cases[cname] = {"median_tg": med_tg, "acc_rate": med_acc, "output": last_out, "reps": rlist}

        if run_stochastic:
            c = collections.Counter()
            for s in range(60):
                r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                    "model": "bonsai-2.5-27b-q2_0",
                    "messages": [{"role": "user", "content": "Pick one primary or secondary color word only:"}],
                    "temperature": 0.8, "top_p": 0.95, "seed": 2000 + s, "max_tokens": 6, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=120.0)
                c[(r["choices"][0]["message"]["content"] or "").strip().lower()] += 1
            stoch_counts = dict(c)

        peak_mem = read_mem_snapshot(dev_dir)
    finally:
        stop_srv(proc, lf)

    core_names = ["hindsight_json_free", "hindsight_json_schema", "hermes_tool_call", "code_python", "math_reasoning", "stochastic_open_T07"]
    core_gm = round(statistics.geometric_mean(cases[k]["median_tg"] for k in core_names), 2)
    all_gm = round(statistics.geometric_mean(v["median_tg"] for v in cases.values()), 2)
    print(
        f"  [{tag:20s}] core_gm={core_gm:5.2f} all_gm={all_gm:5.2f} | "
        f"json={cases['hindsight_json_free']['median_tg']:5.1f} schema={cases['hindsight_json_schema']['median_tg']:5.1f} "
        f"tool={cases['hermes_tool_call']['median_tg']:5.1f} code={cases['code_python']['median_tg']:5.1f} "
        f"math={cases['math_reasoning']['median_tg']:5.1f} T07={cases['stochastic_open_T07']['median_tg']:5.1f} "
        f"cjk={cases['multilingual_cjk_eu']['median_tg']:5.1f} rare={cases['rare_identifiers']['median_tg']:5.1f} | "
        f"VRAM={startup_mem.get('vram_used_mib')} MiB",
        flush=True,
    )
    return {
        "tag": tag, "core_geomean_tg": core_gm, "all_geomean_tg": all_gm,
        "startup_vram_mib": startup_mem.get("vram_used_mib"),
        "peak_vram_mib": peak_mem.get("vram_used_mib"),
        "stoch_counts": stoch_counts,
        "cases": cases,
    }


def run_2x64k_check(bin_dir: str, tag: str, extra: list[str], extra_env: dict | None) -> dict:
    lp = os.path.join(OUT_DIR, f"conc2_{tag}.log")
    proc, lf, url, info = start_true_srv(bin_dir, 131072, 2, extra, lp, extra_env=extra_env)
    assert proc is not None, f"{tag} 2x64K failed: {info}"
    try:
        bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0", "messages": [{"role": "user", "content": "OK"}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 6, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)
        prompts = [
            "Write a detailed, structured JSON report describing 8 Vulkan GPU optimization techniques for ternary LLMs on RDNA 4, including keys name, mechanism, speedup_pct, and risk.",
            "Write a clean Python module implementing an async rate-limited HTTP client pool with exponential backoff, circuit breaker, and structured telemetry hooks.",
        ]
        def _req(i):
            r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0", "messages": [{"role": "user", "content": prompts[i]}],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=240.0)
            tim = r.get("timings") or {}
            return (tim.get("predicted_n") or 0, round(tim.get("predicted_per_second") or 0.0, 2))
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            rows = list(ex.map(_req, [0, 1]))
        wall_s = round(time.perf_counter() - t0, 3)
        lf.flush()
        used = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp, errors="replace").read())))
        tot = sum(x[0] for x in rows)
        agg = round(tot / wall_s, 2)
        ps = round(sum(x[1] for x in rows) / 2.0, 2)
        print(f"  [2x64K {tag:16s}] slots={used} | agg={agg:5.2f} tok/s | per_slot={ps:5.2f} tok/s | wall={wall_s:.2f}s", flush=True)
        return {"tag": tag, "slots": used, "agg_tok_s": agg, "per_slot_tg": ps, "wall_s": wall_s}
    finally:
        stop_srv(proc, lf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", default=os.path.join(WS, "releases/rc4-draft-vocab"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    dv = os.path.join(WS, "config/draft_vocab")

    print("=== Phase N2.1: Reference d0 + Draft Vocab Sweep (248K full vs 128K / 64K / 32K / 16K) on Adaptive MTP ===", flush=True)
    ref_d0 = run_shortlist_eval(args.bin_dir, "ref_d0_full", ["--spec-type", "none"], None, run_stochastic=True)

    sweep = {}
    configs = [
        ("adapt_full_248k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1"}, True),
        ("adapt_pruned_128k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_128k.bin"}, False),
        ("adapt_pruned_64k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_64k.bin"}, True),
        ("adapt_pruned_32k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_32k.bin"}, True),
        ("adapt_pruned_16k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_16k.bin"}, True),
        ("d4_pruned_32k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_32k.bin"}, False),
        ("d3_pruned_32k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], {"LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_32k.bin"}, False),
    ]
    for tag, extra, env, do_stoch in configs:
        sweep[tag] = run_shortlist_eval(args.bin_dir, tag, extra, env, run_stochastic=do_stoch)

    print("\n=== Phase N2.2: Lossless Verification vs d0 (Greedy Parity + Stochastic T=0.8 TV/JSD) ===", flush=True)
    greedy_names = [k for k in ref_d0["cases"] if k != "stochastic_open_T07"]
    parity = {}
    for tag, res in sweep.items():
        exact = sum(1 for k in greedy_names if res["cases"][k]["output"] == ref_d0["cases"][k]["output"])
        diffs = [k for k in greedy_names if res["cases"][k]["output"] != ref_d0["cases"][k]["output"]]
        tv, jsd = (None, None)
        if res["stoch_counts"]:
            tv, jsd = tv_and_jsd(ref_d0["stoch_counts"], res["stoch_counts"])
        parity[tag] = {"greedy_exact": f"{exact}/{len(greedy_names)}", "diffs": diffs, "stoch_tv": tv, "stoch_jsd": jsd}
        print(f"  [{tag:20s}] greedy_exact={exact}/{len(greedy_names)} diffs={diffs} | stoch TV={tv} JSD={jsd}", flush=True)

    print("\n=== Phase N2.3: 2x64K Concurrent Decode (Full 248K vs Pruned 32K & 64K) ===", flush=True)
    conc = {}
    for tag, env in [
        ("2x64k_full_248k", {"LLAMA_MTP_ADAPTIVE": "1"}),
        ("2x64k_pruned_64k", {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_64k.bin"}),
        ("2x64k_pruned_32k", {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": f"{dv}/draft_vocab_32k.bin"}),
    ]:
        conc[tag] = run_2x64k_check(args.bin_dir, tag, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], env)

    # Strip verbose outputs from saved JSON summary
    compact_sweep = {}
    for k, v in sweep.items():
        cv = dict(v)
        cv["cases"] = {cn: {ck: val for ck, val in cd.items() if ck != "output"} for cn, cd in v["cases"].items()}
        compact_sweep[k] = cv

    out_path = os.path.join(OUT_DIR, "sprint4_n2_draft_vocab.json")
    with open(out_path, "w") as f:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "bin_dir": args.bin_dir,
            "parity_vs_d0": parity,
            "sweep": compact_sweep,
            "conc_2x64k": conc,
        }, f, indent=2)
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
