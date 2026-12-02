#!/usr/bin/env python3
"""Track 1: Adaptive MTP (d1..d4) Screening vs Fixed d3 & Fixed d4 on RC2 / exp/rc3-adaptive-mtp.

Compares:
  A. RC2 immutable (16ac4a9f9) fixed d3 (--spec-type draft-mtp --spec-draft-n-max 3)
  B. RC2 immutable (16ac4a9f9) fixed d4 (--spec-type draft-mtp --spec-draft-n-max 4)
  C. rc3-adaptive-mtp (LLAMA_MTP_ADAPTIVE=1, max 4, CONC_CAP=2)
  D. rc3-adaptive-mtp (LLAMA_MTP_ADAPTIVE=1, max 4, CONC_CAP=3) [on 2x64K mixed serving]

Workloads:
  1. Single-slot (1x64K) 8-category suite:
     - hindsight_json_free (unconstrained JSON extraction, T=0)
     - hindsight_json_schema (strict JSON-schema grammar, T=0, max_tokens=512)
     - hermes_tool_call (OpenAI function tool call, T=0)
     - code_python (Python code generation, T=0)
     - math_reasoning (algebra/probability derivation, T=0)
     - stochastic_open_T07 (creative/technical prose, T=0.7, seed=101 — lower acceptance!)
     - long_32k_extract (32K context extraction, T=0)
     - long_61k_extract (61K near-capacity context decode, T=0)
  2. True 2x64K (-np 2 -c 131072) mixed Hermes + Hindsight concurrent serving!
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv, test_mixed_agent_serving  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
RC2_BIN = os.path.join(WS, "releases/rc2-vulkan-bonsai")
RC3_BIN = os.path.join(WS, "releases/rc3-adaptive-mtp")
OUT_DIR = os.path.join(WS, "results/runs/sprint3_adaptive_screen")

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "host": {"type": "string"},
        "summary": {"type": "string"},
        "metrics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "status": {"type": "string", "enum": ["pass", "warn", "fail"]},
                },
                "required": ["name", "value", "unit", "status"],
                "additionalProperties": False,
            },
        },
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["host", "summary", "metrics", "tags"],
    "additionalProperties": False,
}

TOOL_DEF = [{
    "type": "function",
    "function": {
        "name": "query_cluster_metrics",
        "description": "Query live host telemetry metrics for a given time range",
        "parameters": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "metrics": {"type": "array", "items": {"type": "string"}},
                "window_minutes": {"type": "integer"},
                "aggregation": {"type": "string", "enum": ["p50", "p95", "max", "mean"]},
            },
            "required": ["host", "metrics", "window_minutes", "aggregation"],
            "additionalProperties": False,
        },
    },
}]


def build_single_slot_cases() -> list[tuple[str, dict]]:
    unit = "alpha beta gamma delta epsilon zeta eta theta "  # 9.0 tok/unit
    p_json = (
        "Extract a structured JSON performance report for host URI covering 6 metrics: "
        "61K decode 52.56 tok/s (pass), 16K decode 67.13 tok/s (pass), cached JSON 78.62 tok/s (pass), "
        "4K prefill 561.0 tok/s (pass), peak VRAM 9548 MiB (pass), and 64K needle recall 100 pct (pass). "
        "Output ONLY valid JSON."
    )
    p_32k = (
        "Long technical specification archive.\n"
        + (unit * 3500)
        + "\n[NOTE] Target throughput is 67.13 tok/s at 16K and 52.56 tok/s at 61K with 9548 MiB VRAM.\n"
        + "\nSummarize the target throughput, VRAM envelope, and 5 key Vulkan optimization principles in concise bullet points."
    )
    p_61k = (
        "Near-capacity 61K archive.\n"
        + (unit * 6720)
        + "\n[NOTE] RC2 achieved 52.56 tok/s at 61K decode on gfx1200 with q8_0 KV cache.\n"
        + "\nWrite a detailed 8-point technical summary of why FlashAttention split_k and Q_IN_REGS accelerate 61K decode."
    )
    return [
        ("hindsight_json_free", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_json}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("hindsight_json_schema", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_json}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "perf_report", "strict": True, "schema": JSON_SCHEMA}},
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("hermes_tool_call", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [
                {"role": "system", "content": "You are Hermes. Emit tool calls directly when asked for host metrics."},
                {"role": "user", "content": "Fetch p95 values of vram_used_mib, gtt_used_mib, decode_tok_s, and queue_wait_ms on host URI over the last 60 minutes."},
            ],
            "tools": TOOL_DEF, "tool_choice": "auto",
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 160,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("code_python", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration and O(1) get/put using a doubly linked list and dict. No prose, code only."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("math_reasoning", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Derive the expected number of accepted tokens per speculative decoding step for draft length d with independent acceptance probability p, and find the exact crossover p where d=4 exceeds d=3 if C(3)=48.36 ms and C(4)=56.87 ms."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("stochastic_open_T07", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write a vivid, original short story set inside an orbital observatory orbiting Europa where two engineers debate an anomalous magnetic echo."}],
            "temperature": 0.7, "top_p": 0.95, "seed": 101, "max_tokens": 320,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("long_32k_extract", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_32k}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("long_61k_extract", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": p_61k}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
    ]


def run_single_slot_profile(tag: str, bin_dir: str, extra: list[str], extra_env: dict | None) -> dict:
    lp = os.path.join(OUT_DIR, f"single_{tag}.log")
    proc, lf, url, info = start_true_srv(bin_dir, 65536, 1, extra, lp, extra_env=extra_env)
    assert proc is not None, f"{tag} failed to start: {info}"
    cases = build_single_slot_cases()
    results = {}
    try:
        # Warmup once
        bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Say OK."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)

        for cname, payload in cases:
            # Run 2 reps for short/medium prompts (1 rep for 32K/61K to stay bounded)
            reps = 1 if cname.startswith("long_") else 2
            rep_rows = []
            for rep in range(reps):
                p = json.loads(json.dumps(payload))
                if cname == "stochastic_open_T07":
                    p["seed"] = 101 + rep
                t0 = time.perf_counter()
                r, _ = bench.http_json(f"{url}/v1/chat/completions", p, timeout=600.0)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                tim = r.get("timings") or {}
                msg = (r.get("choices") or [{}])[0].get("message", {})
                content = (msg.get("content") or "").strip()
                valid = True
                if cname == "hindsight_json_schema":
                    try:
                        json.loads(content)
                    except Exception:
                        valid = False
                elif cname == "hermes_tool_call":
                    tcs = msg.get("tool_calls") or []
                    valid = len(tcs) == 1 and tcs[0].get("function", {}).get("name") == "query_cluster_metrics"
                rep_rows.append({
                    "rep": rep, "wall_ms": wall_ms, "valid": valid,
                    "prompt_n": tim.get("prompt_n"), "pred_n": tim.get("predicted_n"),
                    "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                    "pp": round(tim.get("prompt_per_second") or 0.0, 2),
                    "draft_n": tim.get("draft_n"), "draft_acc": tim.get("draft_n_accepted"),
                })
            med_tg = round(statistics.median(x["tg"] for x in rep_rows), 2)
            med_wall = round(statistics.median(x["wall_ms"] for x in rep_rows), 1)
            all_valid = all(x["valid"] for x in rep_rows)
            results[cname] = {"median_tg": med_tg, "median_wall_ms": med_wall, "valid": all_valid, "reps": rep_rows}
            print(f"  [{tag:16s} | {cname:22s}] tg={med_tg:6.2f} tok/s | wall={med_wall:7.1f} ms | valid={all_valid}", flush=True)
    finally:
        stop_srv(proc, lf)
    geomean_tg = round(statistics.geometric_mean(v["median_tg"] for v in results.values() if v["median_tg"] > 0), 2)
    return {"tag": tag, "geomean_tg": geomean_tg, "cases": results}


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}

    print("=== 1.1: Single-Slot (1x64K) Screening: RC2 fixed d3 vs RC2 fixed d4 vs rc3 Adaptive MTP ===", flush=True)
    single_configs = [
        ("rc2_fixed_d3", RC2_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], None),
        ("rc2_fixed_d4", RC2_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], None),
        ("rc3_adaptive", RC3_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1"}),
    ]
    report["single_slot"] = {}
    for tag, bdir, extra, env in single_configs:
        report["single_slot"][tag] = run_single_slot_profile(tag, bdir, extra, env)

    print("\n=== 1.2: Concurrent 2x64K (-np 2 -c 131072) Mixed Serving: Adaptive CONC_CAP=2 vs CONC_CAP=3 vs Fixed d3 ===", flush=True)
    conc_configs = [
        ("rc2_2x64k_d3", RC2_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], None),
        ("rc3_2x64k_adapt_c2", RC3_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_ADAPTIVE_CONC_CAP": "2"}),
        ("rc3_2x64k_adapt_c3", RC3_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_ADAPTIVE_CONC_CAP": "3"}),
        ("rc3_2x64k_adapt_c4", RC3_BIN, ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_ADAPTIVE_CONC_CAP": "4"}),
    ]
    report["concurrent_2x64k"] = {}
    for tag, bdir, extra, env in conc_configs:
        report["concurrent_2x64k"][tag] = test_mixed_agent_serving(bdir, OUT_DIR, tag, 131072, 2, extra, extra_env=env)

    # Print comparison summary
    print("\n=== SUMMARY: Single-Slot Adaptive vs Fixed d3 ===", flush=True)
    d3 = report["single_slot"]["rc2_fixed_d3"]["cases"]
    d4 = report["single_slot"]["rc2_fixed_d4"]["cases"]
    ad = report["single_slot"]["rc3_adaptive"]["cases"]
    for cname in d3:
        t3, t4, ta = d3[cname]["median_tg"], d4[cname]["median_tg"], ad[cname]["median_tg"]
        pct = 100.0 * (ta - t3) / t3 if t3 > 0 else 0.0
        print(f"  {cname:22s}: d3={t3:6.2f} | d4={t4:6.2f} | adapt={ta:6.2f} ({pct:+5.2f}% vs d3)", flush=True)
    print(f"  GEOMEAN               : d3={report['single_slot']['rc2_fixed_d3']['geomean_tg']:6.2f} | d4={report['single_slot']['rc2_fixed_d4']['geomean_tg']:6.2f} | adapt={report['single_slot']['rc3_adaptive']['geomean_tg']:6.2f}", flush=True)

    out_path = os.path.join(OUT_DIR, "sprint3_adaptive_screen.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
