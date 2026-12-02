#!/usr/bin/env python3
"""Phase N7.2: Expanded Deterministic & Stochastic Fidelity Qualification for RC4 Candidate.

Validates RC4 candidate (Adaptive MTP v3 + compact 64K draft vocab) directly against non-MTP control (d0):
  1. Exact greedy parity across all 8 prompts (JSON free, JSON schema, Hermes tool call [normalized tool_calls
     stripping random call_uuid], Python code, math reasoning, multilingual CJK/EU, rare identifiers, stop sequence).
  2. 4-turn stateful GDN recurrent rollback parity (identical turn-by-turn outputs under cache_prompt=True).
  3. Forced speculative rejection (strict grammar + unexpected stop tokens).
  4. Expanded multi-prompt, multi-temperature stochastic distribution fidelity (Leviathan lossless check):
     - 3 distinct prompts x 3 temperatures (T=0.6, T=0.8, T=1.0), n=60 draws each -> TV & JSD vs d0.
     - Grammar-constrained stochastic (strict JSON schema at T=0.8, n=40 draws) -> TV & JSD + 100% valid JSON.
"""

import argparse
import collections
import json
import os
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
import uri_sprint4_n2_draft_vocab as n2  # noqa: E402
from uri_sprint3_adaptive_screen import JSON_SCHEMA  # noqa: E402
from uri_sprint3_fidelity_suite import tv_and_jsd  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT_DIR = os.path.join(WS, "results/runs/sprint4_n7_fidelity")
os.makedirs(OUT_DIR, exist_ok=True)


def extract_canonical(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    tc = msg.get("tool_calls")
    if tc:
        norm = [{"type": t.get("type"), "function": t.get("function")} for t in tc]
        return json.dumps({"content": msg.get("content") or "", "tool_calls": norm}, sort_keys=True)
    return msg.get("content") or ""


def collect_suite(bin_dir: str, tag: str, extra: list[str], env: dict | None) -> dict:
    lp = os.path.join(OUT_DIR, f"srv_{tag}.log")
    proc, lf, url, info = start_true_srv(bin_dir, 65536, 1, extra, lp, extra_env=env)
    assert proc is not None, f"{tag} start failed: {info}"
    out = {"tag": tag, "greedy": {}, "gdn_4turn": [], "stop_test": "", "stochastic": {}, "grammar_stoch": {}}
    try:
        time.sleep(0.3)
        # 1. Greedy 7 prompts (skip stochastic_open_T07)
        for cname, pl in n2.build_n2_workloads():
            if pl.get("temperature", 0.0) > 0:
                continue
            r, _ = bench.http_json(f"{url}/v1/chat/completions", dict(pl), timeout=240.0)
            out["greedy"][cname] = extract_canonical(r)

        # Stop sequence & forced rejection
        r_stop, _ = bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Count from 1 to 20 separated by commas, then write STOP_NOW and continue to 30."}],
            "stop": ["STOP_NOW"],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 160, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=180.0)
        out["stop_test"] = extract_canonical(r_stop)

        # 2. 4-turn GDN recurrent-state continuity (cache_prompt=True)
        msgs = [{"role": "system", "content": "You are a precise counter. Answer concisely."}]
        for turn_q in [
            "Remember the code ALPHA-991 and reply OK.",
            "Remember the number 427 and reply OK.",
            "What is the code and number? Reply as JSON.",
            "Add 13 to the number and repeat both.",
        ]:
            msgs.append({"role": "user", "content": turn_q})
            r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0", "messages": msgs,
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 64, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=180.0)
            ans = extract_canonical(r)
            out["gdn_4turn"].append(ans)
            msgs.append({"role": "assistant", "content": ans})

        # 3. Expanded stochastic distribution fidelity (3 prompts x 3 temps x n=60)
        stoch_prompts = [
            ("color_word", "Pick one primary or secondary color name (one word only)."),
            ("digit_pick", "Output a single digit from 1 to 9 and nothing else."),
            ("fruit_pick", "Name one common fruit in a single lowercase word."),
        ]
        for sp_name, sp_txt in stoch_prompts:
            for temp in (0.6, 0.8, 1.0):
                cnt = collections.Counter()
                for s in range(60):
                    r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": sp_txt}],
                        "temperature": temp, "top_p": 0.95, "seed": 5000 + s, "max_tokens": 6, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }, timeout=120.0)
                    tok = extract_canonical(r).strip().lower().split()[0] if extract_canonical(r).strip() else "<empty>"
                    cnt[tok] += 1
                out["stochastic"][f"{sp_name}_T{temp}"] = dict(cnt)

        # 4. Grammar-constrained stochastic (n=40 at T=0.8)
        g_cnt = collections.Counter()
        g_valid = 0
        mini_schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["pass", "warn", "fail"]},
                "priority": {"type": "integer", "enum": [1, 2, 3]},
            },
            "required": ["status", "priority"],
            "additionalProperties": False,
        }
        for s in range(40):
            r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [{"role": "user", "content": "Emit a random diagnostic status JSON object."}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "diag", "strict": True, "schema": mini_schema}},
                "temperature": 0.8, "top_p": 0.95, "seed": 8000 + s, "max_tokens": 24, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=120.0)
            txt = extract_canonical(r).strip()
            try:
                obj = json.loads(txt)
                g_valid += 1
                g_cnt[f"{obj['status']}:{obj['priority']}"] += 1
            except Exception:
                g_cnt["<invalid>"] += 1
        out["grammar_stoch"] = {"valid": g_valid, "total": 40, "counts": dict(g_cnt)}
        return out
    finally:
        stop_srv(proc, lf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rc4-bin", default=os.path.join(WS, "releases/rc4-combined"))
    ap.add_argument("--draft-vocab-map", default=os.path.join(WS, "config/draft_vocab/draft_vocab_64k.bin"))
    args = ap.parse_args()

    print("=== Phase N7.2: Expanded Deterministic & Stochastic Fidelity Qualification ===", flush=True)
    d0 = collect_suite(args.rc4_bin, "rc4_d0_control", [], None)
    rc4 = collect_suite(
        args.rc4_bin, "rc4_adapt_64k",
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        {"LLAMA_MTP_ADAPTIVE": "1", "LLAMA_MTP_DRAFT_VOCAB_MAP": args.draft_vocab_map},
    )

    greedy_cmp = {}
    for k in d0["greedy"]:
        greedy_cmp[k] = (d0["greedy"][k] == rc4["greedy"][k])
    stop_ok = (d0["stop_test"] == rc4["stop_test"]) and ("STOP_NOW" not in rc4["stop_test"])
    gdn_ok = (d0["gdn_4turn"] == rc4["gdn_4turn"])

    stoch_cmp = {}
    for k in d0["stochastic"]:
        tv, jsd = tv_and_jsd(d0["stochastic"][k], rc4["stochastic"][k])
        stoch_cmp[k] = {"tv": round(tv, 5), "jsd": round(jsd, 5), "d0": d0["stochastic"][k], "rc4": rc4["stochastic"][k]}
    g_tv, g_jsd = tv_and_jsd(d0["grammar_stoch"]["counts"], rc4["grammar_stoch"]["counts"])

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rc4_bin": args.rc4_bin,
        "draft_vocab_map": args.draft_vocab_map,
        "greedy_parity": greedy_cmp,
        "greedy_pass_count": sum(1 for v in greedy_cmp.values() if v),
        "greedy_total": len(greedy_cmp),
        "stop_sequence_parity": stop_ok,
        "gdn_4turn_parity": gdn_ok,
        "stochastic_parity": stoch_cmp,
        "grammar_stochastic": {
            "d0_valid": d0["grammar_stoch"]["valid"],
            "rc4_valid": rc4["grammar_stoch"]["valid"],
            "tv": round(g_tv, 5),
            "jsd": round(g_jsd, 5),
            "d0_counts": d0["grammar_stoch"]["counts"],
            "rc4_counts": rc4["grammar_stoch"]["counts"],
        },
    }
    p = os.path.join(OUT_DIR, "sprint4_n7_fidelity_expanded.json")
    with open(p, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Greedy parity: {summary['greedy_pass_count']}/{summary['greedy_total']} ({greedy_cmp})", flush=True)
    print(f"  Stop sequence parity: {stop_ok} | 4-turn GDN parity: {gdn_ok}", flush=True)
    for k, v in stoch_cmp.items():
        print(f"  Stochastic {k:18s}: TV={v['tv']:.5f} JSD={v['jsd']:.5f}", flush=True)
    print(f"  Grammar stoch (T=0.8, n=40): valid={rc4['grammar_stoch']['valid']}/40 TV={g_tv:.5f} JSD={g_jsd:.5f}", flush=True)
    print(f"Saved: {p}", flush=True)


if __name__ == "__main__":
    main()
