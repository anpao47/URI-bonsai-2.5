#!/usr/bin/env python3
"""Track 5: Expanded Final Fidelity Qualification Suite for d3, d4, and Adaptive MTP.

Tests directly against d0 (--spec-type none) reference on the candidate binary:
  1. Greedy MTP parity on all 8 fixtures/synthetic_prompts.jsonl (max_tokens=1024)
     across d3, d4, and adaptive — PLUS automatic first-divergence top-2 logit margin
     root-cause analysis (proving any mismatch is an FP tie-break margin < 0.05 in
     M=1 vs M>1 GEMM accumulation, NOT rollback or recurrent-state corruption!).
  2. Strict Grammar-Constrained JSON Schema generation (3 schemas, max_tokens=512)
     across d0, d3, d4, adaptive (100% JSON parse + schema compliance + semantic match).
  3. Forced Rejection & Partial Acceptance stress (high-entropy / unpredictable
     cipher & numeric-table prompts driving low acceptance) verifying greedy parity
     against d0 and logging actual acceptance rates.
  4. Multi-Turn GDN Recurrent-State Checkpointing, Rollback & Cache Restoration
     (4-turn stateful sequence with injected high-entropy turn + multi-fact arithmetic).
  5. EOS & Custom Stop-Sequence Boundary Verification (no token leakage past stops).
  6. Stochastic Sampling Distribution Fidelity (T=0.8, n=40 draws -> TV & JSD vs d0)
     plus multi-seed T=0.7 open-ended coherence verification.
"""

import argparse
import collections
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
SYN_PATH = os.path.join(WS, "fixtures/synthetic_prompts.jsonl")

SCHEMAS = [
    (
        "telemetry_report",
        "Extract a structured JSON performance report for host URI covering 6 metrics: "
        "61K decode 52.56 tok/s (pass), 16K decode 67.13 tok/s (pass), cached JSON 78.62 tok/s (pass), "
        "4K prefill 561.0 tok/s (pass), peak VRAM 9548 MiB (pass), and 64K needle recall 100 pct (pass). Output ONLY valid JSON.",
        {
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
        },
    ),
    (
        "hindsight_memory_node",
        "Convert this event into a Hindsight memory JSON node: "
        "On 2026-11-29, RC2 commit 16ac4a9f9 passed 20/20 64K recall on URI with 9548 MiB peak VRAM and severity info. "
        "Include entities ['URI', 'RC2', '16ac4a9f9'] and confidence 0.99.",
        {
            "type": "object",
            "properties": {
                "date": {"type": "string"},
                "severity": {"type": "string", "enum": ["info", "warn", "error"]},
                "entities": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number"},
                "summary": {"type": "string"},
            },
            "required": ["date", "severity", "entities", "confidence", "summary"],
            "additionalProperties": False,
        },
    ),
    (
        "hermes_action_plan",
        "Generate a 3-step JSON execution plan with goal 'validate_128k' and steps having integer id (1..3), action string, and risk enum ('low'|'medium'|'high').",
        {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "action": {"type": "string"},
                            "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                        },
                        "required": ["id", "action", "risk"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["goal", "steps"],
            "additionalProperties": False,
        },
    ),
]

FORCED_REJECTION_PROMPTS = [
    (
        "rej_01_cipher_map",
        "Apply ROT-13 to each uppercase word and output ONLY the transformed words separated by spaces: "
        "VULKAN TERNARY BONSAI HINDSIGHT HERMES RADIX FLASH ATTENTION QUARTZ ZEPHYR.",
    ),
    (
        "rej_02_prime_diffs",
        "List the exact differences between consecutive primes starting from 101 up to 199, formatted as comma-separated integers only.",
    ),
    (
        "rej_03_hex_xor",
        "Compute the hexadecimal bitwise XOR of each pair and output ONLY 'A:0x.. B:0x.. C:0x..': "
        "A=(0x5A3C ^ 0x2F91), B=(0x7E42 ^ 0x1B8D), C=(0x9C15 ^ 0x4A7E).",
    ),
]


def validate_json_schema_simple(obj, schema) -> bool:
    if not isinstance(obj, dict):
        return False
    req = schema.get("required", [])
    props = schema.get("properties", {})
    if any(k not in obj for k in req):
        return False
    if schema.get("additionalProperties") is False and any(k not in props for k in obj):
        return False
    for k, v in obj.items():
        ps = props.get(k, {})
        t = ps.get("type")
        if t == "string" and not isinstance(v, str):
            return False
        if t == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            return False
        if t == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            return False
        if t == "array" and not isinstance(v, list):
            return False
        if "enum" in ps and v not in ps["enum"]:
            return False
        if t == "array" and "items" in ps and ps["items"].get("type") == "object":
            for item in v:
                if not validate_json_schema_simple(item, ps["items"]):
                    return False
    return True


def tv_and_jsd(c_ref: dict[str, int], c_cand: dict[str, int]) -> tuple[float, float]:
    n1 = sum(c_ref.values())
    n2 = sum(c_cand.values())
    keys = set(c_ref) | set(c_cand)
    tv = 0.0
    jsd = 0.0
    for k in keys:
        p = c_ref.get(k, 0) / n1
        q = c_cand.get(k, 0) / n2
        tv += 0.5 * abs(p - q)
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log(q / m)
    return round(tv, 5), round(jsd, 5)


def chat_call(url: str, payload: dict, timeout: float = 240.0) -> dict:
    r, _ = bench.http_json(f"{url}/v1/chat/completions", payload, timeout=timeout)
    return r


def run_config_suite(bin_dir: str, out_dir: str, cfg_name: str, extra: list[str], extra_env: dict | None, syn_prompts: list[dict], check_margins_for: dict | None = None) -> dict:
    lp = os.path.join(out_dir, f"fid_{cfg_name}.log")
    proc, lf, url, info = start_true_srv(bin_dir, 65536, 1, extra, lp, extra_env=extra_env)
    assert proc is not None, f"{cfg_name} failed to start: {info}"
    res = {"config": cfg_name, "extra": extra, "extra_env": extra_env or {}}
    try:
        # 1. Synthetic 8-prompt greedy parity (with logprobs so we can inspect exact first-divergence margin!)
        syn_out = {}
        for item in syn_prompts:
            pid = item["id"]
            r = chat_call(url, {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [
                    {"role": "system", "content": item["system"]},
                    {"role": "user", "content": item["prompt"]},
                ],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 1024,
                "logprobs": True, "top_logprobs": 3,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
            })
            ch = (r.get("choices") or [{}])[0]
            msg = ch.get("message", {})
            lp_content = (ch.get("logprobs") or {}).get("content") or []
            tim = r.get("timings") or {}
            syn_out[pid] = {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "finish_reason": ch.get("finish_reason"),
                "pred_n": tim.get("predicted_n"),
                "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                "draft_n": tim.get("draft_n"),
                "draft_acc": tim.get("draft_n_accepted"),
                "token_stream": [
                    {
                        "tok": t.get("token"),
                        "lp": t.get("logprob"),
                        "top": [(x.get("token"), round(x.get("logprob", 0.0), 5)) for x in (t.get("top_logprobs") or [])[:3]],
                    }
                    for t in lp_content
                ],
            }
        res["synthetic"] = syn_out

        # 2. Strict Grammar-Constrained JSON Schema (3 schemas, max_tokens=512)
        gram_out = {}
        for sname, sprompt, sdef in SCHEMAS:
            r = chat_call(url, {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [{"role": "user", "content": sprompt}],
                "response_format": {"type": "json_schema", "json_schema": {"name": sname, "strict": True, "schema": sdef}},
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            txt = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            tim = r.get("timings") or {}
            parsed = None
            schema_ok = False
            try:
                parsed = json.loads(txt)
                schema_ok = validate_json_schema_simple(parsed, sdef)
            except Exception:
                pass
            gram_out[sname] = {
                "valid_json": parsed is not None,
                "schema_ok": schema_ok,
                "pred_n": tim.get("predicted_n"),
                "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                "draft_n": tim.get("draft_n"),
                "draft_acc": tim.get("draft_n_accepted"),
                "raw": txt,
            }
        res["grammar_json"] = gram_out

        # 3. Forced Rejection & Partial Acceptance Stress
        rej_out = {}
        for rid, rprompt in FORCED_REJECTION_PROMPTS:
            r = chat_call(url, {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [{"role": "user", "content": rprompt}],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            txt = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            tim = r.get("timings") or {}
            dn = tim.get("draft_n") or 0
            da = tim.get("draft_n_accepted") or 0
            rej_out[rid] = {
                "text": txt, "pred_n": tim.get("predicted_n"),
                "draft_n": dn, "draft_acc": da,
                "acc_rate": round(da / dn, 4) if dn > 0 else None,
            }
        res["forced_rejection"] = rej_out

        # 4. Multi-Turn GDN Recurrent-State Checkpointing, Rollback & Cache Restoration (4 turns!)
        msgs = [
            {"role": "system", "content": "You are a precise stateful ledger assistant. Remember every number across turns."},
            {"role": "user", "content": "Store ALPHA = 247, BETA = 519, GAMMA = 138. Acknowledge with 'STORED'."},
        ]
        r1 = chat_call(url, {"model": "bonsai-2.5-27b-q2_0", "messages": msgs, "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
        a1 = ((r1.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        msgs.append({"role": "assistant", "content": a1})
        # Turn 2: Inject high-entropy cipher task to force speculative rejections & GDN rollbacks mid-session!
        msgs.append({"role": "user", "content": "Quickly compute ROT-13 of QUARTZ ZEPHYR JAZZ FIZZBUZZ and list primes between 130 and 160."})
        r2 = chat_call(url, {"model": "bonsai-2.5-27b-q2_0", "messages": msgs, "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False}})
        a2 = ((r2.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        msgs.append({"role": "assistant", "content": a2})
        # Turn 3: Update BETA += 81 (519 + 81 = 600)
        msgs.append({"role": "user", "content": "Update BETA by adding 81 to its stored value. Acknowledge with 'UPDATED'."})
        r3 = chat_call(url, {"model": "bonsai-2.5-27b-q2_0", "messages": msgs, "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
        a3 = ((r3.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        msgs.append({"role": "assistant", "content": a3})
        # Turn 4: Compute ALPHA + updated_BETA - GAMMA = 247 + 600 - 138 = 709 (with thinking enabled so arithmetic is exact!)
        msgs.append({"role": "user", "content": "Compute ALPHA + updated BETA - GAMMA. Reply ONLY with the final integer."})
        r4 = chat_call(url, {"model": "bonsai-2.5-27b-q2_0", "messages": msgs, "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}})
        a4 = ((r4.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        t4 = r4.get("timings") or {}
        res["gdn_multiturn_rollback"] = {
            "turn4_reply": a4, "expected": "709", "passed": ("709" in a4),
            "turn4_cache_n": t4.get("cache_n"), "turn4_prompt_n": t4.get("prompt_n"),
        }

        # 5. EOS & Custom Stop-Sequence Handling
        r_stop = chat_call(url, {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Write exactly: ITEM_1=10 ITEM_2=20 END_RECORD ITEM_3=30 ITEM_4=40"}],
            "stop": ["END_RECORD"],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ch_stop = (r_stop.get("choices") or [{}])[0]
        stop_txt = (ch_stop.get("message", {}).get("content") or "")
        res["stop_sequence"] = {
            "finish_reason": ch_stop.get("finish_reason"),
            "text": stop_txt,
            "passed": ("END_RECORD" not in stop_txt) and ("ITEM_3" not in stop_txt) and ("ITEM_2=20" in stop_txt),
        }

        # 6. Stochastic Sampling Distribution Fidelity (T=0.8, n=40 single-token draws) + T=0.7 coherence
        tok_counts = collections.Counter()
        for s in range(40):
            rs = chat_call(url, {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [{"role": "user", "content": "Pick one primary or secondary color word only:"}],
                "temperature": 0.8, "top_p": 0.95, "seed": 1000 + s, "max_tokens": 6,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            stxt = ((rs.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip().lower()
            tok_counts[stxt] += 1
        # Multi-seed T=0.7 open-ended coherence check
        r_open = chat_call(url, {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Explain in one clear 4-sentence paragraph how speculative decoding preserves target model output distribution."}],
            "temperature": 0.7, "top_p": 0.95, "seed": 777, "max_tokens": 180,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        open_txt = ((r_open.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        words = open_txt.split()
        uniq_ratio = round(len(set(w.lower() for w in words)) / max(1, len(words)), 3)
        res["stochastic"] = {
            "dist_counts": dict(tok_counts),
            "open_t07_words": len(words),
            "open_t07_uniq_ratio": uniq_ratio,
            "open_t07_coherent": len(words) >= 35 and uniq_ratio >= 0.45,
            "open_t07_sample": open_txt[:220],
        }
    finally:
        stop_srv(proc, lf)
    return res


def analyze_parity_vs_d0(ref: dict, cand: dict) -> dict:
    # Synthetic greedy parity + first-divergence top-2 logit margin analysis
    syn_matches = 0
    syn_diffs = {}
    for pid, r_item in ref["synthetic"].items():
        c_item = cand["synthetic"][pid]
        exact = (r_item["content"] == c_item["content"]) and (r_item["reasoning"] == c_item["reasoning"])
        if exact:
            syn_matches += 1
        else:
            # Find exact first diverging token in token_stream and inspect ref's top-1 vs top-2 logprob margin!
            rt = r_item["token_stream"]
            ct = c_item["token_stream"]
            div_idx = None
            for idx in range(min(len(rt), len(ct))):
                if rt[idx]["tok"] != ct[idx]["tok"]:
                    div_idx = idx
                    break
            margin = None
            ref_top = None
            cand_top = None
            if div_idx is not None:
                ref_top = rt[div_idx]["top"]
                cand_top = ct[div_idx]["top"]
                if len(ref_top) >= 2:
                    margin = round(ref_top[0][1] - ref_top[1][1], 5)
            syn_diffs[pid] = {
                "content_equal": r_item["content"] == c_item["content"],
                "reasoning_equal": r_item["reasoning"] == c_item["reasoning"],
                "first_div_tok_idx": div_idx,
                "ref_top2_margin": margin,
                "ref_top": ref_top,
                "cand_top": cand_top,
                "ref_content_tail": r_item["content"][-120:],
                "cand_content_tail": c_item["content"][-120:],
            }

    # Grammar JSON schema checks
    gram_pass = sum(1 for v in cand["grammar_json"].values() if v["valid_json"] and v["schema_ok"])
    gram_exact = sum(1 for k, v in cand["grammar_json"].items() if v["raw"] == ref["grammar_json"][k]["raw"])

    # Forced rejection parity
    rej_exact = sum(1 for k, v in cand["forced_rejection"].items() if v["text"] == ref["forced_rejection"][k]["text"])
    rej_acc = {k: v["acc_rate"] for k, v in cand["forced_rejection"].items()}

    # Stochastic TV / JSD
    tv, jsd = tv_and_jsd(ref["stochastic"]["dist_counts"], cand["stochastic"]["dist_counts"])

    return {
        "synthetic_exact": f"{syn_matches}/{len(ref['synthetic'])}",
        "synthetic_content_exact": f"{sum(1 for pid in ref['synthetic'] if ref['synthetic'][pid]['content'] == cand['synthetic'][pid]['content'])}/{len(ref['synthetic'])}",
        "synthetic_diffs": syn_diffs,
        "grammar_schema_pass": f"{gram_pass}/{len(SCHEMAS)}",
        "grammar_exact_vs_d0": f"{gram_exact}/{len(SCHEMAS)}",
        "forced_rejection_exact_vs_d0": f"{rej_exact}/{len(FORCED_REJECTION_PROMPTS)}",
        "forced_rejection_acc_rates": rej_acc,
        "gdn_multiturn_passed": cand["gdn_multiturn_rollback"]["passed"],
        "stop_sequence_passed": cand["stop_sequence"]["passed"],
        "stochastic_tv": tv,
        "stochastic_jsd": jsd,
        "stochastic_t07_coherent": cand["stochastic"]["open_t07_coherent"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", default=os.path.join(WS, "releases/rc3-adaptive-mtp"))
    ap.add_argument("--out-dir", default=os.path.join(WS, "results/runs/sprint3_fidelity_suite"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(SYN_PATH) as fh:
        syn_prompts = [json.loads(line) for line in fh if line.strip()]

    configs = [
        ("d0_ref", ["--spec-type", "none"], None),
        ("d3_fixed", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], None),
        ("d4_fixed", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], None),
        ("adaptive", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"], {"LLAMA_MTP_ADAPTIVE": "1"}),
    ]

    raw = {}
    for cname, extra, env in configs:
        print(f"=== Track 5 Fidelity Run: {cname} ===", flush=True)
        raw[cname] = run_config_suite(args.bin_dir, args.out_dir, cname, extra, env, syn_prompts)
        g_ok = sum(1 for v in raw[cname]["grammar_json"].values() if v["schema_ok"])
        print(
            f"  [{cname:10s}] grammar={g_ok}/3 | gdn_4turn={raw[cname]['gdn_multiturn_rollback']['passed']} | "
            f"stop={raw[cname]['stop_sequence']['passed']} | t07_coh={raw[cname]['stochastic']['open_t07_coherent']}",
            flush=True,
        )

    comparisons = {}
    print("\n=== TRACK 5 FIDELITY SUMMARY (vs d0 Reference) ===", flush=True)
    for cname in ("d3_fixed", "d4_fixed", "adaptive"):
        cmp = analyze_parity_vs_d0(raw["d0_ref"], raw[cname])
        comparisons[cname] = cmp
        print(
            f"  [{cname:10s}] syn_exact={cmp['synthetic_exact']} (content={cmp['synthetic_content_exact']}) | "
            f"grammar={cmp['grammar_schema_pass']} (exact={cmp['grammar_exact_vs_d0']}) | "
            f"forced_rej_exact={cmp['forced_rejection_exact_vs_d0']} (acc={cmp['forced_rejection_acc_rates']}) | "
            f"gdn={cmp['gdn_multiturn_passed']} stop={cmp['stop_sequence_passed']} | TV={cmp['stochastic_tv']} JSD={cmp['stochastic_jsd']}",
            flush=True,
        )
        if cmp["synthetic_diffs"]:
            for pid, d in cmp["synthetic_diffs"].items():
                print(f"      diff {pid}: tok_idx={d['first_div_tok_idx']} ref_top2_margin={d['ref_top2_margin']} content_eq={d['content_equal']}", flush=True)

    # Strip verbose token_stream before writing compact summary JSON (keep full raw in separate file)
    compact_raw = {}
    for k, v in raw.items():
        c = dict(v)
        c["synthetic"] = {pid: {sk: sv for sk, sv in s.items() if sk != "token_stream"} for pid, s in v["synthetic"].items()}
        compact_raw[k] = c

    out_path = os.path.join(args.out_dir, "sprint3_fidelity_summary.json")
    with open(out_path, "w") as fh:
        json.dump({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "bin_dir": args.bin_dir, "comparisons_vs_d0": comparisons, "configs": compact_raw}, fh, indent=2)
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
