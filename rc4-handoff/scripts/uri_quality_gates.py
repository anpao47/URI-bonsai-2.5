#!/usr/bin/env python3
"""Phase 1 quality gates: deterministic greedy parity, 64K-headroom synthetic needle recall (with Wilson 95% CI), and perplexity wrapper."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from uri_phase1_bench import IsolatedLlamaServer, http_json, load_config, sha256_file, tokenize_len  # noqa: E402


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def run_greedy_parity(base_url: str, cfg: dict[str, str], prompts_path: str, max_tokens: int = 256) -> list[dict]:
    records = []
    with open(prompts_path, "r") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            req = {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [
                    {"role": "system", "content": item["system"]},
                    {"role": "user", "content": item["prompt"]},
                ],
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "min_p": 0.0,
                "seed": int(cfg["TIMING_SEED"]),
                "max_tokens": max_tokens,
            }
            resp, dt_ms = http_json(f"{base_url}/v1/chat/completions", req)
            msg = (resp.get("choices") or [{}])[0].get("message", {})
            content = (msg.get("content") or "").strip()
            records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "latency_ms": round(dt_ms, 2),
                    "content": content,
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "usage": resp.get("usage"),
                }
            )
    return records


def compare_against_oracle(candidate_records: list[dict], oracle_path: str) -> dict:
    oracle_data = json.load(open(oracle_path, "r"))
    oracle_map = {r["id"]: r for r in oracle_data["records"]}
    matches = 0
    diffs = []
    for rec in candidate_records:
        ref = oracle_map.get(rec["id"])
        if not ref:
            continue
        if rec["content"] == ref["content"]:
            matches += 1
        else:
            diffs.append(
                {
                    "id": rec["id"],
                    "oracle_content": ref["content"],
                    "candidate_content": rec["content"],
                }
            )
    total = len(candidate_records)
    return {
        "oracle_path": oracle_path,
        "total": total,
        "exact_matches": matches,
        "exact_match_rate": round(matches / total, 4) if total else 0.0,
        "wilson_95_ci": wilson_ci_95(matches, total),
        "diffs": diffs,
    }


def run_needle_recall(base_url: str, cfg: dict[str, str], spec_path: str, max_tokens: int = 128) -> dict:
    spec = json.load(open(spec_path, "r"))
    ctx_size = int(cfg["CTX_SIZE"])
    headroom = int(spec["reserved_headroom_tokens"])
    filler = spec["filler_sentence"] + "\n"
    filler_toks = max(1, tokenize_len(base_url, filler))

    cases = []
    passed = 0
    for depth in spec["depths_tokens"]:
        safe_depth = min(int(depth), ctx_size - headroom)
        for pos in spec["needle_positions"]:
            batch_id = f"D{safe_depth}-P{int(pos * 100)}"
            secret = f"TOK-{hashlib.sha256(batch_id.encode()).hexdigest()[:10].upper()}"
            needle = spec["needle_template"].format(batch_id=batch_id, secret_code=secret) + "\n"
            question = "\n" + spec["question_template"].format(batch_id=batch_id)
            overhead = tokenize_len(base_url, needle + question) + 64
            filler_budget = max(1, safe_depth - overhead)
            total_lines = max(2, filler_budget // filler_toks)
            before_n = max(1, int(total_lines * float(pos)))
            after_n = max(1, total_lines - before_n)
            prompt = (filler * before_n) + needle + (filler * after_n) + question
            actual_toks = tokenize_len(base_url, prompt)

            req = {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [
                    {"role": "system", "content": "Extract the exact verification token requested. Reply with only the token."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "min_p": 0.0,
                "seed": int(cfg["TIMING_SEED"]),
                "max_tokens": max_tokens,
            }
            resp, dt_ms = http_json(f"{base_url}/v1/chat/completions", req, timeout=900.0)
            answer = ((resp.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            ok = secret in answer
            if ok:
                passed += 1
            cases.append(
                {
                    "batch_id": batch_id,
                    "target_depth": safe_depth,
                    "actual_prompt_tokens": actual_toks,
                    "headroom_tokens": ctx_size - actual_toks,
                    "needle_position": pos,
                    "expected_secret": secret,
                    "answer": answer,
                    "passed": ok,
                    "latency_ms": round(dt_ms, 2),
                }
            )

    total = len(cases)
    return {
        "spec_id": spec["spec_id"],
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "wilson_95_ci": wilson_ci_95(passed, total),
        "statistical_caveat": spec["statistical_caveat"],
        "cases": cases,
    }


def run_perplexity(cfg: dict[str, str], bin_dir: str, out_dir: str, label: str) -> dict:
    corpus = cfg.get("PPL_CORPUS_PATH", "").strip()
    if not corpus or not os.path.isfile(corpus):
        return {
            "executed": False,
            "note": "PPL_CORPUS_PATH not configured or file missing. Provide a public/synthetic corpus (e.g., wikitext-2 wiki.test.raw) in config/uri_local.env.",
        }
    ppl_bin = os.path.join(bin_dir, "llama-perplexity")
    if not os.path.isfile(ppl_bin):
        return {"executed": False, "note": f"llama-perplexity binary not found at {ppl_bin}"}

    cmd = [
        ppl_bin,
        "-m", cfg["MODEL_PATH"],
        "-f", corpus,
        "-ngl", str(cfg["GPU_LAYERS"]),
        "-c", "512",
        "-ctk", cfg["CACHE_TYPE_K"],
        "-ctv", cfg["CACHE_TYPE_V"],
        "-fa", cfg["FLASH_ATTN"],
        "-b", str(cfg["BATCH_SIZE"]),
        "-ub", str(cfg["UBATCH_SIZE"]),
        "--chunks", "20",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    raw_log = os.path.join(out_dir, f"perplexity_{label}.log")
    with open(raw_log, "w") as fh:
        fh.write(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", res.stdout + "\n" + res.stderr)
    return {
        "executed": True,
        "returncode": res.returncode,
        "ppl": float(m.group(1)) if m else None,
        "ppl_stderr": float(m.group(2)) if m else None,
        "log_path": raw_log,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 quality gates (parity, 64K needle recall, perplexity)")
    parser.add_argument("--env", default="config/phase1_baseline.env")
    parser.add_argument("--local-env", default="config/uri_local.env")
    parser.add_argument("--prompts", default="fixtures/synthetic_prompts.jsonl")
    parser.add_argument("--needle-spec", default="fixtures/needle_recall_spec.json")
    parser.add_argument("--label", required=True)
    parser.add_argument("--bin-dir", default=None)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--save-oracle", default=None)
    parser.add_argument("--compare-oracle", default=None)
    parser.add_argument("--skip-needle", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--skip-sha-verify", action="store_true")
    parser.add_argument("--parity-max-tokens", type=int, default=256)
    parser.add_argument("--needle-max-tokens", type=int, default=128)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.env, args.local_env)
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.skip_sha_verify:
        actual = sha256_file(cfg["MODEL_PATH"])
        if actual != cfg["MODEL_SHA256"]:
            raise RuntimeError(f"Model SHA-256 mismatch: expected {cfg['MODEL_SHA256']}, got {actual}")

    base_url = f"http://{cfg['TEST_HOST']}:{cfg['TEST_PORT']}"

    def _run_online_gates():
        parity_recs = run_greedy_parity(base_url, cfg, args.prompts, max_tokens=args.parity_max_tokens)
        if args.save_oracle:
            os.makedirs(os.path.dirname(args.save_oracle) or ".", exist_ok=True)
            with open(args.save_oracle, "w") as fh:
                json.dump(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "label": args.label,
                        "model_sha256": cfg["MODEL_SHA256"],
                        "reasoning_effort": cfg["REASONING_EFFORT"],
                        "parity_max_tokens": args.parity_max_tokens,
                        "records": parity_recs,
                    },
                    fh,
                    indent=2,
                )
        parity_cmp = compare_against_oracle(parity_recs, args.compare_oracle) if args.compare_oracle else None
        needle_res = None if args.skip_needle else run_needle_recall(base_url, cfg, args.needle_spec, max_tokens=args.needle_max_tokens)
        return parity_recs, parity_cmp, needle_res

    if args.auto_start:
        if not args.bin_dir:
            parser.error("--bin-dir is required with --auto-start")
        log_path = os.path.join(args.out_dir, f"server_{args.label}.log")
        with IsolatedLlamaServer(cfg, args.bin_dir, log_path):
            parity_recs, parity_cmp, needle_res = _run_online_gates()
    else:
        parity_recs, parity_cmp, needle_res = _run_online_gates()

    ppl_res = None
    if not args.skip_ppl and args.bin_dir:
        ppl_res = run_perplexity(cfg, args.bin_dir, args.out_dir, args.label)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "model_sha256": cfg["MODEL_SHA256"],
        "greedy_parity_records": parity_recs,
        "greedy_parity_comparison": parity_cmp,
        "needle_recall_64k_headroom": needle_res,
        "perplexity": ppl_res,
    }
    out_path = os.path.join(args.out_dir, f"quality_gates_{args.label}.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)

    print(
        json.dumps(
            {
                "label": args.label,
                "parity_comparison": None if not parity_cmp else {
                    "exact_matches": parity_cmp["exact_matches"],
                    "total": parity_cmp["total"],
                    "wilson_95_ci": parity_cmp["wilson_95_ci"],
                },
                "needle_recall": None if not needle_res else {
                    "passed": needle_res["passed_cases"],
                    "total": needle_res["total_cases"],
                    "wilson_95_ci": needle_res["wilson_95_ci"],
                },
                "perplexity": ppl_res,
                "report_path": out_path,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
