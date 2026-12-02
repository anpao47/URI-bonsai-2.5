#!/usr/bin/env python3
"""Phase 1 harmless structured tool-call & tool-result follow-up qualification.

Tests:
  1. Direct OpenAI-compatible 2-turn tool call + tool-result follow-up on the isolated server
     (verifying exact tool name, JSON schema validity, argument equality, and final answer).
  2. End-to-end invocation through the actual Hermes launcher pointed at the isolated test endpoint
     (without touching production Hermes config, installed loopback service, or credentials).
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from uri_phase1_bench import IsolatedLlamaServer, http_json, load_config, sha256_file  # noqa: E402


def validate_tool_call_response(resp: dict, fixture: dict) -> dict:
    expected = fixture["expected_tool_call"]
    choices = resp.get("choices") or []
    msg = choices[0].get("message", {}) if choices else {}
    tool_calls = msg.get("tool_calls") or []

    errors = []
    parsed_args = None
    actual_name = None
    call_id = None

    if len(tool_calls) != 1:
        errors.append(f"Expected exactly 1 tool_call, got {len(tool_calls)}")
    else:
        tc = tool_calls[0]
        call_id = tc.get("id") or "call_syn_001"
        fn = tc.get("function") or {}
        actual_name = fn.get("name")
        if actual_name != expected["name"]:
            errors.append(f"Tool name mismatch: expected {expected['name']}, got {actual_name}")
        raw_args = fn.get("arguments", "")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            errors.append(f"Tool arguments invalid JSON: {exc}")
        if isinstance(parsed_args, dict):
            req = expected["required_args"]
            for k, v in req.items():
                if parsed_args.get(k) != v:
                    errors.append(f"Arg '{k}' mismatch: expected {v!r}, got {parsed_args.get(k)!r}")
            extra = set(parsed_args.keys()) - set(req.keys())
            if extra:
                errors.append(f"Unexpected extra arguments violating additionalProperties=false: {sorted(extra)}")
        elif parsed_args is not None:
            errors.append(f"Tool arguments must be JSON object, got {type(parsed_args).__name__}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "tool_call_id": call_id,
        "actual_name": actual_name,
        "parsed_args": parsed_args,
        "assistant_message": msg,
    }


def run_two_turn_api_tool_test(base_url: str, cfg: dict[str, str], fixture: dict) -> dict:
    messages = [
        {"role": "system", "content": fixture["system_prompt"]},
        {"role": "user", "content": fixture["user_prompt"]},
    ]
    turn1_req = {
        "model": "bonsai-2.5-27b-q2_0",
        "messages": messages,
        "tools": fixture["tools"],
        "tool_choice": "auto",
        "temperature": float(cfg["TIMING_TEMPERATURE"]),
        "top_p": float(cfg["TIMING_TOP_P"]),
        "top_k": int(cfg["TIMING_TOP_K"]),
        "min_p": float(cfg["TIMING_MIN_P"]),
        "seed": int(cfg["TIMING_SEED"]),
        "max_tokens": 512,
    }
    turn1_resp, t1_ms = http_json(f"{base_url}/v1/chat/completions", turn1_req)
    t1_check = validate_tool_call_response(turn1_resp, fixture)

    turn2_result = {"ran": False, "passed": False, "missing_substrings": fixture["expected_followup_substrings"]}
    if t1_check["passed"]:
        followup_messages = list(messages)
        followup_messages.append(t1_check["assistant_message"])
        followup_messages.append(
            {
                "role": "tool",
                "tool_call_id": t1_check["tool_call_id"],
                "name": fixture["expected_tool_call"]["name"],
                "content": json.dumps(fixture["synthetic_tool_result"]),
            }
        )
        turn2_req = {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": followup_messages,
            "tools": fixture["tools"],
            "temperature": float(cfg["TIMING_TEMPERATURE"]),
            "top_p": float(cfg["TIMING_TOP_P"]),
            "top_k": int(cfg["TIMING_TOP_K"]),
            "min_p": float(cfg["TIMING_MIN_P"]),
            "seed": int(cfg["TIMING_SEED"]),
            "max_tokens": 512,
        }
        turn2_resp, t2_ms = http_json(f"{base_url}/v1/chat/completions", turn2_req)
        choices = turn2_resp.get("choices") or []
        final_text = (choices[0].get("message", {}).get("content") or "") if choices else ""
        missing = [sub for sub in fixture["expected_followup_substrings"] if sub not in final_text]
        turn2_result = {
            "ran": True,
            "passed": len(missing) == 0,
            "latency_ms": round(t2_ms, 2),
            "final_text": final_text,
            "missing_substrings": missing,
            "raw_response": turn2_resp,
        }

    return {
        "turn1_latency_ms": round(t1_ms, 2),
        "turn1_check": t1_check,
        "turn1_raw_response": turn1_resp,
        "turn2_followup": turn2_result,
        "end_to_end_passed": bool(t1_check["passed"] and turn2_result["passed"]),
    }


def run_hermes_launcher_check(base_url: str, cfg: dict[str, str], fixture: dict) -> dict:
    cmd_tpl = cfg.get("HERMES_LAUNCHER_CMD", "").strip()
    if not cmd_tpl:
        return {
            "executed": False,
            "passed": None,
            "note": "HERMES_LAUNCHER_CMD not set in config/uri_local.env. Configure the actual Hermes launcher command pointing at {BASE_URL} to complete full Hermes client qualification.",
        }

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(fixture["hermes_launcher_prompt"])
        prompt_file = tf.name

    try:
        rendered = cmd_tpl.format(
            BASE_URL=f"{base_url}/v1",
            PROMPT_FILE=prompt_file,
            PROMPT=fixture["hermes_launcher_prompt"],
        )
        env = os.environ.copy()
        # Override base URL via standard env vars as well so Hermes targets isolated test port only
        env["OPENAI_BASE_URL"] = f"{base_url}/v1"
        env["OPENAI_API_BASE"] = f"{base_url}/v1"
        res = subprocess.run(shlex.split(rendered), capture_output=True, text=True, timeout=300, env=env)
        return {
            "executed": True,
            "command": rendered,
            "returncode": res.returncode,
            "passed": res.returncode == 0 and bool(res.stdout.strip()),
            "stdout": res.stdout,
            "stderr": res.stderr,
        }
    finally:
        try:
            os.remove(prompt_file)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 harmless Hermes + structured tool-call qualification")
    parser.add_argument("--env", default="config/phase1_baseline.env")
    parser.add_argument("--local-env", default="config/uri_local.env")
    parser.add_argument("--fixture", default="fixtures/tool_call_harmless.json")
    parser.add_argument("--label", required=True)
    parser.add_argument("--bin-dir", default=None)
    parser.add_argument("--auto-start", action="store_true", help="Launch isolated llama-server automatically")
    parser.add_argument("--skip-sha-verify", action="store_true")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.env, args.local_env)
    fixture = json.load(open(args.fixture, "r"))
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.skip_sha_verify:
        actual = sha256_file(cfg["MODEL_PATH"])
        if actual != cfg["MODEL_SHA256"]:
            raise RuntimeError(f"Model SHA-256 mismatch: expected {cfg['MODEL_SHA256']}, got {actual}")

    base_url = f"http://{cfg['TEST_HOST']}:{cfg['TEST_PORT']}"

    def _execute():
        api_res = run_two_turn_api_tool_test(base_url, cfg, fixture)
        hermes_res = run_hermes_launcher_check(base_url, cfg, fixture)
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "label": args.label,
            "fixture_id": fixture["fixture_id"],
            "model_sha256": cfg["MODEL_SHA256"],
            "reasoning_effort": cfg["REASONING_EFFORT"],
            "two_turn_structured_tool_test": api_res,
            "hermes_launcher_check": hermes_res,
        }

    if args.auto_start:
        if not args.bin_dir:
            parser.error("--bin-dir is required with --auto-start")
        log_path = os.path.join(args.out_dir, f"server_{args.label}.log")
        with IsolatedLlamaServer(cfg, args.bin_dir, log_path):
            report = _execute()
    else:
        report = _execute()

    out_path = os.path.join(args.out_dir, f"tool_qual_{args.label}.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)

    print(
        json.dumps(
            {
                "label": args.label,
                "two_turn_api_passed": report["two_turn_structured_tool_test"]["end_to_end_passed"],
                "hermes_launcher_executed": report["hermes_launcher_check"]["executed"],
                "hermes_launcher_passed": report["hermes_launcher_check"]["passed"],
                "report_path": out_path,
            },
            indent=2,
        )
    )
    return 0 if report["two_turn_structured_tool_test"]["end_to_end_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
