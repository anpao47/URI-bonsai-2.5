#!/usr/bin/env python3
"""Phase 1 benchmark runner for Ternary Bonsai 2.5 27B on URI (Mesa RADV Vulkan).

Pins commit, model SHA-256, exact URI flags, fixed reasoning & sampling settings,
startup + workload peak VRAM/GTT (via amdgpu sysfs), cold vs cached TTFT,
and prefill/decode tok/s across depths with explicit 64K generation headroom.
Supports matched interleaved warm A/B runs (--ab-mode).
"""

import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from uri_vram_monitor import SysfsMemoryPoller  # noqa: E402


def parse_env_file(path: str) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path or not os.path.isfile(path):
        return env
    with open(path, "r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            env[k] = v
    return env


def load_config(base_env: str, local_env: str | None) -> dict[str, str]:
    cfg = parse_env_file(base_env)
    if local_env:
        cfg.update(parse_env_file(local_env))
    return cfg


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_port_free(host: str, port: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        if s.connect_ex((host, port)) == 0:
            raise RuntimeError(
                f"Port {host}:{port} is already in use. Do not touch the installed loopback service; pick an isolated TEST_PORT."
            )
    finally:
        s.close()


def http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(body), dt_ms


def http_stream_chat(url: str, payload: dict, timeout: float = 600.0) -> dict:
    """Streams an OpenAI-compatible /v1/chat/completions call to capture client-observed TTFT and raw timings."""
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.perf_counter()
    ttft_ms = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings = None
    usage = None
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            chunk_count += 1
            if "timings" in chunk and chunk["timings"]:
                timings = chunk["timings"]
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "client_ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "client_total_ms": round(total_ms, 2),
        "chunks": chunk_count,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "timings": timings,
        "usage": usage,
    }


def build_server_cmd(cfg: dict[str, str], bin_dir: str) -> list[str]:
    server_bin = os.path.join(bin_dir, "llama-server")
    if not os.path.isfile(server_bin):
        raise FileNotFoundError(f"llama-server not found at {server_bin}")
    cmd = [
        server_bin,
        "-m", cfg["MODEL_PATH"],
        "--host", cfg["TEST_HOST"],
        "--port", str(cfg["TEST_PORT"]),
        "-ngl", str(cfg["GPU_LAYERS"]),
        "-np", str(cfg["N_PARALLEL"]),
        "-c", str(cfg["CTX_SIZE"]),
        "-ctk", cfg["CACHE_TYPE_K"],
        "-ctv", cfg["CACHE_TYPE_V"],
        "-fa", cfg["FLASH_ATTN"],
        "-b", str(cfg["BATCH_SIZE"]),
        "-ub", str(cfg["UBATCH_SIZE"]),
    ]
    if cfg.get("ENABLE_JINJA", "1") == "1":
        cmd.append("--jinja")
    reasoning_effort = cfg.get("REASONING_EFFORT", "").strip()
    if reasoning_effort:
        cmd.extend(["--chat-template-kwargs", json.dumps({"reasoning_effort": reasoning_effort})])
    # Explicitly ensure no vision / no MTP flags are passed in Phase 1
    return cmd


class IsolatedLlamaServer:
    def __init__(self, cfg: dict[str, str], bin_dir: str, log_path: str):
        self.cfg = cfg
        self.bin_dir = bin_dir
        self.log_path = log_path
        self.proc = None
        self.cmd = build_server_cmd(cfg, bin_dir)
        self.base_url = f"http://{cfg['TEST_HOST']}:{cfg['TEST_PORT']}"

    def __enter__(self):
        ensure_port_free(self.cfg["TEST_HOST"], int(self.cfg["TEST_PORT"]))
        self._log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 300.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={self.proc.returncode}); check {self.log_path}")
            try:
                resp, _ = http_json(f"{self.base_url}/health", timeout=2.0)
                if resp.get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to become healthy within 300s; check {self.log_path}")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if hasattr(self, "_log_fh") and self._log_fh:
            self._log_fh.close()


def tokenize_len(base_url: str, text: str) -> int:
    resp, _ = http_json(f"{base_url}/tokenize", {"content": text, "add_special": False})
    return len(resp.get("tokens") or [])


def build_prompt_for_depth(base_url: str, target_tokens: int, salt: str, ctx_size: int, headroom: int) -> tuple[str, int]:
    """Constructs a deterministic synthetic prompt hitting target_tokens while respecting 64K decode headroom."""
    safe_target = min(target_tokens, ctx_size - headroom)
    unit = (
        "Synthetic archive block: deterministic telemetry frame checksum ok, "
        "slot isolation verified, mesa radv vulkan baseline active, zero production traces.\n"
    )
    unit_toks = max(1, tokenize_len(base_url, unit))
    prefix = f"SYNTHETIC_BENCH_SALT={salt}\n"
    suffix = "\nEnd of synthetic log. Reply concisely with the word OK and a 1-sentence summary of the log."
    overhead = tokenize_len(base_url, prefix + suffix) + 40  # chat template margin
    needed = max(0, safe_target - overhead)
    reps = max(1, needed // unit_toks)
    prompt = prefix + (unit * reps) + suffix
    actual = tokenize_len(base_url, prompt)
    # Trim line-by-line if slightly above safe_target
    while actual > safe_target and reps > 1:
        reps = max(1, reps - max(1, (actual - safe_target) // unit_toks))
        prompt = prefix + (unit * reps) + suffix
        actual = tokenize_len(base_url, prompt)
    return prompt, actual


def chat_payload(cfg: dict[str, str], user_text: str, max_tokens: int | None = None) -> dict:
    return {
        "model": "bonsai-2.5-27b-q2_0",
        "messages": [
            {"role": "system", "content": "You are a concise synthetic benchmark responder."},
            {"role": "user", "content": user_text},
        ],
        "temperature": float(cfg["TIMING_TEMPERATURE"]),
        "top_p": float(cfg["TIMING_TOP_P"]),
        "top_k": int(cfg["TIMING_TOP_K"]),
        "min_p": float(cfg["TIMING_MIN_P"]),
        "seed": int(cfg["TIMING_SEED"]),
        "max_tokens": int(max_tokens if max_tokens is not None else cfg["TIMING_MAX_TOKENS"]),
    }


def run_single_benchmark(cfg: dict[str, str], label: str, bin_dir: str, commit: str, out_dir: str, pair_idx: int | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"server_{label}.log")
    poller = SysfsMemoryPoller(interval_s=0.2)
    pre_load_mem = poller.snapshot()

    ctx_size = int(cfg["CTX_SIZE"])
    headroom = int(cfg["HEADROOM_TOKENS"])
    depths = [int(x.strip()) for x in cfg["BENCH_DEPTHS"].split(",") if x.strip()]
    cold_runs = int(cfg["COLD_TTFT_RUNS"])
    cached_runs = int(cfg["CACHED_TTFT_RUNS"])
    warmups = int(cfg["WARMUP_REQUESTS"])

    raw_records: list[dict] = []

    with IsolatedLlamaServer(cfg, bin_dir, log_path) as srv:
        startup_mem = poller.snapshot()
        poller.start()

        # Warmup requests (excluded from measured summary)
        for w in range(warmups):
            w_prompt, _ = build_prompt_for_depth(srv.base_url, 256, f"warmup-{label}-{w}", ctx_size, headroom)
            http_stream_chat(f"{srv.base_url}/v1/chat/completions", chat_payload(cfg, w_prompt, max_tokens=32))

        # 1. Cold TTFT runs (unique prefix salt each call to guarantee cache miss)
        cold_results = []
        for i in range(cold_runs):
            salt = f"cold-{label}-p{pair_idx}-r{i}-{time.time_ns()}"
            prompt, est_toks = build_prompt_for_depth(srv.base_url, 2048, salt, ctx_size, headroom)
            res = http_stream_chat(f"{srv.base_url}/v1/chat/completions", chat_payload(cfg, prompt, max_tokens=64))
            rec = {"kind": "cold_ttft", "run_idx": i, "est_prompt_tokens": est_toks, **res}
            cold_results.append(rec)
            raw_records.append(rec)

        # 2. Cached TTFT runs (identical 4096-token shared prefix; prime once then measure hits)
        shared_prefix, shared_toks = build_prompt_for_depth(
            srv.base_url, 4096, f"shared-prefix-{label}-p{pair_idx}", ctx_size, headroom
        )
        # Prime KV cache on the shared prefix
        http_stream_chat(
            f"{srv.base_url}/v1/chat/completions",
            chat_payload(cfg, shared_prefix + "\nFollow-up prime turn 0.", max_tokens=16),
        )
        cached_results = []
        for i in range(cached_runs):
            prompt = shared_prefix + f"\nFollow-up cached turn {i + 1}: confirm status."
            res = http_stream_chat(f"{srv.base_url}/v1/chat/completions", chat_payload(cfg, prompt, max_tokens=64))
            rec = {"kind": "cached_ttft", "run_idx": i, "shared_prefix_tokens": shared_toks, **res}
            cached_results.append(rec)
            raw_records.append(rec)

        # 3. Prefilled depth sweep with explicit generation headroom inside 65,536
        depth_results = {}
        for d in depths:
            if d + int(cfg["TIMING_MAX_TOKENS"]) > ctx_size:
                raise ValueError(f"Depth {d} + max_tokens exceeds CTX_SIZE {ctx_size}; preserve decode headroom!")
            salt = f"depth-{d}-{label}-p{pair_idx}-{time.time_ns()}"
            prompt, est_toks = build_prompt_for_depth(srv.base_url, d, salt, ctx_size, headroom)
            res = http_stream_chat(f"{srv.base_url}/v1/chat/completions", chat_payload(cfg, prompt))
            t = res.get("timings") or {}
            rec = {
                "kind": "depth_sweep",
                "target_depth": d,
                "est_prompt_tokens": est_toks,
                "headroom_reserved": ctx_size - est_toks,
                "prompt_per_second": t.get("prompt_per_second"),
                "predicted_per_second": t.get("predicted_per_second"),
                "cache_n": t.get("cache_n"),
                **res,
            }
            depth_results[str(d)] = rec
            raw_records.append(rec)

        workload_mem = poller.stop()

    raw_path = os.path.join(out_dir, f"raw_{label}.jsonl")
    with open(raw_path, "w") as fh:
        for r in raw_records:
            fh.write(json.dumps(r) + "\n")

    def med(vals):
        clean = sorted(v for v in vals if v is not None)
        if not clean:
            return None
        mid = len(clean) // 2
        return clean[mid] if len(clean) % 2 == 1 else round((clean[mid - 1] + clean[mid]) / 2.0, 3)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "commit": commit,
        "pair_idx": pair_idx,
        "server_cmd": " ".join(shlex.quote(x) for x in build_server_cmd(cfg, bin_dir)),
        "pinned_config": {
            "model_format": cfg["MODEL_FORMAT"],
            "model_variant": cfg["MODEL_VARIANT"],
            "model_sha256": cfg["MODEL_SHA256"],
            "backend": cfg["BACKEND"],
            "ctx_size": ctx_size,
            "headroom_tokens": headroom,
            "cache_type_k": cfg["CACHE_TYPE_K"],
            "cache_type_v": cfg["CACHE_TYPE_V"],
            "flash_attn": cfg["FLASH_ATTN"],
            "batch_size": int(cfg["BATCH_SIZE"]),
            "ubatch_size": int(cfg["UBATCH_SIZE"]),
            "n_parallel": int(cfg["N_PARALLEL"]),
            "reasoning_effort": cfg["REASONING_EFFORT"],
            "sampling": {
                "temperature": float(cfg["TIMING_TEMPERATURE"]),
                "top_p": float(cfg["TIMING_TOP_P"]),
                "top_k": int(cfg["TIMING_TOP_K"]),
                "min_p": float(cfg["TIMING_MIN_P"]),
                "seed": int(cfg["TIMING_SEED"]),
                "max_tokens": int(cfg["TIMING_MAX_TOKENS"]),
            },
            "depths": depths,
        },
        "memory_mib": {
            "pre_load": pre_load_mem,
            "startup_loaded": startup_mem,
            "workload_peak": workload_mem,
        },
        "metrics": {
            "cold_ttft_ms_median": med([r["client_ttft_ms"] for r in cold_results]),
            "cached_ttft_ms_median": med([r["client_ttft_ms"] for r in cached_results]),
            "depths": {
                d: {
                    "est_prompt_tokens": r["est_prompt_tokens"],
                    "client_ttft_ms": r["client_ttft_ms"],
                    "prompt_per_second": r["prompt_per_second"],
                    "predicted_per_second": r["predicted_per_second"],
                    "cache_n": r["cache_n"],
                }
                for d, r in depth_results.items()
            },
        },
        "raw_jsonl": raw_path,
        "server_log": log_path,
    }

    summary_path = os.path.join(out_dir, f"summary_{label}.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 URI benchmark & interleaved A/B runner")
    parser.add_argument("--env", default="config/phase1_baseline.env")
    parser.add_argument("--local-env", default="config/uri_local.env")
    parser.add_argument("--skip-sha-verify", action="store_true", help="Only for synthetic dry-runs; do NOT use on URI")
    parser.add_argument("--out-dir", required=True)

    # Single-run arguments
    parser.add_argument("--label", default=None)
    parser.add_argument("--bin-dir", default=None)
    parser.add_argument("--commit", default="unknown")

    # Interleaved A/B arguments
    parser.add_argument("--ab-mode", action="store_true")
    parser.add_argument("--pairs", type=int, default=5, help="5 pairs = screening pass only; >=15 for confirmatory")
    parser.add_argument("--label-a", default="control-A")
    parser.add_argument("--bin-dir-a", default=None)
    parser.add_argument("--commit-a", default="unknown")
    parser.add_argument("--label-b", default="candidate-B")
    parser.add_argument("--bin-dir-b", default=None)
    parser.add_argument("--commit-b", default="unknown")

    args = parser.parse_args()
    cfg = load_config(args.env, args.local_env)

    if not args.skip_sha_verify:
        actual = sha256_file(cfg["MODEL_PATH"])
        if actual != cfg["MODEL_SHA256"]:
            raise RuntimeError(f"Model SHA-256 mismatch: expected {cfg['MODEL_SHA256']}, got {actual}")

    os.makedirs(args.out_dir, exist_ok=True)

    if not args.ab_mode:
        if not args.label or not args.bin_dir:
            parser.error("--label and --bin-dir are required unless --ab-mode is set")
        summary = run_single_benchmark(cfg, args.label, args.bin_dir, args.commit, args.out_dir)
        print(json.dumps(summary["metrics"], indent=2))
        return 0

    if not args.bin_dir_a or not args.bin_dir_b:
        parser.error("--bin-dir-a and --bin-dir-b are required with --ab-mode")

    pair_records = []
    for p in range(args.pairs):
        # Counterbalanced order: even pairs A then B; odd pairs B then A
        order = [("A", args.label_a, args.bin_dir_a, args.commit_a), ("B", args.label_b, args.bin_dir_b, args.commit_b)]
        if p % 2 == 1:
            order.reverse()
        pair_dir = os.path.join(args.out_dir, f"pair_{p:02d}")
        pair_entry = {"pair_idx": p, "order": [o[0] for o in order]}
        for side, lbl, bdir, cmt in order:
            s = run_single_benchmark(cfg, f"{side}_{lbl}", bdir, cmt, pair_dir, pair_idx=p)
            pair_entry[side] = s
        pair_records.append(pair_entry)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": args.pairs,
        "screening_warning": "5 pairs is a screening pass ONLY, not a statistical victory." if args.pairs <= 5 else "Confirmatory paired dataset.",
        "label_a": args.label_a,
        "commit_a": args.commit_a,
        "label_b": args.label_b,
        "commit_b": args.commit_b,
        "pair_records": pair_records,
    }
    manifest_path = os.path.join(args.out_dir, "ab_manifest.json")
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved interleaved A/B manifest to: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
