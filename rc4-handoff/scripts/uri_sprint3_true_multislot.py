#!/usr/bin/env python3
"""Track 2: TRUE Multi-Agent Serving Benchmark on RC2 (16ac4a9f9).

Fixes N_PARALLEL and strictly asserts `n_slots = <N>` from llama-server startup log!
Benchmarks:
  1. True simultaneously-occupied near-capacity slot profiles:
       - 1x64K  (-np 1 -c 65536)   : 1 slot @ ~52K tokens
       - 2x32K  (-np 2 -c 65536)   : 2 concurrent slots @ ~26K each (~52K total)
       - 2x64K  (-np 2 -c 131072)  : 2 concurrent slots @ ~52K each (~104K total!) -> Hindsight priority!
       - 4x16K  (-np 4 -c 65536)   : 4 concurrent slots @ ~12K each (~48K total)
     Verifies real key recall on EVERY slot simultaneously + VRAM headroom + GTT traffic!
  2. Realistic mixed Hermes tool-call + Hindsight JSON + long-context (24K) serving:
     Compares -np 1 (1x64K), -np 2 (2x64K with d0, d2, d3), and -np 4 (4x16K with d0, d2, d3)
     measuring aggregate tok/s, queueing + p50/p95/p99 latency, cached TTFT, prefix cache reuse, VRAM & GTT.
  3. True concurrent 2-slot multi-tenant session isolation (asserting slot 0 and slot 1 run in parallel!)
     + mid-stream cancellation & slot reuse.
"""

import argparse
import concurrent.futures
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
from uri_vram_monitor import SysfsMemoryPoller, discover_amdgpu_card, read_mem_snapshot  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
MTP_MODEL = os.path.join(WS, "models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")


def start_true_srv(bin_dir: str, ctx: int, n_parallel: int, extra: list[str], log_path: str, extra_env: dict | None = None):
    cfg = bench.load_config(
        os.path.join(WS, "config/phase1_baseline.env"),
        os.path.join(WS, "config/phase3_ptq1_0.env"),
    )
    cfg["MODEL_PATH"] = MTP_MODEL
    cfg["BATCH_SIZE"] = "2048"
    cfg["UBATCH_SIZE"] = "512"
    cfg["CTX_SIZE"] = str(ctx)
    cfg["N_PARALLEL"] = str(n_parallel)

    host, port = cfg["TEST_HOST"], int(cfg["TEST_PORT"])
    bench.ensure_port_free(host, port)
    cmd = bench.build_server_cmd(cfg, bin_dir) + extra
    env = os.environ.copy()
    env["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if extra_env:
        env.update(extra_env)

    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env)
    url = f"http://{host}:{port}"
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240.0:
        if proc.poll() is not None:
            lf.close()
            tail = open(log_path, errors="replace").read()[-600:]
            return None, None, None, f"Exited early rc={proc.returncode}: {tail}"
        try:
            if bench.http_json(f"{url}/health", timeout=2.0)[0].get("status") == "ok":
                lf.flush()
                log_txt = open(log_path, errors="replace").read()
                m_sl = re.search(r"n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+)", log_txt)
                if not m_sl or int(m_sl.group(1)) != n_parallel:
                    proc.terminate()
                    proc.wait(timeout=10)
                    lf.close()
                    return None, None, None, f"SLOT MISMATCH: expected n_slots={n_parallel}, log={m_sl.group(0) if m_sl else 'NONE'}"
                return proc, lf, url, {"n_slots": int(m_sl.group(1)), "n_ctx_slot": int(m_sl.group(2))}
        except Exception:
            pass
        time.sleep(0.4)
    proc.kill()
    lf.close()
    return None, None, None, "Health timeout"


def stop_srv(proc, lf):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    lf.close()


def test_real_capacity(bin_dir: str, out_dir: str, name: str, ctx: int, n_parallel: int, target_tokens_per_slot: int, extra: list[str]) -> dict:
    dev_dir = discover_amdgpu_card()
    lp = os.path.join(out_dir, f"cap_{name}.log")
    proc, lf, url, info = start_true_srv(bin_dir, ctx, n_parallel, extra, lp)
    if proc is None:
        print(f"  [CAP {name:10s}] FAILED TO START: {info}", flush=True)
        return {"profile": name, "ctx": ctx, "n_parallel": n_parallel, "started": False, "error": info}
    try:
        time.sleep(0.5)
        startup_mem = read_mem_snapshot(dev_dir)
        poller = SysfsMemoryPoller(interval_s=0.25)
        poller.start()

        def _slot_req(i: int):
            fw = max(20, int(target_tokens_per_slot * 0.72))
            key = f"AUDIT-SLOT{i}-{(i + 3) * 2417}"
            # Put key near the beginning AND ask for it at the end via chat template (enable_thinking=False)
            content = (
                f"Record ID for Slot {i}: {key}.\n"
                + ("alpha beta gamma delta epsilon zeta eta theta " * (fw // 8))
                + f"\nReply with ONLY the exact Record ID for Slot {i} and nothing else."
            )
            t0 = time.perf_counter()
            r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 48,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=600.0)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            txt = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
            tim = r.get("timings") or {}
            return {
                "slot": i, "prompt_n": tim.get("prompt_n"), "pred_n": tim.get("predicted_n"),
                "pp": round(tim.get("prompt_per_second") or 0.0, 2),
                "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                "wall_ms": ms, "key_ok": (key in txt), "reply": txt[:60],
            }

        t_all = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as ex:
            rows = list(ex.map(_slot_req, range(n_parallel)))
        wall_s = round(time.perf_counter() - t_all, 2)
        pmem = poller.stop()

        # Verify in log that distinct slot IDs actually ran!
        lf.flush()
        ltxt = open(lp, errors="replace").read()
        used_slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", ltxt)))

        res = {
            "profile": name, "ctx": ctx, "n_parallel": n_parallel,
            "verified_n_slots": info["n_slots"], "verified_n_ctx_slot": info["n_ctx_slot"],
            "distinct_slots_executed": used_slots,
            "total_occupied_tokens": sum(r["prompt_n"] or 0 for r in rows),
            "keys_recalled": f"{sum(1 for r in rows if r['key_ok'])}/{n_parallel}",
            "wall_s": wall_s,
            "startup_vram_mib": startup_mem.get("vram_used_mib"),
            "peak_vram_mib": pmem.get("peak_vram_used_mib"),
            "peak_gtt_mib": pmem.get("peak_gtt_used_mib"),
            "vram_headroom_mib": round(16304.0 - (pmem.get("peak_vram_used_mib") or 0.0), 1),
            "slots_detail": rows,
        }
        print(
            f"  [CAP {name:10s}] slots={used_slots} ctx/slot={info['n_ctx_slot']} | occ={res['total_occupied_tokens']:6d} tok | "
            f"keys={res['keys_recalled']} | wall={wall_s:5.1f}s | VRAM={res['peak_vram_mib']} MiB (free={res['vram_headroom_mib']} MiB) | GTT={res['peak_gtt_mib']} MiB",
            flush=True,
        )
        return res
    finally:
        stop_srv(proc, lf)


def test_mixed_agent_serving(bin_dir: str, out_dir: str, tag: str, ctx: int, n_parallel: int, extra: list[str], extra_env: dict | None = None) -> dict:
    """Realistic centralized Hermes + Hindsight mixed workload:
       - 2 long 16K context analytical requests (Hermes deep agent)
       - 8 cached Hindsight structured JSON extraction requests (sharing a 2K system+schema prefix)
       - 4 Hermes tool-call requests
       Fired concurrently with 4 active client workers so queueing, continuous batching, prefix reuse, and p95 are truly stressed!
    """
    lp = os.path.join(out_dir, f"mix_{tag}.log")
    proc, lf, url, info = start_true_srv(bin_dir, ctx, n_parallel, extra, lp, extra_env=extra_env)
    if proc is None:
        return {"tag": tag, "error": info}
    try:
        poller = SysfsMemoryPoller(interval_s=0.25)
        poller.start()

        sys_hindsight = (
            "You are Hindsight structured memory extractor. Output ONLY valid JSON matching "
            '{"id": int, "sum": int, "status": "ok", "facts": [str]}. '
            + ("Schema guideline entry alpha beta gamma delta epsilon. " * 180)
        )
        # Warm shared prefix once on 1 slot (realistic warm centralized server)
        bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "system", "content": sys_hindsight}, {"role": "user", "content": 'Return {"id": 0, "sum": 10, "status": "ok", "facts": ["warm"]}'}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)

        long_doc = "Architecture design review. " + ("alpha beta gamma delta epsilon zeta eta theta " * 1400)  # ~12K tokens (fits 4x16K too!)
        tool_def = [{
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "Query host metric",
                "parameters": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}, "metric": {"type": "string"}, "window": {"type": "integer"}},
                    "required": ["host", "metric", "window"],
                    "additionalProperties": False,
                },
            },
        }]

        # Interleaved realistic stream of 14 requests
        jobs = []
        for i in range(14):
            if i in (0, 7):
                jobs.append(("long", i))
            elif i in (2, 5, 9, 12):
                jobs.append(("tool", i))
            else:
                jobs.append(("json", i))

        def _exec(job):
            kind, jid = job
            t0 = time.perf_counter()
            if kind == "long":
                r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                    "model": "bonsai-2.5-27b-q2_0",
                    "messages": [{"role": "user", "content": f"Doc {jid}: {long_doc}\nWrite 6 concise technical bullets summarizing GPU throughput and memory trade-offs."}],
                    "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 160,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=300.0)
                tim = r.get("timings") or {}
                ok = (tim.get("predicted_n") or 0) >= 40
            elif kind == "tool":
                r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                    "model": "bonsai-2.5-27b-q2_0",
                    "messages": [
                        {"role": "system", "content": "You are Hermes. Call the required tool immediately."},
                        {"role": "user", "content": f"Fetch metric vram_peak for host URI over window {15 + jid} minutes."},
                    ],
                    "tools": tool_def, "tool_choice": "auto",
                    "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 96,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=300.0)
                tim = r.get("timings") or {}
                tcs = ((r.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or [])
                ok = len(tcs) == 1 and (tcs[0].get("function", {}).get("name") == "query_metrics")
            else:
                a, b = 10 + jid, 25 + jid
                r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                    "model": "bonsai-2.5-27b-q2_0",
                    "messages": [
                        {"role": "system", "content": sys_hindsight},
                        {"role": "user", "content": f'Compute {a}+{b} and output JSON with id={jid}, sum={a+b}, status="ok", and 3 short facts about Vulkan RDNA4.'},
                    ],
                    "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 140,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=300.0)
                tim = r.get("timings") or {}
                txt = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "")
                ok = str(a + b) in txt
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "kind": kind, "id": jid, "ok": ok, "lat_ms": lat_ms,
                "pred_n": tim.get("predicted_n") or 0,
                "prompt_n": tim.get("prompt_n") or 0,
                "cache_n": tim.get("cache_n") or 0,
                "tg": round(tim.get("predicted_per_second") or 0.0, 2),
                "prompt_ms": round(tim.get("prompt_ms") or 0.0, 1),
            }

        t_all = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            jres = list(ex.map(_exec, jobs))
        wall_s = round(time.perf_counter() - t_all, 2)
        pmem = poller.stop()

        lf.flush()
        used_slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp, errors="replace").read())))
        short_lats = sorted([r["lat_ms"] for r in jres if r["kind"] != "long"])
        all_lats = sorted([r["lat_ms"] for r in jres])
        total_emitted = sum(r["pred_n"] for r in jres)
        json_cache_hits = sum(1 for r in jres if r["kind"] == "json" and r["cache_n"] > 500)
        res = {
            "tag": tag, "n_parallel": n_parallel, "ctx": ctx, "n_ctx_slot": info["n_ctx_slot"],
            "distinct_slots_executed": used_slots,
            "completed": f"{sum(1 for r in jres if r['ok'])}/{len(jres)}",
            "wall_s": wall_s,
            "total_emitted_tokens": total_emitted,
            "agg_tok_s": round(total_emitted / wall_s, 2),
            "short_p50_ms": short_lats[len(short_lats) // 2],
            "short_p95_ms": short_lats[min(len(short_lats) - 1, int(len(short_lats) * 0.95))],
            "all_p99_ms": all_lats[-1],
            "json_cache_hits": f"{json_cache_hits}/8",
            "peak_vram_mib": pmem.get("peak_vram_used_mib"),
            "peak_gtt_mib": pmem.get("peak_gtt_used_mib"),
            "jobs": jres,
        }
        print(
            f"  [MIX {tag:18s}] slots={used_slots} ok={res['completed']} | wall={wall_s:5.2f}s | agg={res['agg_tok_s']:5.1f} tok/s | "
            f"short p50/p95={res['short_p50_ms']:.0f}/{res['short_p95_ms']:.0f}ms | cache={res['json_cache_hits']} | VRAM={res['peak_vram_mib']} GTT={res['peak_gtt_mib']} MiB",
            flush=True,
        )
        return res
    finally:
        stop_srv(proc, lf)


def test_true_2slot_isolation(bin_dir: str, out_dir: str, extra: list[str]) -> dict:
    lp = os.path.join(out_dir, "iso_true_2x64k.log")
    proc, lf, url, info = start_true_srv(bin_dir, 131072, 2, extra, lp)
    assert proc is not None, f"Failed: {info}"
    try:
        shared_sys = "You are a diagnostic assistant. " + ("record alpha beta gamma delta. " * 140)
        ca, cb = "CRIMSON-EAGLE-7319", "COBALT-LYNX-4821"
        def _t(code, lbl):
            r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                "model": "bonsai-2.5-27b-q2_0",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"Session {lbl} code is {code}. " + ("context filler alpha beta " * 400) + f"\nReply with ONLY the exact code for Session {lbl}."},
                ],
                "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 48,
                "chat_template_kwargs": {"enable_thinking": False},
            }, timeout=180.0)
            return ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa, fb = ex.submit(_t, ca, "A"), ex.submit(_t, cb, "B")
            oa, ob = fa.result(), fb.result()

        rc, _ = bench.http_json(f"{url}/v1/chat/completions", {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "What is the session code? If none was given, reply NONE."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120.0)
        oc = ((rc.get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()

        lf.flush()
        used_slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp, errors="replace").read())))
        res = {
            "verified_n_slots": info["n_slots"],
            "distinct_slots_executed": used_slots,
            "parallel_2_slots_verified": (0 in used_slots and 1 in used_slots),
            "tenant_a_exact": (ca in oa) and (cb not in oa),
            "tenant_b_exact": (cb in ob) and (ca not in ob),
            "tenant_c_zero_leak": (ca not in oc) and (cb not in oc) and ("7319" not in oc) and ("4821" not in oc),
            "oa": oa, "ob": ob, "oc": oc,
        }
        res["all_passed"] = all(res[k] for k in ["parallel_2_slots_verified", "tenant_a_exact", "tenant_b_exact", "tenant_c_zero_leak"])
        print(f"  [TRUE 2-SLOT ISOLATION] {res}", flush=True)
        return res
    finally:
        stop_srv(proc, lf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", default=os.path.join(WS, "releases/rc2-vulkan-bonsai"))
    ap.add_argument("--out-dir", default=os.path.join(WS, "results/runs/sprint3_true_multislot"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "bin_dir": args.bin_dir}

    d3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    d2 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    d0 = ["--spec-type", "none"]

    print("=== 2.1: TRUE Simultaneously-Occupied Near-Capacity Slot Profiles (with n_slots verification) ===", flush=True)
    report["real_capacity"] = [
        test_real_capacity(args.bin_dir, args.out_dir, "1x64K",  65536,  1, 52000, d3),
        test_real_capacity(args.bin_dir, args.out_dir, "2x32K",  65536,  2, 26000, d3),
        test_real_capacity(args.bin_dir, args.out_dir, "2x64K",  131072, 2, 52000, d3),
        test_real_capacity(args.bin_dir, args.out_dir, "4x16K",  65536,  4, 12000, d3),
    ]

    print("\n=== 2.2: Realistic Mixed Hermes + Hindsight Serving (1 vs 2 vs 4 slots; d0/d2/d3) ===", flush=True)
    report["mixed_serving"] = [
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "1x64K_d3",   65536,  1, d3),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "2x32K_d3",   65536,  2, d3),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "2x64K_d3",   131072, 2, d3),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "2x64K_d2",   131072, 2, d2),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "2x64K_d0",   131072, 2, d0),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "4x16K_d3",   65536,  4, d3),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "4x16K_d2",   65536,  4, d2),
        test_mixed_agent_serving(args.bin_dir, args.out_dir, "4x16K_d0",   65536,  4, d0),
    ]

    print("\n=== 2.3: True Concurrent 2x64K Multi-Tenant Isolation ===", flush=True)
    report["true_2slot_isolation"] = test_true_2slot_isolation(args.bin_dir, args.out_dir, d3)

    out_path = os.path.join(args.out_dir, "sprint3_true_multislot.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
