#!/usr/bin/env python3
"""Phase N7.3 (MANDATORY): 4-Hour Continuous Mixed-Workload Endurance & Thermal Soak.

Exercises the final RC4 candidate continuously for >= 4.0 hours:
  Phase S0 (~5 min): Selected 128K (-np 1 -c 131072) long-context needle recall & numerical check.
  Phase S1 (remaining ~3.92 h, continuous until total elapsed >= target_hours*3600):
    2x64K (-np 2 -c 131072) multi-agent serving cycling through:
      1. Dual near-64K simultaneous occupancy (slot 0 + slot 1 both ~56-59K tokens simultaneously)
         with independent unique canary needles verified on both slots!
      2. Adaptive MTP transitions (Hindsight JSON high-acc <-> Stochastic T=0.8 low-acc <-> Code/Math).
      3. Prefix cache reuse & GDN recurrent-state restoration (shared Hindsight system prompt).
      4. Mid-stream HTTP cancellation & slot reuse (abort SSE stream after ~15 chunks, verify clean
         recovery and exact greedy parity on immediate next request).
      5. Forced speculative rejection (strict JSON schema + unexpected stop sequence).
      6. Concurrent short Hermes tool-call + 16K Hindsight long-context interference.

Time-aligned background telemetry every 5.0 s -> telemetry.jsonl:
  - GPU edge temp, junction/hotspot temp, mem temp, hotspot-to-edge delta (C)
  - Fan RPM, board power (W), SCLK (MHz), MCLK (MHz), GPU busy (%)
  - Sysfs VRAM & GTT used (MiB)
  - Per-process /proc/<pid>/fdinfo drm-resident-vram, drm-resident-gtt, amd-evicted-vram (MiB)
    (directly separating host-pinned Vulkan staging GTT from actual VRAM eviction/spilling!)
  - Process VmRSS (MiB)
  - Request log -> requests.jsonl (every request's latency, tg, pp, acc_rate, slot, errors)
  - Hourly drift summary (Hour 1 vs Hour 2 vs Hour 3 vs Hour 4) + dmesg GPU fault check.
"""

import argparse
import concurrent.futures
import glob
import http.client
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import uri_phase1_bench as bench  # noqa: E402
from uri_sprint3_adaptive_screen import JSON_SCHEMA, TOOL_DEF  # noqa: E402
from uri_sprint3_true_multislot import start_true_srv, stop_srv  # noqa: E402
from uri_vram_monitor import discover_amdgpu_card, read_mem_snapshot  # noqa: E402

WS = os.environ.get("BONSAI_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT_DIR = os.path.join(WS, "results/runs/sprint4_n7_soak_4h")


def read_full_telemetry(dev_dir: str, pid: int | None) -> dict:
    rec = {"ts_utc": datetime.now(timezone.utc).isoformat()}
    mem = read_mem_snapshot(dev_dir)
    rec["vram_mib"] = mem.get("vram_used_mib")
    rec["vis_vram_mib"] = mem.get("vis_vram_used_mib")
    rec["gtt_mib"] = mem.get("gtt_used_mib")

    def rf(path):
        try:
            return open(path).read().strip()
        except Exception:
            return None

    busy = rf(os.path.join(dev_dir, "gpu_busy_percent"))
    rec["gpu_busy_pct"] = int(busy) if busy and busy.isdigit() else None

    for clk_name in ("sclk", "mclk"):
        txt = rf(os.path.join(dev_dir, f"pp_dpm_{clk_name}"))
        mhz = None
        if txt:
            for line in txt.splitlines():
                if "*" in line:
                    m = re.search(r"(\d+)\s*Mhz", line, re.I)
                    if m:
                        mhz = int(m.group(1))
        rec[f"{clk_name}_mhz"] = mhz

    hwmons = sorted(glob.glob(os.path.join(dev_dir, "hwmon/hwmon*")))
    if hwmons:
        hw = hwmons[0]
        def mC(fn):
            v = rf(os.path.join(hw, fn))
            return round(int(v) / 1000.0, 2) if v and v.lstrip("-").isdigit() else None
        rec["temp_edge_c"] = mC("temp1_input")
        rec["temp_junction_c"] = mC("temp2_input")
        rec["temp_mem_c"] = mC("temp3_input")
        if rec["temp_edge_c"] is not None and rec["temp_junction_c"] is not None:
            rec["hotspot_edge_delta_c"] = round(rec["temp_junction_c"] - rec["temp_edge_c"], 2)
        else:
            rec["hotspot_edge_delta_c"] = None
        fan = rf(os.path.join(hw, "fan1_input"))
        rec["fan_rpm"] = int(fan) if fan and fan.isdigit() else None
        pwr = rf(os.path.join(hw, "power1_average"))
        rec["power_w"] = round(int(pwr) / 1e6, 2) if pwr and pwr.isdigit() else None

    # Process RSS & DRM fdinfo (evicted VRAM vs requested GTT!)
    rec["rss_mib"] = None
    rec["drm_vram_mib"] = None
    rec["drm_gtt_mib"] = None
    rec["amd_evicted_vram_mib"] = None
    if pid is not None:
        st = rf(f"/proc/{pid}/status")
        if st:
            m = re.search(r"VmRSS:\s+(\d+)\s+kB", st)
            if m:
                rec["rss_mib"] = round(int(m.group(1)) / 1024.0, 2)
        for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
            txt = rf(fd)
            if txt and "amd-evicted-vram:" in txt:
                def parse_mem(key):
                    m = re.search(rf"{key}:\s+(\d+)\s*(KiB|MiB|B)?", txt)
                    if not m:
                        return None
                    val = float(m.group(1))
                    u = m.group(2) or "B"
                    if u == "KiB":
                        return round(val / 1024.0, 2)
                    if u == "MiB":
                        return round(val, 2)
                    return round(val / (1024.0 * 1024.0), 2)
                rec["drm_vram_mib"] = parse_mem("drm-resident-vram")
                rec["drm_gtt_mib"] = parse_mem("drm-resident-gtt")
                rec["amd_evicted_vram_mib"] = parse_mem("amd-evicted-vram")
                break
    return rec


class TelemetryRecorder:
    def __init__(self, dev_dir: str, out_jsonl: str, interval_s: float = 5.0):
        self.dev_dir = dev_dir
        self.out_jsonl = out_jsonl
        self.interval_s = interval_s
        self.pid: int | None = None
        self.phase: str = "init"
        self.stop_evt = threading.Event()
        self.t0 = time.monotonic()
        self.samples: list[dict] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def set_context(self, pid: int | None, phase: str):
        with self._lock:
            self.pid = pid
            self.phase = phase

    def _loop(self):
        with open(self.out_jsonl, "a") as fh:
            while not self.stop_evt.is_set():
                with self._lock:
                    pid, phase = self.pid, self.phase
                s = read_full_telemetry(self.dev_dir, pid)
                s["elapsed_s"] = round(time.monotonic() - self.t0, 1)
                s["phase"] = phase
                self.samples.append(s)
                fh.write(json.dumps(s) + "\n")
                fh.flush()
                self.stop_evt.wait(self.interval_s)

    def stop(self):
        self.stop_evt.set()
        self._thread.join(timeout=10.0)


def build_haystack(target_tokens: int, needle_key: str, needle_val: str, salt: int) -> str:
    # Calibrated English word filler (~1.05 tokens/word in Qwen3.5 BPE -> 0.82 words/target_tok stays safely ~88-93% of target_tokens)
    vocab = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
        "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
    ]
    n_words = max(100, int(target_tokens * 0.72))
    # Build 16-word lines (~17-18 tokens/line)
    n_lines = max(10, n_words // 16)
    pos = n_lines // 2
    base_line = " ".join(vocab[(salt + j) % len(vocab)] for j in range(16))
    lines = []
    for i in range(n_lines):
        if i == pos:
            lines.append(f"RECORD CRITICAL_CANARY_KEY={needle_key} CANARY_VALUE={needle_val} VERIFIED=TRUE")
        else:
            lines.append(f"L{i % 97:02d} {base_line}")
    return "\n".join(lines)


def midstream_cancel(url: str, prompt: str, chunks_before_abort: int = 12) -> dict:
    parsed = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=120)
    body = json.dumps({
        "model": "bonsai-2.5-27b-q2_0",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7, "seed": 999, "max_tokens": 512, "stream": True, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    t0 = time.perf_counter()
    chunks = 0
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                chunks += 1
                if chunks >= chunks_before_abort:
                    break
    finally:
        conn.close()
    return {"cancelled_after_chunks": chunks, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def check_dmesg_amdgpu() -> list[str]:
    try:
        out = subprocess.check_output(["dmesg", "-T"], stderr=subprocess.DEVNULL, text=True, timeout=10)
        bad = []
        for line in out.splitlines()[-400:]:
            low = line.lower()
            if "amdgpu" in low and any(k in low for k in ("reset", "timeout", "hang", "page fault", "vm_fault", "error", "evict")):
                bad.append(line.strip())
        return bad[-20:]
    except Exception:
        return ["dmesg_unavailable_nonroot"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--bin-dir", default=os.path.join(WS, "releases/rc4-combined"))
    ap.add_argument("--draft-vocab-map", default=os.path.join(WS, "config/draft_vocab/draft_vocab_64k.bin"))
    ap.add_argument("--asym-mode", default="d1d1")
    ap.add_argument("--extra-args", nargs="*", default=[])
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    target_s = args.hours * 3600.0
    dev_dir = discover_amdgpu_card()
    tel_path = os.path.join(args.out_dir, "telemetry.jsonl")
    req_path = os.path.join(args.out_dir, "requests.jsonl")
    # Clear stale files if re-running fresh
    for p in (tel_path, req_path):
        if os.path.exists(p):
            os.remove(p)

    tel = TelemetryRecorder(dev_dir, tel_path, interval_s=5.0)
    tel.start()
    t_global = time.monotonic()

    base_extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"] + list(args.extra_args)
    base_env = {
        "LLAMA_MTP_ADAPTIVE": "1",
        "LLAMA_MTP_DRAFT_VOCAB_MAP": args.draft_vocab_map,
        "LLAMA_MTP_ASYM_MODE": args.asym_mode,
    }
    req_fh = open(req_path, "a")
    req_records = []
    errors = []
    dmesg_before = check_dmesg_amdgpu()

    def log_req(rec: dict):
        rec["elapsed_s"] = round(time.monotonic() - t_global, 1)
        rec["hour_bucket"] = int(rec["elapsed_s"] // 3600) + 1
        req_records.append(rec)
        req_fh.write(json.dumps(rec) + "\n")
        req_fh.flush()

    print(f"=== Phase N7.3: {args.hours:.2f}-Hour Continuous Endurance & Thermal Soak ===", flush=True)
    print(f"  bin={args.bin_dir} | vocab={os.path.basename(args.draft_vocab_map)} | asym={args.asym_mode} | extra={args.extra_args}", flush=True)

    # ------------------------------------------------------------------
    # Phase S0: Selected 128K (-np 1 -c 131072) recall verification
    # ------------------------------------------------------------------
    try:
        lp0 = os.path.join(args.out_dir, "srv_s0_128k.log")
        proc, lf, url, info = start_true_srv(args.bin_dir, 131072, 1, base_extra, lp0, extra_env=base_env)
        assert proc is not None, f"128K start failed: {info}"
        tel.set_context(proc.pid, "S0_128k_recall")
        try:
            for depth, code in [(96000, "BONSAISOAK_96K_ZETA"), (116000, "BONSAISOAK_116K_OMEGA")]:
                hay = build_haystack(depth, "SOAK_128K_ID", code, depth)
                t0 = time.perf_counter()
                resp, _ = bench.http_json(f"{url}/v1/chat/completions", {
                    "model": "bonsai-2.5-27b-q2_0",
                    "messages": [{"role": "user", "content": f"{hay}\n\nWhat is the exact CANARY_VALUE for SOAK_128K_ID? Output ONLY the value."}],
                    "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 32, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=600.0)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                txt = resp["choices"][0]["message"]["content"].strip()
                tm = resp.get("timings", {})
                ok = code in txt
                if not ok:
                    errors.append(f"128K recall fail at {depth}: got {txt!r}")
                rec = {
                    "kind": f"128k_recall_{depth}", "ok": ok, "wall_ms": round(wall_ms, 1),
                    "prompt_n": int(tm.get("prompt_n", 0)), "pp": round(float(tm.get("prompt_per_second", 0.0)), 2),
                    "tg": round(float(tm.get("predicted_per_second", 0.0)), 2),
                }
                log_req(rec)
                print(f"  [S0 128K d={depth}] ok={ok} prompt_n={rec['prompt_n']} pp={rec['pp']} tg={rec['tg']} wall={rec['wall_ms']}ms", flush=True)
        finally:
            tel.set_context(None, "transition_to_2x64k")
            stop_srv(proc, lf)

        # ------------------------------------------------------------------
        # Phase S1: Continuous 2x64K (-np 2 -c 131072) mixed-workload soak
        # ------------------------------------------------------------------
        lp1 = os.path.join(args.out_dir, "srv_s1_2x64k.log")
        proc, lf, url, info = start_true_srv(args.bin_dir, 131072, 2, base_extra, lp1, extra_env=base_env)
        assert proc is not None, f"2x64K start failed: {info}"
        tel.set_context(proc.pid, "S1_2x64k_soak")

        shared_sys = (
            "You are Hindsight, an analytical telemetry summarizer for AMD RDNA 4 inference clusters. "
            + ("Baseline host URI runs RX 9060 XT 16 GiB Vulkan RADV with PTQ1_0 ternary weights and adaptive MTP. " * 140)
        )
        p_json = (
            "Extract a structured JSON report for URI covering 6 metrics: "
            "61K decode 52.6 tok/s (pass), 16K decode 67.1 tok/s (pass), JSON 97.5 tok/s (pass), "
            "4K prefill 561 tok/s (pass), peak VRAM 9550 MiB (pass), 128K recall 100 pct (pass). Output ONLY JSON."
        )
        golden_canary_prompt = {
            "model": "bonsai-2.5-27b-q2_0",
            "messages": [{"role": "user", "content": "Output valid JSON with keys ok=true, host='URI', and primes=[2,3,5,7,11]."}],
            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 64, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        golden_resp, _ = bench.http_json(f"{url}/v1/chat/completions", golden_canary_prompt, timeout=180.0)
        golden_text = golden_resp["choices"][0]["message"]["content"]

        # Prebuild reusable near-64K haystacks (~56-59K tokens each, safely < 65536/slot) & ~16K haystack
        hay_56k_a = build_haystack(58000, "DUAL64K_SLOT_A", "ALPHA_DUAL_54K_OK", 11)
        hay_56k_b = build_haystack(58000, "DUAL64K_SLOT_B", "BETA_DUAL_54K_OK", 29)
        hay_16k = build_haystack(16000, "MIXED_16K_KEY", "MIXED_16K_PASS", 73)

        cycle = 0
        try:
            while time.monotonic() - t_global < target_s:
                cycle += 1
                sub = cycle % 6

                if sub == 1:
                    # 1. Adaptive MTP transitions (2-slot concurrent: JSON high-acc + Stochastic T=0.8 low-acc)
                    pl_a = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": p_json}],
                        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    pl_b = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": f"Cycle {cycle}: Write a vivid original sci-fi vignette aboard an ice-moon research station."}],
                        "temperature": 0.8, "top_p": 0.95, "seed": 1000 + cycle, "max_tokens": 320, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        fa = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_a, 300.0)
                        fb = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_b, 300.0)
                        (ra, _), (rb, _) = fa.result(), fb.result()
                    wall_s = time.perf_counter() - t0
                    tma, tmb = ra.get("timings", {}), rb.get("timings", {})
                    agg = (int(tma.get("predicted_n", 0)) + int(tmb.get("predicted_n", 0))) / wall_s
                    lf.flush()
                    log_slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp1, errors="replace").read())))
                    log_req({
                        "kind": "2slot_adapt_hetero", "cycle": cycle, "ok": True,
                        "agg_tok_s": round(agg, 2), "wall_ms": round(wall_s * 1000.0, 1),
                        "tg_a": round(float(tma.get("predicted_per_second", 0.0)), 2),
                        "tg_b": round(float(tmb.get("predicted_per_second", 0.0)), 2),
                        "slots": log_slots,
                    })

                elif sub == 2:
                    # 2. Prefix cache reuse & recurrent-state restoration (2 back-to-back turns sharing ~3K system prompt)
                    for turn in (1, 2):
                        t0 = time.perf_counter()
                        r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                            "model": "bonsai-2.5-27b-q2_0",
                            "messages": [
                                {"role": "system", "content": shared_sys},
                                {"role": "user", "content": f"Cycle {cycle} turn {turn}: summarize cluster health in 4 concise bullets."},
                            ],
                            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 160, "cache_prompt": True,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }, timeout=240.0)
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        tm = r.get("timings", {})
                        log_req({
                            "kind": f"prefix_cache_t{turn}", "cycle": cycle, "ok": True,
                            "wall_ms": round(wall_ms, 1),
                            "cache_n": int(tm.get("cache_n", 0)),
                            "prompt_n": int(tm.get("prompt_n", 0)),
                            "tg": round(float(tm.get("predicted_per_second", 0.0)), 2),
                        })

                elif sub == 3:
                    # 3. Forced speculative rejection (strict JSON schema + custom stop sequence) + code/math pair
                    pl_s = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": p_json}],
                        "response_format": {"type": "json_schema", "json_schema": {"name": "perf", "strict": True, "schema": JSON_SCHEMA}},
                        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 384, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    pl_stop = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": "Count from 1 to 20 separated by commas, then write DONE_MARKER and continue to 30."}],
                        "stop": ["DONE_MARKER"],
                        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 180, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        fa = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_s, 300.0)
                        fb = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_stop, 300.0)
                        (ra, _), (rb, _) = fa.result(), fb.result()
                    wall_s = time.perf_counter() - t0
                    ok_json = True
                    try:
                        json.loads(ra["choices"][0]["message"]["content"])
                    except Exception:
                        ok_json = False
                        errors.append(f"Cycle {cycle} schema JSON parse failure")
                    ok_stop = "DONE_MARKER" not in rb["choices"][0]["message"]["content"]
                    if not ok_stop:
                        errors.append(f"Cycle {cycle} stop sequence leaked")
                    tma = ra.get("timings", {})
                    log_req({
                        "kind": "schema_plus_stop", "cycle": cycle, "ok": (ok_json and ok_stop),
                        "wall_ms": round(wall_s * 1000.0, 1),
                        "schema_tg": round(float(tma.get("predicted_per_second", 0.0)), 2),
                    })

                elif sub == 4:
                    # 4. Mid-stream cancellation + immediate greedy parity canary verification
                    c_res = midstream_cancel(url, f"Cycle {cycle}: Write a detailed 500-word essay about GPU memory hierarchies.")
                    time.sleep(0.15)
                    t0 = time.perf_counter()
                    r_chk, _ = bench.http_json(f"{url}/v1/chat/completions", golden_canary_prompt, timeout=180.0)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    ok_par = (r_chk["choices"][0]["message"]["content"] == golden_text)
                    if not ok_par:
                        errors.append(f"Cycle {cycle} post-cancel parity mismatch!")
                    log_req({
                        "kind": "cancel_and_parity", "cycle": cycle, "ok": ok_par,
                        "cancel_chunks": c_res["cancelled_after_chunks"],
                        "canary_wall_ms": round(wall_ms, 1),
                        "canary_tg": round(float(r_chk.get("timings", {}).get("predicted_per_second", 0.0)), 2),
                    })

                elif sub == 5:
                    # 5. Concurrent short Hermes tool-call + 16K Hindsight long-context interference
                    pl_long = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [{"role": "user", "content": f"{hay_16k}\n\nWhat is CANARY_VALUE for MIXED_16K_KEY? Reply in one sentence."}],
                        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 96, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    pl_tool = {
                        "model": "bonsai-2.5-27b-q2_0",
                        "messages": [
                            {"role": "system", "content": "You are Hermes. Emit tool calls directly."},
                            {"role": "user", "content": "Fetch p95 values of vram_used_mib and decode_tok_s on host URI over the last 60 minutes."},
                        ],
                        "tools": TOOL_DEF, "tool_choice": "auto",
                        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 128, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        fl = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_long, 300.0)
                        time.sleep(0.25)
                        fs = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_tool, 300.0)
                        (rl, _), (rs, _) = fl.result(), fs.result()
                    wall_s = time.perf_counter() - t0
                    ok_l = "MIXED_16K_PASS" in rl["choices"][0]["message"]["content"]
                    if not ok_l:
                        errors.append(f"Cycle {cycle} 16K mixed recall failed")
                    log_req({
                        "kind": "mixed_16k_plus_tool", "cycle": cycle, "ok": ok_l,
                        "wall_ms": round(wall_s * 1000.0, 1),
                        "tool_tg": round(float(rs.get("timings", {}).get("predicted_per_second", 0.0)), 2),
                        "long_pp": round(float(rl.get("timings", {}).get("prompt_per_second", 0.0)), 2),
                    })

                else:
                    # 6. Dual near-64K simultaneous occupancy (every 6th cycle -> ~once every 5-8 min)
                    #    Wait: only run dual-54K if >= 180s left, else do 2-slot hetero
                    if (target_s - (time.monotonic() - t_global)) >= 240.0 and (cycle % 18 == 0 or cycle == 6):
                        pl_56a = {
                            "model": "bonsai-2.5-27b-q2_0",
                            "messages": [{"role": "user", "content": f"{hay_56k_a}\n\nWhat is CANARY_VALUE for DUAL64K_SLOT_A? Output ONLY the value."}],
                            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 48, "cache_prompt": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                        pl_56b = {
                            "model": "bonsai-2.5-27b-q2_0",
                            "messages": [{"role": "user", "content": f"{hay_56k_b}\n\nWhat is CANARY_VALUE for DUAL64K_SLOT_B? Output ONLY the value."}],
                            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 48, "cache_prompt": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                        t0 = time.perf_counter()
                        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                            fa = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_56a, 600.0)
                            fb = ex.submit(bench.http_json, f"{url}/v1/chat/completions", pl_56b, 600.0)
                            (ra, _), (rb, _) = fa.result(), fb.result()
                        wall_s = time.perf_counter() - t0
                        oka = "ALPHA_DUAL_54K_OK" in ra["choices"][0]["message"]["content"]
                        okb = "BETA_DUAL_54K_OK" in rb["choices"][0]["message"]["content"]
                        if not (oka and okb):
                            errors.append(f"Cycle {cycle} dual-54K recall failed (a={oka}, b={okb})")
                        lf.flush()
                        log_slots = sorted(set(int(x) for x in re.findall(r"launch_slot_: id\s+(\d+)", open(lp1, errors="replace").read())))
                        log_req({
                            "kind": "dual_near64k_occupancy", "cycle": cycle, "ok": (oka and okb),
                            "wall_ms": round(wall_s * 1000.0, 1),
                            "slots": log_slots,
                            "tg_a": round(float(ra.get("timings", {}).get("predicted_per_second", 0.0)), 2),
                            "tg_b": round(float(rb.get("timings", {}).get("predicted_per_second", 0.0)), 2),
                        })
                    else:
                        # Single-slot golden JSON benchmark probe (tracks steady-state tg drift over 4 hours!)
                        t0 = time.perf_counter()
                        r, _ = bench.http_json(f"{url}/v1/chat/completions", {
                            "model": "bonsai-2.5-27b-q2_0",
                            "messages": [{"role": "user", "content": p_json}],
                            "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 320, "cache_prompt": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }, timeout=240.0)
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        tm = r.get("timings", {})
                        log_req({
                            "kind": "drift_probe_json", "cycle": cycle, "ok": True,
                            "wall_ms": round(wall_ms, 1),
                            "tg": round(float(tm.get("predicted_per_second", 0.0)), 2),
                        })

                if cycle % 12 == 0 or cycle == 6:
                    el = time.monotonic() - t_global
                    last_t = tel.samples[-1] if tel.samples else {}
                    print(
                        f"  [t={el/60.0:6.1f}m / {args.hours*60:.0f}m | cyc={cycle:4d} reqs={len(req_records):4d} err={len(errors)}] "
                        f"T_edge={last_t.get('temp_edge_c')}C T_junc={last_t.get('temp_junction_c')}C "
                        f"dT={last_t.get('hotspot_edge_delta_c')}C fan={last_t.get('fan_rpm')}rpm "
                        f"P={last_t.get('power_w')}W sclk={last_t.get('sclk_mhz')}MHz "
                        f"VRAM={last_t.get('vram_mib')}MiB evict={last_t.get('amd_evicted_vram_mib')}MiB RSS={last_t.get('rss_mib')}MiB",
                        flush=True,
                    )
        finally:
            tel.set_context(None, "shutdown")
            stop_srv(proc, lf)
    finally:
        tel.stop()
        req_fh.close()

    total_elapsed_s = time.monotonic() - t_global
    dmesg_after = check_dmesg_amdgpu()
    new_dmesg = [x for x in dmesg_after if x not in dmesg_before]

    # Summarize telemetry & hourly drift
    def stats_of(key):
        vals = [s[key] for s in tel.samples if s.get(key) is not None]
        if not vals:
            return None
        return {
            "min": round(min(vals), 2),
            "median": round(statistics.median(vals), 2),
            "p95": round(sorted(vals)[int(0.95 * (len(vals) - 1))], 2),
            "max": round(max(vals), 2),
            "last": round(vals[-1], 2),
        }

    hourly = {}
    for hr in sorted({r["hour_bucket"] for r in req_records}):
        h_het = [r["agg_tok_s"] for r in req_records if r["hour_bucket"] == hr and r["kind"] == "2slot_adapt_hetero"]
        h_prb = [r["tg"] for r in req_records if r["hour_bucket"] == hr and r["kind"] == "drift_probe_json"]
        h_tel = [s for s in tel.samples if int(s["elapsed_s"] // 3600) + 1 == hr]
        hourly[f"hour_{hr}"] = {
            "n_reqs": sum(1 for r in req_records if r["hour_bucket"] == hr),
            "hetero_agg_median": round(statistics.median(h_het), 2) if h_het else None,
            "probe_json_tg_median": round(statistics.median(h_prb), 2) if h_prb else None,
            "temp_junction_median_c": round(statistics.median(s["temp_junction_c"] for s in h_tel if s.get("temp_junction_c") is not None), 2) if h_tel else None,
            "power_median_w": round(statistics.median(s["power_w"] for s in h_tel if s.get("power_w") is not None), 2) if h_tel else None,
            "rss_last_mib": h_tel[-1].get("rss_mib") if h_tel else None,
            "vram_max_mib": max((s["vram_mib"] for s in h_tel if s.get("vram_mib") is not None), default=None),
            "evicted_vram_max_mib": max((s["amd_evicted_vram_mib"] for s in h_tel if s.get("amd_evicted_vram_mib") is not None), default=None),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bin_dir": args.bin_dir,
        "draft_vocab_map": args.draft_vocab_map,
        "asym_mode": args.asym_mode,
        "extra_args": args.extra_args,
        "target_hours": args.hours,
        "actual_elapsed_s": round(total_elapsed_s, 1),
        "actual_hours": round(total_elapsed_s / 3600.0, 3),
        "total_cycles": cycle,
        "total_requests": len(req_records),
        "error_count": len(errors),
        "errors": errors,
        "new_dmesg_amdgpu_alerts": new_dmesg,
        "telemetry_samples": len(tel.samples),
        "telemetry_summary": {
            k: stats_of(k)
            for k in (
                "temp_edge_c", "temp_junction_c", "temp_mem_c", "hotspot_edge_delta_c",
                "fan_rpm", "power_w", "sclk_mhz", "mclk_mhz", "gpu_busy_pct",
                "vram_mib", "gtt_mib", "drm_vram_mib", "drm_gtt_mib", "amd_evicted_vram_mib", "rss_mib",
            )
        },
        "hourly_drift": hourly,
    }
    sp = os.path.join(args.out_dir, "soak_summary.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== 4-Hour Soak Complete ===", flush=True)
    print(json.dumps({"actual_hours": summary["actual_hours"], "total_requests": summary["total_requests"], "error_count": summary["error_count"], "hourly_drift": hourly}, indent=2), flush=True)
    print(f"Saved: {sp}", flush=True)


if __name__ == "__main__":
    main()
