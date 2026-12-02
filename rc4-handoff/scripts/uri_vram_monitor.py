#!/usr/bin/env python3
"""Read-only amdgpu sysfs VRAM & GTT monitor for URI (works on Mesa RADV Vulkan with zero ROCm/sudo)."""

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import threading
from uri_gpu_memory import guard, drm_clients

URI_GPU_PCI = "0000:03:00.0"


def discover_amdgpu_card(preferred_card: str | None = None, *,
                         root: Path = Path("/sys/bus/pci/devices")) -> str | None:
    dev = root / URI_GPU_PCI
    try:
        if (dev / "vendor").read_text().strip() != "0x1002" or (dev / "device").read_text().strip() != "0x7590":
            return None
        if preferred_card and not (dev / "drm" / preferred_card).is_dir():
            return None
        if not (dev / "mem_info_vram_total").is_file():
            return None
    except OSError:
        return None
    return str(dev)


class BenchmarkMemoryGuard:
    """Read-only telemetry plus a bounded stop of the benchmark's own child."""
    def __init__(self, dev_dir, output):
        if not dev_dir:
            raise RuntimeError("URI RX 9060 XT not found at expected PCI address")
        self.dev = Path(dev_dir)
        self.output = Path(output)
        labels = [p for p in self.dev.glob("hwmon/hwmon*/temp*_label")
                  if p.read_text().strip() == "junction"]
        if len(labels) != 1:
            raise RuntimeError("junction sensor not verified")
        self.sensor = labels[0].with_name(labels[0].name.replace("_label", "_input"))
        self.total_v = self.read("mem_info_vram_total")
        self.total_g = self.read("mem_info_gtt_total")
        self.idle_v = self.read("mem_info_vram_used")
        self.idle_g = self.read("mem_info_gtt_used")
        if self.idle_v > 1300 * 1048576 or int(self.sensor.read_text()) >= 90000:
            raise RuntimeError("URI GPU is not idle and cool; no benchmark started")
        guard(self.total_v, self.idle_v, self.total_g, self.idle_g, self.idle_g, int(self.sensor.read_text()))
        self.proc = None
        self.failure = None
        self.stop_event = threading.Event()
        self.worker = None

    def read(self, field):
        return int((self.dev / field).read_text())

    def sample(self):
        now = time.monotonic()
        v = self.read("mem_info_vram_used")
        g = self.read("mem_info_gtt_used")
        t = int(self.sensor.read_text())
        row = dict(monotonic_s=now, vram_bytes=v, device_gtt_bytes=g,
                   device_gtt_delta_bytes=g-self.idle_g, junction_mC=t)
        if self.proc is not None and now >= self.next_fd_read:
            row["server_drm_client_resident_bytes"] = drm_clients(
                Path("/proc") / str(self.proc.pid) / "fdinfo", URI_GPU_PCI)
            self.next_fd_read = now + 1
        with self.output.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        guard(self.total_v, v, self.total_g, g, self.idle_g, t)

    def _watch(self):
        while not self.stop_event.is_set():
            try:
                self.sample()
            except Exception as exc:
                self.failure = f"{type(exc).__name__}: {exc}"
                if self.proc.poll() is None:
                    try:
                        self.proc.terminate()
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            self.proc.kill()
                        except ProcessLookupError:
                            pass
                    except ProcessLookupError:
                        pass
                return
            self.stop_event.wait(0.25)

    def start(self, proc):
        self.proc = proc
        self.next_fd_read = 0
        self.worker = threading.Thread(target=self._watch, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(5)
            if self.worker.is_alive():
                raise RuntimeError("benchmark watchdog did not stop")

    def verify_recovery(self):
        if self.proc is not None and self.proc.poll() is None:
            raise RuntimeError("benchmark child still running")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if (self.read("mem_info_vram_used") <= self.idle_v + 32*1048576
                    and self.read("mem_info_gtt_used") <= self.idle_g + 16*1048576):
                break
            time.sleep(0.4)
        else:
            raise RuntimeError("URI GPU did not recover after benchmark")
        if self.failure:
            raise RuntimeError("URI benchmark stopped: " + self.failure)


def read_mem_snapshot(dev_dir: str | None) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    if not dev_dir:
        return {
            "timestamp_utc": ts,
            "available": False,
            "vram_used_mib": None,
            "vram_total_mib": None,
            "gtt_used_mib": None,
            "gtt_total_mib": None,
        }

    def read_mib(fname: str) -> float | None:
        p = os.path.join(dev_dir, fname)
        try:
            return round(int(open(p).read().strip()) / (1024 * 1024), 2)
        except Exception:
            return None

    return {
        "timestamp_utc": ts,
        "available": True,
        "device_dir": dev_dir,
        "vram_used_mib": read_mib("mem_info_vram_used"),
        "vram_total_mib": read_mib("mem_info_vram_total"),
        "gtt_used_mib": read_mib("mem_info_gtt_used"),
        "gtt_total_mib": read_mib("mem_info_gtt_total"),
    }


class SysfsMemoryPoller:
    """In-process background poller tracking startup and workload peak VRAM/GTT."""

    def __init__(self, interval_s: float = 0.2, preferred_card: str | None = None):
        import threading

        self.interval_s = interval_s
        self.dev_dir = discover_amdgpu_card(preferred_card)
        self._stop = threading.Event()
        self._thread = None
        self.samples: list[dict] = []

    def snapshot(self) -> dict:
        return read_mem_snapshot(self.dev_dir)

    def start(self) -> None:
        import threading

        self.samples.clear()
        self._stop.clear()

        def _loop():
            while not self._stop.is_set():
                self.samples.append(read_mem_snapshot(self.dev_dir))
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        vram_vals = [s["vram_used_mib"] for s in self.samples if s.get("vram_used_mib") is not None]
        gtt_vals = [s["gtt_used_mib"] for s in self.samples if s.get("gtt_used_mib") is not None]
        return {
            "available": self.dev_dir is not None,
            "device_dir": self.dev_dir,
            "sample_count": len(self.samples),
            "peak_vram_used_mib": max(vram_vals) if vram_vals else None,
            "min_vram_used_mib": min(vram_vals) if vram_vals else None,
            "peak_gtt_used_mib": max(gtt_vals) if gtt_vals else None,
            "min_gtt_used_mib": min(gtt_vals) if gtt_vals else None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only amdgpu sysfs VRAM/GTT monitor")
    parser.add_argument("--card", default=None, help="Optional DRM card name (e.g. card1)")
    parser.add_argument("--interval", type=float, default=0.25, help="Polling interval seconds")
    parser.add_argument("--once", action="store_true", help="Print a single JSON snapshot and exit")
    parser.add_argument("--out", default=None, help="Optional JSONL path for continuous samples")
    args = parser.parse_args()

    dev_dir = discover_amdgpu_card(args.card)
    if args.once:
        print(json.dumps(read_mem_snapshot(dev_dir), indent=2))
        return 0

    stop_flag = False

    def _handle_sig(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    peak_vram = None
    peak_gtt = None
    fh = open(args.out, "w") if args.out else None
    try:
        while not stop_flag:
            snap = read_mem_snapshot(dev_dir)
            if snap["vram_used_mib"] is not None:
                peak_vram = snap["vram_used_mib"] if peak_vram is None else max(peak_vram, snap["vram_used_mib"])
            if snap["gtt_used_mib"] is not None:
                peak_gtt = snap["gtt_used_mib"] if peak_gtt is None else max(peak_gtt, snap["gtt_used_mib"])
            line = json.dumps(snap)
            if fh:
                fh.write(line + "\n")
                fh.flush()
            else:
                print(line, flush=True)
            time.sleep(args.interval)
    finally:
        if fh:
            fh.close()
    print(json.dumps({"peak_vram_used_mib": peak_vram, "peak_gtt_used_mib": peak_gtt}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
