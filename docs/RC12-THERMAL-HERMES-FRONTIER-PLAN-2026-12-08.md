# RC12 Thermal Efficiency, Hermes Hardening, & Frontier Eval Plan (December 8, 2026)

## 1. Objective & Recommended Execution Order (`3 → 1 → 2`)

With **immutable RC12 (`1b0c4351c`, Ternary Bonsai 2.5 27B `PTQ1_0-mtp`, `6.22 GB`)** now cut over to live Hermes dual-mode routing and `--reasoning-budget 6144` safety-net protection ([December 8 Results Report](RC12-REASONING-BUDGET-RESULTS-2026-12-08.md)), three high-ROI follow-up tracks remain. They are intentionally ordered **`Track 1 (Thermal/Power) → Track 2 (Hermes E2E Hardening) → Track 3 (Gap-Closing & Frontier Evals)`** so that cooler, throttle-free GPU operation benefits both the multi-hour frontier benchmark sweep and all ongoing daily Hermes sessions:

1. **Track 1 — RX 9060 XT Sustained Thermal & Power-Efficiency Sweep (~20m):** Measure whether a modest board power cap (`160 W` default → `145 W` / `135 W` / `125 W`, hardware range `112–182 W`) drops sustained dual-slot junction temperature from `89–94 °C` into the `75–84 °C` band with `< 3%` throughput impact, eliminating `94 °C` cooldown pauses during long agent runs. *(Root/owner-approved `hwmon` write only; if root access is not granted in-session, run a read-only thermal/power/fan baseline characterization and skip directly to Track 2.)*
2. **Track 2 — Live Hermes & Librarian End-to-End Hardening & Workflow Benchmark (~40m):**
   - Eliminate the Phase 0-discovered **`reasoning_effort: "high"` HTTP 400 trap** (`bonsai-rc12`'s Qwen3.5 Jinja template accepts `none`, `low`, `medium`, `xhigh` and rejects `"high"`).
   - Benchmark real end-to-end Hermes + Librarian multi-turn workflows (prefix-cache reuse, tool loops, code editing, and subagent delegation at `B=4096`) under the live dual-mode configuration.
   - Evaluate whether a compact `B=256` tool-calling profile (`90.5%` parallel / `86.7%` irrelevance) adds value for parallel-tool workflows compared to `nothink`.
3. **Track 3 — Close Last Budget-Capped Eval Gaps & Un-Saturated Frontier Benchmarks (Zero GPU Downtime, ~4–6h):**
   - **`IFEval` (`n=541`) at `B=1536` (`max_tokens=3072`):** Test recovery of uncapped `think`'s `95.0%` non-truncated strict accuracy (`80.0%` baseline with `15.7%` word-count truncations).
   - **`AIME 2024 + AIME 2025` (`n=60`: `30 + 30`) at `B=6144` (and `B=12288` if budget-hit `> 25%`):** Un-saturated competition math benchmark now that `MATH-500` is saturated at `98.20%`.
   - **Complete `MMLU-Pro` Stratified 1,400 at `B=4096` (`max_tokens=5120`):** Run the remaining `1,100` items (`11` categories × `100`, exact `seed=42` IDs) and merge with the already-completed `300`-item `law + engineering + math` JSONL (`77.00%`) to obtain the true 14-category budget-capped `MMLU-Pro` score.
   - **Un-Saturated Agentic / Coding Frontier (`BFCL v3 Multi-Turn Base`, `n=200`, or `LiveCodeBench` recent slice):** Directly tests multi-turn state/tool loops (`nothink` vs. `B=256`/`B=1024`) and competition-level coding beyond `HumanEval+` (`93.3%`).
4. **Track 4 — Unified Sanitized Report & SSH GitHub Publish:** Publish `docs/RC12-THERMAL-HERMES-FRONTIER-RESULTS-2026-12-XX.md`, update `README.md` and `docs/HANDOFF.md`, pass the strict `0`-hit sanitization scan, and push to `main`.

---

## 2. Target System & Protocol Anchors

- **Immutable Release:** `releases/rc12-vulkan-bonsai` (`1b0c4351c`, `bonsai-rc12`, `2×64K` slots, `--reasoning auto --reasoning-budget 6144`, steady-state VRAM `11,481 MiB`). **No recompilation or kernel changes.**
- **GPU Telemetry & Power Limits (`card1`, RX 9060 XT `gfx1200`):**
  - Default board power cap: `160 W` (`power1_cap = 160000000` µW); hardware-supported range `112 W – 182 W` (`112000000 – 182000000` µW).
  - Hard thermal ceiling: `< 100 °C` junction (`soft_throttle_c = 94.0 °C` → cool to `<= 84.0 °C`).
- **Strict Scoring Discipline:** Score `choices[0].message.content` (or `tool_calls`) ONLY; always reserve `max_tokens = B + R` (`R >= 1024`, `1536` for code/math); persist resumable per-item JSONLs locally outside the public repository.
- **Zero Unnecessary Downtime:** Track 3 runs 100% per-request against the live server without restarting Hermes. Any service restart required in Track 2 must hold `/dev/dri/renderD128` open across the restart if the model service is touched (Hermes UI/gateway restarts do not touch the GPU).

---

## 3. Detailed Phase Breakdown

### Phase 1 — RX 9060 XT Sustained Thermal & Power-Efficiency Sweep (~20m)
- Record idle + sustained 2-slot decode/prefill baseline (`160 W` default) measuring `junction_c`, `edge_c`, `mem_c`, `power1_average`, `fan1_input`, `pwm1`, and aggregate `tok/s` on a fixed 3-minute dual-slot synthetic workload.
- **If owner/root approval is available to adjust `power1_cap`:**
  - Sweep `power1_cap ∈ {145 W, 135 W, 125 W}` on the exact same 3-minute dual-slot workload, logging steady-state `junction_c`, `mem_c`, `fan1_input`, `tok/s`, and `tok/s per Watt`.
  - Select the Pareto knee (target: `<= 84 °C` sustained junction with `<= 3%` decode throughput loss, zero `94 °C` pauses).
  - Document the optional persistent `systemd` / `udev` power-cap unit (or keep temporary for the session unless the owner explicitly approves persistence).
- **If running without root write privilege to `hwmon`:** Log the complete `160 W` thermal/power/fan profile as a read-only diagnostic and proceed cleanly to Phase 2 without attempting any privilege bypass.

### Phase 2 — Live Hermes & Librarian End-to-End Hardening & Workflow Benchmark (~40m)
1. **Fix / Guard `reasoning_effort: "high"` HTTP 400 Trap:**
   - Inspect Hermes's `route_supported_efforts()` (`agent/reasoning_effort.py`) and `managed_reasoning_efforts()` (`hermes_cli/local_runtime/capabilities.py`). Because `bonsai-rc12` runs as an external `custom` OpenAI-compatible server, Hermes falls back to `OPENAI_COMPAT_WIRE_EFFORTS` (which allows `"high"`), causing an HTTP 400 on `bonsai-rc12` (`supported: none, low, medium, xhigh`).
   - Implement the cleanest non-invasive guard (config-level or minimal backed-up local patch/override that probes or clamps `custom` `bonsai-rc12` efforts onto `("none", "low", "medium", "xhigh")` so requesting `"high"` clamps cleanly to `"medium"` instead of returning HTTP 400), and verify with a live test request through Hermes's transport layer.
2. **End-to-End Hermes + Librarian Multi-Turn Workflow Suite:**
   - Exercise 5 realistic multi-turn workflows against the live dual-mode Hermes stack:
     1. Fast interactive Q&A + formatting (`agent: none`)
     2. Librarian note-search + draft-submission flow (`librarian: none`, `approved_obsidian` + `bonsai_drafts` tool schemas)
     3. Parallel multi-tool dispatch comparing `nothink` vs. `B=256` (`90.5%` parallel / `86.7%` irrelevance)
     4. Multi-turn code debugging & patch generation (`B=2560` + `cache_prompt: true`, measuring prefix-cache hit %)
     5. Delegated deep STEM/analysis turn (`delegation: medium`, `B=4096`, confirming clean bounded completion and `0` empty responses)
   - Verify all 3 Hermes user services (`hermes-inference-model`, `hermes-inference-ui`, `hermes-inference-dashboard`) remain `active (running)` with `card1` `active` at `~11,481 MiB` VRAM.

### Phase 3 — Gap-Closing & Un-Saturated Frontier Benchmarks (Zero Downtime, ~4–6h)

| Benchmark | Split / `n` | Budget `B` (`max_tokens`) | Reference Baseline | Target Outcome |
|---|---|---:|---|---|
| **IFEval** | `google/IFEval` (`541`) | `1536` (`3072`) | `nothink 78.7%` / uncapped `think 80.0%` (`95.0%` non-trunc) | Recover `~90%–93%+` prompt-strict & `> 92%` inst-strict with `< 1%` empty `content` |
| **AIME 2024 + 2025** | Combined `60` (`30 + 30`, integer `000–999`) | `6144` (`7680`), optional `12288` (`13824`) | Un-saturated frontier math (beyond `98.2%` MATH-500) | Establish true Olympiad math ceiling at `6.22 GB` |
| **MMLU-Pro Full 1,400** | Remaining `1,100` (`11` cats × `100`, `seed=42`) + merge `300` | `4096` (`5120`) | `nothink 68.79%` / uncapped `think 68.64%` (`77.0%` on 300-slice) | Establish complete 14-category budget-capped `MMLU-Pro` score (expected `~80%–84%`) |
| **Frontier Agentic / Coding** | `BFCL v3 multi_turn_base` (`200`) **or** `LiveCodeBench` recent slice (`~150–200`) | `nothink` vs. `B=256` (BFCL) / `B=2560` (LCB) | Beyond `93.3%` HumanEval+ / single-turn BFCL | Quantify multi-turn tool-loop & competition coding capability |

### Phase 4 — Unified Sanitized Report & SSH GitHub Publish
- Publish `docs/RC12-THERMAL-HERMES-FRONTIER-RESULTS-2026-12-XX.md` covering Track 1 thermal/efficiency curves, Track 2 Hermes hardening + E2E workflow telemetry, and Track 3 complete capability + frontier tables.
- Update `README.md` and `docs/HANDOFF.md`, verify `0` sanitization hits (no local usernames, home directory paths, private IPs, tailnet domains, credentials, live configs, or raw `.jsonl` files), and push via SSH to `anpao47/URI-bonsai-2.5` (`main`).
