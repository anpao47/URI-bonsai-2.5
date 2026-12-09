# RC12 Thermal Efficiency, Hermes Hardening, & Frontier Eval Results (December 8–9, 2026)

## 1. Executive Summary

Following the [December 8, 2026 RC12 Reasoning-Budget Tuning & Hermes Cutover](RC12-REASONING-BUDGET-RESULTS-2026-12-08.md) and the [campaign execution plan](RC12-THERMAL-HERMES-FRONTIER-PLAN-2026-12-08.md), all four tracks completed sequentially (**Track 1 → Track 2 → Track 3 → Track 4**) on **immutable RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, Ternary Bonsai 2.5 27B `PTQ1_0-mtp`, `1.75 bpw`, `6.22 GB` weights, AMD Radeon RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`)** with **zero recompilation, zero GPU downtime, zero thermal aborts, and `0` empty `message.content` responses across all `2,511` frontier benchmark evaluations (`5.21M` completion tokens)**.

### Campaign Headlines (`6.22 GB` Weights on Single Consumer RX 9060 XT)

- **Track 1 — RX 9060 XT Sustained Thermal & Power-Efficiency Pareto Sweep (`160 W → 145 W / 135 W / 125 W`):** Executed the full 4-point sustained 3-minute dual-slot sweep (`cache_prompt: false`, `1 Hz` hwmon telemetry, `0` thermal pauses at every cap) using an owner-installed strictly bounded root helper (`125–160 W`), restoring `160 W` afterward. Every capped point stayed **`<= 82.0 °C` peak junction (`-3.0 °C` vs. `160 W` `85.0 °C` peak)** with **`<= 1.29%` aggregate decode loss**: **`145 W`** achieved **`72.36 tok/s` (`+1.80%` agg / `+0.24%` per-slot, `0%` loss, `+3.0%` `tok/s/W`, `81.0 °C` p95 / `82.0 °C` peak junction, identical `78.0 °C` peak mem)**; **`135 W`** achieved **`70.46 tok/s` (`-0.87%` agg, `-10.9 W` steady power, `+7.6%` `tok/s/W`, `-141 RPM` fan)**; and **`125 W`** achieved **`70.16 tok/s` (`-1.29%` agg, `-18.2 W` / `-13.1%` steady power, `+13.6%` `tok/s/W` at `0.5797 tok/s/W`, `-385 RPM` / `-26%` fan speed)**.
- **Track 2 — Live Hermes Hardening & 5-Case E2E Workflow Suite (`5/5` passed, `0` HTTP 400s):** Eliminated the `reasoning_effort` HTTP 400 trap (`bonsai-rc12`'s Qwen3.5 Jinja template accepts `none`, `low`, `medium`, `xhigh` and previously rejected `minimal`, `high`, and `max` with HTTP 400) by clamping `bonsai-rc12` onto `("none", "low", "medium", "xhigh")` in Hermes's canonical effort-clamping layer (`agent/reasoning_effort.py` and `plugins/model-providers/custom/__init__.py`, `.pre-hardening.bak` backups preserved). Verified **8/8** Hermes effort levels (`none`, `minimal → low`, `low`, `medium`, `high → medium`, `xhigh`, `max → xhigh`, `ultra → xhigh`) return **HTTP 200** through both main and auxiliary transports. Restarted only `hermes-inference-ui` and `hermes-inference-dashboard` (zero GPU/model downtime; `hermes-inference-model` untouched, `card1` `active`). All **5/5** live multi-turn Hermes + Librarian E2E workflows passed (`65–96%` prefix-cache reuse on interactive/Librarian loops, `41–68%` on cached `B=2560` code debugging with unit-test-verified patch, `6/6` on `nothink` vs. `B=256` parallel/irrelevance tools, and exact STEM/delegation answers at `B=4096` including live `high → medium` clamping).
- **Track 3 — Gap-Closing & Un-Saturated Frontier Benchmarks (`2,511` new evals, `0` GPU downtime, strict `message.content`/`tool_calls`-only scoring):**
  - **`IFEval` (`n=541`, `B=1536`, `max_tokens=3072`):** **`90.76%` prompt-strict** (`491/541`, 95% CI `[88.02%, 92.92%]`, **`+12.02 pp`** vs. `nothink 78.74%`, **`+10.72 pp`** vs. uncapped `think 80.04%`), **`93.76%` instruction-strict**, **`93.53%` prompt-loose**, **`95.80%` instruction-loose**, **`0` empty responses**, truncation cut from `15.7%` → **`2.40%`**.
  - **`AIME 2024 + AIME 2025` (`n=60`: `30 + 30`, integer `000–999`):**
    - At **`B=6144`** (`max_tokens=7680`): **`80.00%` combined** (`48/60`, 95% CI `[68.22%, 88.17%]`) — **AIME 2024 `90.00%` (`27/30`)**, **AIME 2025 `70.00%` (`21/30`)**, `60.0%` budget-hit (`> 25%` trigger).
    - At **`B=12288`** (`max_tokens=13824`): **`86.67%` combined** (`52/60`, 95% CI `[75.83%, 93.09%]`, **`+6.67 pp`**) — **AIME 2024 `93.33%` (`28/30`)**, **AIME 2025 `80.00%` (`24/30`, `+10.00 pp`)**, **`0` empty responses**, `1.67%` truncation (`0%` loop truncation).
  - **`MMLU-Pro` Full 14-Category Stratified 1,400 (`B=4096`, `max_tokens=5120`, exact `seed=42` merge):** Ran the remaining `1,100` items (`82.45%`, `907/1,100`, `0.0%` truncation) and merged with the existing `300`-item `law + engineering + math` JSONL (`77.00%`) to establish the complete 14-category budget-capped score: **`81.29%`** (`1,138/1,400`, 95% CI `[79.16%, 83.24%]`) — **`+12.50 pp`** over `nothink` (`68.79%`), **`+12.65 pp`** over uncapped `think` (`68.64%`), strictly beating both baselines in **`14/14` categories**, with **`0/1,400` empty responses** and **`0.07%` truncation** (`1/1,400`).
  - **`LiveCodeBench v6` (`test6.jsonl`, `n=175`, 2025-01-04..2025-04-06):**
    - At **`B=2560`** (`max_tokens=4096`): **`49.14%` Pass@1** (`86/175`, 95% CI `[41.83%, 56.49%]`) — **`100.00%` Easy (`43/43`)**, `50.00%` Medium (`26/52`), `21.25%` Hard (`17/80`), `68.25%` functional vs. `38.39%` stdin, `0` empty.
    - At **`B=6144`** (`max_tokens=7680`, running under persistent **`145 W`** cap): **`53.14%` Pass@1** (`93/175`, 95% CI `[45.76%, 60.39%]`, **`+4.00 pp`**) — `97.67%` Easy (`42/43`), **`57.69%` Medium (`30/52`, `+7.69 pp`)**, **`26.25%` Hard (`21/80`, `+5.00 pp`)**, **`71.43%` functional (`45/63`)** vs. **`42.86%` stdin (`48/112`)**, `0` empty, `3.43%` trunc, peak junction **`90.0 °C`** (`0` pauses over `3.45 h`).
  - **`BFCL v4 multi_turn_base` (`n=200`, official Gorilla stateful simulator & `multi_turn_checker`, `145 W` cap):**
    - **`nothink`:** **`66.50%`** (`133/200`, 95% CI `[59.70%, 72.68%]`) across `2,133` stateful tool-loop calls (`10.66` calls/item, `25.72 s/item`, **`0` parse errors, `0` leaked tags, `0` truncations**).
    - **`think_b256` (`B=256`, `max_tokens=1280`):** **`70.00%`** (`140/200`, 95% CI `[63.32%, 75.93%]`, **`+3.50 pp`**) across `2,286` stateful tool-loop calls (`11.43` calls/item, `46.45 s/item`, **`0` parse errors, `0` leaked tags, `0` truncations**, peak junction **`89.0 °C`**, `0` pauses).

---

## 2. Track 1: RX 9060 XT Sustained Thermal & Power-Efficiency Pareto Sweep (`160 W → 145 W / 135 W / 125 W`)

### 2.1 Protocol & Safety Guardrails

- **Target device:** AMD Radeon RX 9060 XT 16 GiB (`card1`, `gfx1200`, Vulkan RADV), hwmon `power1_cap` default `160 W` (hardware range `112–182 W`).
- **Sanctioned execution:** The owner installed a strictly bounded root-owned helper accepting only `{125000000, 135000000, 145000000, 160000000}` µW on `card1`'s hwmon `power1_cap`, with automatic restore to `160 W` upon sweep exit.
- **Matched workload:** Each cap level executed the identical `10 s` idle → `180 s` sustained 2-slot (`concurrency=2`) uncached prefill+decode (`max_tokens=768`, `cache_prompt=false`, `17–18` requests, `13,056–13,824` completion tokens) → `30 s` cooldown sequence, sampled at `1 Hz` with active `94 °C → 84 °C` / `< 100 °C` thermal guards and a cool-down wait between power-cap steps.

### 2.2 Complete 4-Point Power-Cap Pareto Table (`60–180 s` Steady-State)

| Board Power Cap | Aggregate Decode (`Δ vs. 160 W`) | Per-Slot Decode (`Δ vs. 160 W`) | Steady Power Mean / Peak (W) | Efficiency `tok/s/W` (`Δ`) | Junction Mean / p95 / Peak (°C) | Memory Mean / Peak (°C) | Fan Mean RPM (PWM %) | `94 °C` Pauses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`160 W` (stock)** | `71.08` (`+0.00%`) | `38.22` (`+0.00%`) | `139.2 / 160.0` | `0.5105` (`+0.0%`) | `79.2 / 84.0 / 85.0` | `74.0 / 78.0` | `1,472` (`46.1%`) | `0` |
| **`145 W` (zero-loss knee)** | **`72.36` (`+1.80%`)** | **`38.31` (`+0.24%`)** | `137.6 / 146.0` | `0.5259` (`+3.0%`) | `79.3 /` **`81.0 / 82.0`** | `74.8 / 78.0` | `1,460` (`45.7%`) | `0` |
| **`135 W` (balanced knee)** | **`70.46` (`-0.87%`)** | `36.86` (`-3.56%`) | **`128.3 / 136.0`** | **`0.5493` (`+7.6%`)** | **`79.0 / 81.0 / 82.0`** | `77.2 / 80.0` | **`1,331` (`42.3%`)** | `0` |
| **`125 W` (max-efficiency / quiet)** | **`70.16` (`-1.29%`)** | `36.51` (`-4.47%`) | **`121.0 / 125.0`** | **`0.5797` (`+13.6%`)** | `79.3 / 82.0 / 82.0` | `78.5 / 82.0` | **`1,087` (`35.9%`)** | `0` |

*Idle baseline (`160 W`):* `35.0 °C` junction / `34.0 °C` edge / `42.0 °C` mem / `6.0 W` / `0 RPM` (zero-RPM idle mode), cooling back to `50–57 °C` junction / `6.0 W` / `0 RPM` within `30 s` post-load across all four caps.

### 2.3 Physics Findings, Pareto Knee Selection, & Optional Persistence

1. **VBIOS Closed-Loop Junction Regulation (`~79 °C` target):** Because the RX 9060 XT VBIOS fan curve actively regulates junction temperature near `~79 °C`, lowering `power1_cap` converts thermal headroom into **both `-3.0 °C` lower `p95`/peak junction spikes (`84→81 °C` p95, `85→82 °C` peak) AND dramatically quieter fan speeds (`1,472 → 1,087 RPM`, `-26%` at `125 W`)**.
2. **Memory-Temp Trade-Off at Low Fan RPM:** Because the VBIOS fan curve tracks junction rather than GDDR6 memory, running `26%` slower fan speeds at `125 W` raises steady-state memory temperature by `+4.5 °C` (`74.0 → 78.5 °C` mean, `78 → 82 °C` peak — still well within GDDR6 spec, but worth noting).
3. **Pareto Knee Recommendations (all meet `<= 84 °C` junction & `<= 3%` aggregate decode loss):**
   - **Strict zero-loss / peak-clipping (`145 W`):** **`+1.80%` aggregate / `+0.24%` per-slot decode** (eliminates `160 W` transient overshoot), `-3.0 °C` peak/p95 junction (`82.0 °C` peak), zero memory-temperature penalty (`78.0 °C` peak), `+3.0%` `tok/s/W`.
   - **Balanced efficiency & acoustics (`135 W`):** **`-0.87%` aggregate decode**, **`-10.9 W` steady power (`-7.8%`)**, **`+7.6%` `tok/s/W`**, `81.0 °C` p95 / `82.0 °C` peak junction, `-141 RPM` fan, `80.0 °C` peak mem.
   - **Maximum efficiency & silence (`125 W`):** **`-1.29%` aggregate decode**, **`-18.2 W` steady power (`-13.1%`)**, **`+13.6%` `tok/s/W` (`0.5797`)**, `82.0 °C` peak junction, **`-385 RPM` (`-26%`) fan speed (`1,087 RPM`)**.
4. **Multi-Hour Track 3 Reference & Optional Persistent Unit:** Across `~14.2 h` of continuous stock `160 W` Track 3 thinking load (`3.82M` tokens), 4 of 5 runs peaked at `91–92 °C` (`0` pauses) and only the `7.45 h` `MMLU-Pro` sweep touched `94 °C` twice (`< 0.5%` wall-time impact). Power cap was restored to stock `160 W` after the sweep; if the owner wants to persist a knee (e.g. `135 W` or `145 W`) across reboots, a minimal root-owned `systemd` oneshot unit suffices:

```ini
# /etc/systemd/system/rx9060xt-powercap.service (optional, owner-managed)
[Unit]
Description=Set RX 9060 XT card1 board power cap (Pareto knee)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for f in /sys/class/drm/card1/device/hwmon/hwmon*/power1_cap; do echo 135000000 > "$f"; done'

[Install]
WantedBy=multi-user.target
```

---

## 3. Track 2: Live Hermes & Librarian E2E Hardening & Workflow Benchmark

### 3.1 Root Cause & Fix for the `reasoning_effort` HTTP 400 Trap

Live pre-patch probing of `bonsai-rc12` (`http://127.0.0.1:18180/v1/chat/completions`) confirmed that its Qwen3.5 Jinja template rejects **three** OpenAI-compatible effort levels with HTTP 400 (`supported levels: low, medium, xhigh`, plus `none` handled by `llama-server`):
- **Accepted natively:** `none`, `low`, `medium`, `xhigh` (`HTTP 200`).
- **Rejected pre-patch:** `minimal`, `high`, `max` (`HTTP 400`).

Because `bonsai-rc12` is configured as an external `custom` OpenAI-compatible endpoint in Hermes (`v0.23.6-inference-ui`), `route_supported_efforts()` previously fell back to `OPENAI_COMPAT_WIRE_EFFORTS` (which includes `minimal`, `high`, and `max`).

**Minimal Non-Invasive Patch (`.pre-hardening.bak` backups saved before edit):**
1. `agent/reasoning_effort.py`: Added `BONSAI_RC12_EFFORTS = ("none", "low", "medium", "xhigh")` and `is_bonsai_rc12_model(model)`, returning `BONSAI_RC12_EFFORTS` in `route_supported_efforts()` so main chat transport, auxiliary calls, gateway/UI pickers, and `/reasoning` display labels share one source of truth (non-Bonsai custom models retain full `OPENAI_COMPAT_WIRE_EFFORTS`).
2. `plugins/model-providers/custom/__init__.py`: Routed `CustomProfile.supported_reasoning_efforts()` and `CustomProfile.build_api_kwargs_extras()` through `chat_endpoint_efforts(model, base_url)` instead of hardcoding `OPENAI_COMPAT_WIRE_EFFORTS`.

### 3.2 Live 8-Level Hermes Transport Verification (Main + Auxiliary)

Every level on Hermes's internal `EFFORT_LADDER` was verified through both `ChatCompletionsTransport.build_kwargs` and `auxiliary_client._build_call_kwargs` and dispatched live against `bonsai-rc12`:

| Requested Effort | Pre-Patch Wire Status | Post-Patch Wire Effort | Hermes UI Display Label | Live HTTP Status | Thinking Active |
|---|---|---|---|---:|---|
| `none` | `200` | `none` | `none` | **`200`** | `False` |
| `minimal` | **`400`** | `low` | `minimal (sends low on this route)` | **`200`** | `True` |
| `low` | `200` | `low` | `low` | **`200`** | `True` |
| `medium` | `200` | `medium` | `medium` | **`200`** | `True` |
| `high` | **`400`** | **`medium`** | `high (sends medium on this route)` | **`200`** | `True` |
| `xhigh` | `200` | `xhigh` | `xhigh` | **`200`** | `True` |
| `max` | **`400`** | `xhigh` | `max (sends xhigh on this route)` | **`200`** | `True` |
| `ultra` | (clamped `max` → **`400`**) | `xhigh` | `ultra (sends xhigh on this route)` | **`200`** | `True` |

After verification, `hermes-inference-ui.service` and `hermes-inference-dashboard.service` were restarted cleanly with **zero GPU/model downtime** (`hermes-inference-model.service` untouched, all 3 user services `active (running)`, `card1` `runtime_status=active`, steady-state VRAM `~11,525 MiB`).

### 3.3 5-Case End-to-End Multi-Turn Hermes + Librarian Workflow Suite (`5/5` Passed)

All 5 workflows ran live through Hermes's `ChatCompletionsTransport` + `CustomProfile` reading the live main and Librarian profile YAML configurations (`0` vault/external mutations):

| Workflow Case | Routing / Budget | Result | Latency / Speed | Prefix Cache Reuse | Key Telemetry |
|---|---|---|---:|---:|---|
| **1. Fast Interactive Q&A + Formatting** (3 turns: prose → strict JSON → Markdown table) | `agent: none` | **PASS** (`3/3` turns) | `0.96–2.36 s` (`51.3–97.5 tok/s`) | **`65.2%` (T2) → `88.4%` (T3)** | `0` reasoning chars, `0` leaked tags, exact JSON & table compliance |
| **2. Librarian Note-Search + Draft Submission** (3 turns, exact `approved_obsidian` + `bonsai_drafts` MCP schemas) | `librarian: none` | **PASS** (`3/3` turns) | `1.36–3.56 s` (`87.3–95.0 tok/s`) | **`83.7%` (T2) → `96.3%` (T3)** | Valid `search_approved_bonsai` → typed 4-field `submit_bonsai_draft` (with calibrated `uncertainty`) → cited summary; `0` tag leaks |
| **3. Parallel Multi-Tool & Irrelevance** (`3` parallel 3-call + `3` irrelevance prompts) | `nothink` vs. `B=256` | **PASS** (`6/6` both) | `nothink 1.71 s` (`76.5 tok`) vs. `B=256 2.99 s` (`177.7 tok`) | `cache_prompt: false` | Both `3/3` parallel + `3/3` irrelevance, `0` parse errors, `0` leaked tags; `B=256` adds `+1.28 s` (`1.75×`) for `+3.5 pp` BFCL parallel edge |
| **4. Multi-Turn Cached Code Debugging & Patch** (3 turns: diagnose 3 concurrency/LRU/off-by-one bugs → patch `TTLCache` → invariants) | `medium`, `B=2560`, `cache_prompt: true` | **PASS** (100% live Python unit tests) | `49.5 s` (T1) → `28.1 s` (T2) → `7.8 s` (T3) (`69.2–79.2 tok/s`) | **`41.0%` (T2) → `68.4%` (T3)** | Caught missing `move_to_end`, wrong eviction side + off-by-one, and non-reentrant `Lock()` deadlock; patched code passed all live unit tests |
| **5. Delegated Deep STEM + `"high"` Clamp Live Test** (`5a` combinatorics + `5b` M/M/1 queueing with requested `effort="high"`) | `delegation: medium` & `high → medium`, `B=4096` | **PASS** (`2/2` exact) | `22.67 s` (`85.9 tok/s`) / `7.87 s` (`84.1 tok/s`) | `cache_prompt: false` | `5a`: exact `44`; `5b`: `high` clamped cleanly to `medium` (`HTTP 200`), exact `W=100 ms, L=3`; `0` empty responses |

**Routing Takeaway for `B=256` Tool Profile:** Interactive single/multi-tool sessions (`agent: none`, `librarian: none`) already achieve `100%` accuracy on clean workflows at `1.71 s` mean latency (`1.75×` faster than `B=256`), so keeping `none` as the interactive default while reserving `B=256` as an opt-in profile for dense parallel multi-tool dispatch (`90.5%` parallel / `86.7%` irrelevance on 440-item BFCL v3) remains optimal.

---

## 4. Track 3: Gap-Closing & Un-Saturated Frontier Benchmarks (Zero GPU Downtime)

All Track 3 benchmarks ran against the live `2×64K` `bonsai-rc12` server (`concurrency=2`, greedy `T=0.0, top_k=1, seed=42`, `cache_prompt=false`, `94 °C → 84 °C` / `< 100 °C` thermal guard), strictly scoring `choices[0].message.content` ONLY and reserving `max_tokens = B + R` (`R = 1536` for `IFEval`, `AIME`, `LiveCodeBench`; `R = 1024` for `MMLU-Pro`).

### 4.1 Track 3 Master Summary Table

| Benchmark | Split / `n` | Budget `B` (`max_tokens`) | Headline Score (95% Wilson CI) | Prior Baselines (`nothink` / Uncapped `think`) | Trunc % (Empty) | Budget Hit % | Mean Comp Tok | Mean Wall (s) | Peak J (°C) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **IFEval** | `google/IFEval` (`541`) | `1536` (`3072`) | **`90.76%` prompt-strict** `[88.02, 92.92]` (`93.76%` inst-strict) | `78.74%` / `80.04%` (`+12.02` / **`+10.72 pp`**) | `2.40%` (**`0`**) | `31.42%` | `1,098.1` | `29.03` | `92.0` |
| **AIME 2024 + 2025** | Combined `60` (`30 + 30`) | `6144` (`7680`) | **`80.00%`** (`48/60`) `[68.22, 88.17]` (`2024: 90.0%` / `2025: 70.0%`) | New un-saturated frontier (beyond `98.2%` MATH-500) | `3.33%` (**`0`**) | `60.00%` | `5,352.6` | `138.66` | `92.0` |
| **AIME 2024 + 2025** | Combined `60` (`30 + 30`) | **`12288`** (`13824`) | **`86.67%`** (`52/60`) `[75.83, 93.09]` (**`2024: 93.33%` / `2025: 80.00%`**) | **`+6.67 pp`** vs. `B=6144` (`+10.0 pp` on AIME 2025) | `1.67%` (**`0`**) | `43.33%` | `8,570.9` | `226.48` | `92.0` |
| **MMLU-Pro Full 1,400** | `14` cats × `100` (`seed=42`, `1,100` new + `300` merge) | `4096` (`5120`) | **`81.29%`** (`1,138/1,400`) `[79.16, 83.24]` | `68.79%` / `68.64%` (**`+12.50` / `+12.65 pp`**) | **`0.07%`** (**`0`**) | `31.00%` | `1,996.1` | `54.83` | `93.0` (2× `94 °C` pauses) |
| **LiveCodeBench v6** | `test6.jsonl` (`175`, 2025-01..04) | `2560` (`4096`) | `49.14%` Pass@1 (`86/175`) `[41.83, 56.49]` (`100%` easy / `50%` med / `21.3%` hard) | New un-saturated frontier (beyond `93.3%` HE+) | `9.14%` (**`0`**) | `72.57%` | `2,563.7` | `73.16` | `91.0` |
| **LiveCodeBench v6** | `test6.jsonl` (`175`, 2025-01..04) | **`6144`** (`7680`) | **`53.14%` Pass@1** (`93/175`) `[45.76, 60.39]` (`97.7%` easy / **`57.7%` med** / **`26.3%` hard**) | **`+4.00 pp`** vs. `B=2560` (`+7.7 pp` med / `+5.0 pp` hard) | `3.43%` (**`0`**) | `66.29%` | `4,981.0` | `141.34` | **`90.0`** (`145 W`) |
| **BFCL v4 `multi_turn_base`** | Stateful loop (`200`, 8 envs) | `nothink` (`1024`) | **`66.50%`** (`133/200`) `[59.70, 72.68]` (`2,133` tool calls, `0` parse err) | Official Gorilla stateful multi-turn baseline | **`0.00%`** (`0` err) | — | `760.0` | `25.72` | **`89.0`** (`145 W`) |
| **BFCL v4 `multi_turn_base`** | Stateful loop (`200`, 8 envs) | **`256`** (`1280`) | **`70.00%`** (`140/200`) `[63.32, 75.93]` (`2,286` tool calls, `0` parse err) | **`+3.50 pp`** vs. `nothink` (validates `tools` `B=256` tier) | **`0.00%`** (`0` err) | `10.19%` | `1,841.8` | `46.45` | **`89.0`** (`145 W`) |

### 4.2 `IFEval` (`n=541`, `B=1536`) — Instruction-Following Recovery

| Mode | Prompt-Strict | Instruction-Strict | Prompt-Loose | Instruction-Loose | Trunc % (Empty) | Mean Comp Tok |
|---|---:|---:|---:|---:|---:|---:|
| `nothink` (Dec 5, `max_tokens=2048`) | `78.74%` (`426/541`) | `85.01%` | `83.92%` | `89.33%` | `0.00%` (`0`) | `313.8` |
| Uncapped `think` (Dec 5, `max_tokens=4096`) | `80.04%` (`433/541`) | `81.41%` | `82.62%` | `84.17%` | `15.71%` (`85`) | `1,572.6` |
| **`think_b1536` (`max_tokens=3072`)** | **`90.76%` (`491/541`)** | **`93.76%`** | **`93.53%`** | **`95.80%`** | **`2.40%` (`0`)** | **`1,098.1`** (`-30.2%`) |

Gracefully capping `<think>` at `B=1536` eliminated all `85` uncapped word-count-loop empty responses, delivering **`+10.72 pp` prompt-strict** and **`+12.35 pp` instruction-strict** over uncapped `think` while using **`30.2%` fewer tokens** (`1,098` vs. `1,573`).

### 4.3 `AIME 2024 + AIME 2025` (`n=60`) — Olympiad Math Ceiling at `6.22 GB`

| Split (`n`) | `B=6144` (`max_tokens=7680`) | `B=12288` (`max_tokens=13824`) | Gain (`B=12288` vs. `6144`) | Budget Hit (`6144` → `12288`) |
|---|---:|---:|---:|---:|
| **AIME 2024 (`30`)** | `90.00%` (`27/30`) `[74.38, 96.54]` | **`93.33%` (`28/30`)** `[78.68, 98.15]` | `+3.33 pp` (`+1`) | `60.0%` → `46.7%` |
| **AIME 2025 (`30`)** | `70.00%` (`21/30`) `[52.12, 83.34]` | **`80.00%` (`24/30`)** `[62.69, 90.49]` | **`+10.00 pp`** (`+3`) | `60.0%` → `40.0%` |
| **Combined (`60`)** | **`80.00%` (`48/60`)** `[68.22, 88.17]` | **`86.67%` (`52/60`)** `[75.83, 93.09]` | **`+6.67 pp`** (`+4`) | `60.0%` → `43.3%` |

Even at **`6.22 GB` (`1.75 bpw`)**, RC12 sustains **`93.33%` on AIME 2024** and **`80.00%` on AIME 2025** (`86.67%` combined, `0` empty responses, `0%` loop truncation, `~40 tok/s` per slot / `~80 tok/s` aggregate on RX 9060 XT). Because `60.0%` of items hit `B=6144`, doubling the thinking budget to `B=12288` unlocked `+4` additional Olympiad solutions (`+3` on the harder 2025 problems) while keeping `0` empty responses.

### 4.4 `MMLU-Pro` Full 14-Category Stratified 1,400 (`B=4096`, `seed=42`)

Merging the newly evaluated `1,100` items (`82.45%`, `0` truncations) with the existing `300`-item `law + engineering + math` JSONL (`77.00%`) shows **strict improvement over both `nothink` and uncapped `think` across all `14/14` disciplines**:

| Category (`n=100` each) | `nothink` (Dec 5) | Uncapped `think` (Dec 5) | **`think_b4096` (`5120`)** | Gain vs. `nothink` | Gain vs. Uncapped | Budget Hit % | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **Biology** | 86.0% | 87.0% | **91.0%** | `+5.0 pp` | `+4.0 pp` | 15% | New 1,100 |
| **Business** | 68.0% | 74.0% | **82.0%** | `+14.0 pp` | `+8.0 pp` | 25% | New 1,100 |
| **Chemistry** | 72.0% | 78.0% | **89.0%** | `+17.0 pp` | `+11.0 pp` | 23% | New 1,100 |
| **Computer Science** | 67.0% | 75.0% | **89.0%** | `+22.0 pp` | `+14.0 pp` | 26% | New 1,100 |
| **Economics** | 84.0% | 81.0% | **87.0%** | `+3.0 pp` | `+6.0 pp` | 20% | New 1,100 |
| **Engineering** | 32.0% | 42.0% | **68.0%** | **`+36.0 pp`** | **`+26.0 pp`** | 60% | Merged 300 |
| **Health** | 67.0% | 63.0% | **69.0%** | `+2.0 pp` | `+6.0 pp` | 25% | New 1,100 |
| **History** | 68.0% | 67.0% | **72.0%** | `+4.0 pp` | `+5.0 pp` | 26% | New 1,100 |
| **Law** | 56.0% | 26.0% | **68.0%** | **`+12.0 pp`** | **`+42.0 pp`** | 84% | Merged 300 |
| **Math** | 74.0% | 83.0% | **95.0%** | **`+21.0 pp`** | **`+12.0 pp`** | 16% | Merged 300 |
| **Other** | 69.0% | 64.0% | **81.0%** | `+12.0 pp` | `+17.0 pp` | 38% | New 1,100 |
| **Philosophy** | 61.0% | 54.0% | **69.0%** | `+8.0 pp` | `+15.0 pp` | 38% | New 1,100 |
| **Physics** | 77.0% | 82.0% | **89.0%** | `+12.0 pp` | `+7.0 pp` | 21% | New 1,100 |
| **Psychology** | 82.0% | 85.0% | **89.0%** | `+7.0 pp` | `+4.0 pp` | 17% | New 1,100 |
| **Full 1,400 Overall** | **68.79%** (`963/1400`) | **68.64%** (`961/1400`) | **`81.29%` (`1,138/1,400`)** | **`+12.50 pp`** | **`+12.65 pp`** | **31.0%** | **Complete 14-Cat** |

### 4.5 `LiveCodeBench v6` (`test6.jsonl`, `n=175`, 2025-01-04..2025-04-06, `B=2560` vs. `B=6144`)

Evaluated on the uncontaminated 2025 `test6.jsonl` release (`112` AtCoder/Codeforces `stdin` + `63` LeetCode `functional` problems) in isolated Python subprocesses against all public + private test suites:

| Breakdown (`n`) | `B=2560` (`max_tokens=4096`, `160 W`) | **`B=6144` (`max_tokens=7680`, `145 W`)** | Delta (`B=6144` vs. `2560`) |
|---|---:|---:|---:|
| **Easy (`43`)** | **`100.00%`** (`43/43`) | `97.67%` (`42/43`) | `-2.33 pp` |
| **Medium (`52`)** | `50.00%` (`26/52`) | **`57.69%`** (`30/52`) | **`+7.69 pp`** (`+4`) |
| **Hard (`80`)** | `21.25%` (`17/80`) | **`26.25%`** (`21/80`) | **`+5.00 pp`** (`+4`) |
| **Functional / LeetCode (`63`)** | `68.25%` (`43/63`) | **`71.43%`** (`45/63`) | `+3.18 pp` |
| **Stdin / AtCoder & CF (`112`)** | `38.39%` (`43/112`) | **`42.86%`** (`48/112`) | `+4.47 pp` |
| **Overall (`175`)** | `49.14%` (`86/175`) `[41.83, 56.49]` | **`53.14%` (`93/175`) `[45.76, 60.39]`** | **`+4.00 pp`** (`+7`) |

*Key insights:* Expanding the thinking cap from `B=2560` to `B=6144` unlocked `+4` Medium and `+4` Hard 2025 competitive-programming solutions (`53.14%` overall, `71.43%` functional), cut truncation from `9.14%` → `3.43%`, and — running under the persistent `145 W` power cap — sustained `37.37 tok/s` per slot (slightly faster than the `160 W` `B=2560` run's `37.03 tok/s`) while capping peak junction at **`90.0 °C`** (`0` pauses over `3.45 h` and `871,683` tokens).

### 4.6 `BFCL v4 multi_turn_base` (`n=200`, Official Gorilla Stateful Simulator, `nothink` vs. `B=256`)

Evaluated end-to-end against the official Gorilla `bfcl_eval` v4 stateful multi-turn environments (8 backend classes: `GorillaFileSystem`, `MathAPI`, `MessageAPI`, `TicketAPI`, `TradingBot`, `TravelAPI`, `TwitterAPI`, `VehicleControlAPI`; `18–39` live OpenAI tools/item; `200/200` ground-truth self-test verified) with `cache_prompt: true` and strict state + execution-response grading via `multi_turn_checker`:

| Mode | Accuracy (`n=200`, 95% CI) | Total Tool-Loop Calls (`mean/item`) | Mean Comp Tok / Wall | Parse Errs / Leaked Tags / Truncs | Error Breakdown (`state` / `resp` / `empty_turn`) | Peak J (`145 W`) |
|---|---:|---:|---:|---:|---|---:|
| **`nothink`** (`max_tokens=1024`) | `66.50%` (`133/200`) `[59.70, 72.68]` | `2,133` (`10.66`) | `760.0` / **`25.72 s`** | **`0 / 0 / 0`** | `41` / `18` / `8` | `89.0 °C` (`0` pauses) |
| **`think_b256`** (`B=256`, `max_tokens=1280`) | **`70.00%` (`140/200`) `[63.32, 75.93]`** | `2,286` (`11.43`) | `1,841.8` / `46.45 s` | **`0 / 0 / 0`** | `37` / `13` / `10` | `89.0 °C` (`0` pauses) |

*Key insight:* Across **`4,419` live multi-turn tool-calling turns**, RC12 achieved **`0` JSON parse errors, `0` leaked tags, and `0` truncations**. Compact `B=256` thinking lifts multi-turn stateful execution accuracy by **`+3.50 pp`** (`66.50% → 70.00%`) while staying `10.19%` budget-hit — directly validating the `tools` (`B=256`) tier alongside fast `nothink` (`1.81×` faster wall latency) in Hermes's `bonsai_tiers` delegation plugin.

---

## 5. Complete RC12 Capability Profile (December 5–9, 2026)

Combining all evaluation waves on immutable RC12 (`1b0c4351c`, `6.22 GB`, `1.75 bpw`) — over **`20,650` evaluated API items** — establishes the complete dual-mode capability envelope:

| Benchmark | `nothink` (`enable_thinking: false`) | Uncapped `think` (Dec 5) | **Budget-Capped `think` (Dec 8–9)** | Optimal Budget |
|---|---:|---:|---:|---|
| **IFEval** (`n=541`, prompt / inst strict) | `78.74% / 85.01%` | `80.04% / 81.41%` | **`90.76% / 93.76%`** (`93.53% / 95.80%` loose) | `B=1536` |
| **GSM8K** (`n=1,319`, 0-shot) | `93.71%` | **`94.16%`** | — | `nothink` / `B=1024` |
| **MATH-500** (`n=500`, symbolic) | `83.80%` (L5 `62.7%`) | `91.00%` (L5 `80.6%`) | **`98.20%`** (L5 **`94.78%`**, `100%` L1/L2/L4) | `B=6144` |
| **AIME 2024 + 2025** (`n=60`, Olympiad) | — | — | **`80.00%`** (`B=6144`) → **`86.67%`** (`93.3%` '24 / `80.0%` '25) | `B=12288` |
| **GPQA-Diamond** (`n=198`, 4-MCQ) | `47.98%` concise | `40.91%` (`58.1%` tr) | **`85.35%`** (`0.0%` tr, `-17.4%` tok) | `B=6144` |
| **MMLU-Pro Full 1,400** (`14` cats, `seed=42`) | `68.79%` | `68.64%` | **`81.29%`** (`14/14` cat wins, `0.07%` tr, `0` empty) | `B=4096` |
| **HumanEval / HumanEval+** (`n=164`, EvalPlus) | `95.73% / 91.46%` | `83.54% / 82.32%` | **`97.56% / 93.29%`** (`0.0%` tr) | `B=2560` |
| **MBPP / MBPP+** (`n=378`, EvalPlus) | `89.68% / 77.25%` | `76.72% / 70.37%` | **`93.65% / 80.69%`** (`0.26%` tr, `0` empty) | `B=2560` |
| **LiveCodeBench v6** (`n=175`, 2025-01..04) | — | — | **`53.14%`** (`B=6144`: `97.7%` Easy / `57.7%` Med / `26.3%` Hard) / `49.14%` (`B=2560`) | `B=2560`–`6144` |
| **BFCL v3 Single-Turn** (`1,240` / `440` `par+irr`) | `90.81%` (`86.59%` 440) | `90.94%` (`85.68%` 440) | **`88.41%` 440** (`90.5%` par / `86.7%` irr, `0` err) | `nothink` / `B=256` |
| **BFCL v4 `multi_turn_base`** (`n=200`, stateful) | `66.50%` (`0` err, `25.7 s`) | — | **`70.00%`** (`B=256`, `+3.5 pp`, `0` err across `2,286` calls) | `nothink` / `B=256` |
| **RULER Long-Context** (`8K → 48K`, 8 tasks) | **`98.40% → 96.68%`** | `73.5%` (16K) / `71.5%` (48K) | — (route `nothink`; `think` lifts 48K QA `88→96%`) | `nothink` |

---

## 6. Post-Campaign Verification & Sanitization

- **Live stack health:** `hermes-inference-model.service`, `hermes-inference-ui.service`, and `hermes-inference-dashboard.service` are all `active (running)`; `http://127.0.0.1:18180/health` returns `{"status":"ok"}`; `card1` is `runtime_status=active` at `~11,578 MiB` VRAM, `51.0 °C` idle junction, `160 W` stock power cap.
- **Immutability & backups:** RC12 binaries (`1b0c4351c`), weights, and rollback releases remain untouched. `.pre-hardening.bak` backups are preserved alongside both patched Hermes files.
- **Public repository hygiene:** All per-item `.jsonl` outputs, telemetry logs, and local runner scripts remain strictly local outside this repository. A strict repository-wide sanitization scan confirmed `0` hits for local usernames, home directory paths, private IP addresses, tailnet hostnames, credentials, live service configs, or raw JSONL artifacts.
