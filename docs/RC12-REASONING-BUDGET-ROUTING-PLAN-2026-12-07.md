# RC12 Reasoning-Budget Tuning & Hermes Dual-Mode Routing Plan (December 7, 2026)

## 1. Objective & Motivation

The [RC12 Standardized Benchmark Suite (December 5, 2026)](RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md) established that immutable **RC12 (`1b0c4351c`, Ternary Bonsai 2.5 27B `PTQ1_0-mtp`, `6.22 GB`)** achieves extraordinary accuracy whenever `--reasoning auto` finishes inside its token budget (`97.1%` HumanEval+, `90.5%` MBPP+, `97.6%` GPQA-Diamond, `95.0%` IFEval, `99.1%` MATH-500, `89.7%` MMLU-Pro), **but** uncapped `<think>` traces routinely exceed `4,096–8,192` tokens and hit `finish_reason == "length"` with **empty `message.content` (`0%` score)** — causing `nothink` to beat uncapped `think` on coding (`91.5%` vs `82.3%` HumanEval+), `GPQA-Diamond` (`48.0%` vs `40.9%`), `MMLU-Pro Law` (`56%` vs `26%`), and `RULER` aggregation (`94.8%` vs `0%`).

Controlled `T=0.6, top_p=0.95` passes across four full benchmarks (`1,583` items) and repetition-loop telemetry (`0.0%–2.0%`) confirmed this is **not** greedy looping — it is unthrottled `<think>` deliberation without a graceful closing budget.

**Key Platform Discovery (Zero Recompile Required):** Immutable RC12 (`releases/rc12-vulkan-bonsai/llama-server`) **already natively supports**:
- **Per-request** JSON fields `reasoning_budget_tokens` (alias `thinking_budget_tokens`) and `reasoning_budget_message` in `/v1/chat/completions` — verified live against `bonsai-rc12` (`reasoning_budget_tokens: 64` cleanly forces `</think>` via `common_sampler_reasoning_budget_force` and emits a complete `finish_reason: stop` response in `message.content` with **zero GPU downtime**).
- **Server-wide** launch flags `--reasoning-budget N` (`LLAMA_ARG_THINK_BUDGET`) and `--reasoning-budget-message MESSAGE` (`LLAMA_ARG_THINK_BUDGET_MESSAGE`) as a production safety net.

This plan evaluates graceful `<think>` budget capping across the exact high-truncation slices from the December 5 campaign and translates the winning empirical thresholds into live **Hermes dual-mode routing + server safety-net configuration**.

---

## 2. Target System & Protocol Anchors

- **Model & Binary:** Immutable `releases/rc12-vulkan-bonsai` (`1b0c4351c`, `bonsai-rc12`, RX 9060 XT 16 GiB, `2×64K` slots, steady-state VRAM `11,481 / 16,304 MiB`). **No recompilation or kernel changes.**
- **Zero-Downtime Sweep (Phases 0–2):** All budget sweeps run per-request via `extra_body={"reasoning_budget_tokens": B, "reasoning_budget_message": msg}` against the live server without restarting Hermes.
- **Reserved Answer Headroom:** Always set `max_tokens = B + R` where `R >= 1024` (`R = 1536` for coding/MATH-500, `R = 1024` for MCQ/BFCL) so forced `</think>` closure always leaves ample room for a complete `message.content` or `tool_calls` payload.
- **Strict Scoring & Guardrails:** Score `choices[0].message.content` (or `tool_calls` for BFCL) ONLY; persist resumable per-item JSONL logs; maintain the `94 °C` soft-cooldown / `< 100 °C` hard-abort junction guard on `card1`; preserve identical dataset splits/seeds (`seed=42`) for exact apples-to-apples delta vs. the December 5 baseline.

---

## 3. Phased Execution Plan

### Phase 0 — Per-Request Budget Mechanics, `reasoning_effort`, & Tool-Call Integrity (Zero Downtime, ~5m)
- Verify per-request `reasoning_budget_tokens` + `reasoning_budget_message` (e.g., `"\n\nThinking budget reached. Write the final answer cleanly now."`) on 8 probe items spanning math, Python coding, MCQ, and `--jinja` OpenAI `tools`.
- Explicitly test **forced `</think>` right before tool emission** to confirm `0` corrupted Qwen3.5 tool-call parses.
- Probe whether Hermes's existing `reasoning_effort` (`none` / `low` / `medium` / `high`) modifies RC12 `<think>` length or is a no-op on the Qwen3.5 Jinja template.

### Phase 1 — Targeted Truncation-Recovery Sweep (Zero Downtime, ~60–90m)
Re-run the exact high-truncation benchmark slices from the December 5 campaign under graceful budget capping (`T=0.0, top_k=1, seed=42`):

| Slice | Dataset / Exact Baseline | Budget Sweep `B` (`reasoning_budget_tokens`) | `max_tokens` | Target Outcome |
|---|---|---:|---:|---|
| **HumanEval+** (`n=164`) | `nothink 91.46%` / uncapped `think 82.32%` (`97.1%` non-trunc) | `1536`, `2560`, `3072` | `B + 1536` | Recover `> 94%` HumanEval+ with `< 1%` empty `content` |
| **MBPP+** (`n=378`) | `nothink 77.25%` / uncapped `think 70.37%` (`90.5%` non-trunc) | Best `B` from HumanEval+ | `B + 1536` | Recover `> 83%` MBPP+ (beating `nothink` by `+6+ pp`) |
| **GPQA-Diamond** (`n=198`) | `nothink_concise 47.98%` / uncapped `think 40.91%` (`97.6%` non-trunc) | `3072`, `6144` | `B + 1024` | Recover `> 60%–70%` GPQA-Diamond |
| **MMLU-Pro Bifurcation Slice** (`n=300`: `law 100` + `engineering 100` + `math 100`, exact `seed=42` IDs) | `law`: `56%` nt / `26%` th; `eng`: `32%` / `42%`; `math`: `74%` / `83%` | `2048`, `4096` | `B + 1024` | Confirm `law` recovers `>= 56%` while retaining STEM `+8..+10 pp` gains |
| **MATH-500** (`n=500`, optional confirmation) | `nothink 83.80%` / uncapped `think 91.00%` (`8.2%` trunc) | Best `B` (`4096` or `6144`) | `B + 1536` | Confirm `>= 93%–95%` with `< 1%` empty `content` |

### Phase 2 — Agentic Tool-Calling Budget Sweet Spot (`BFCL v3`, Zero Downtime, ~25m)
- Evaluate low thinking budgets `B ∈ {256, 512, 1024}` (`max_tokens = B + 1024`) on:
  - `BFCL v3 parallel` (`n=200`, baseline `87.50%` `nothink` vs `92.50%` `think`)
  - `BFCL v3 irrelevance` (`n=240`, baseline `85.83%` `nothink` vs `80.00%` `think`)
- Determine whether a compact `B = 512` thinking cap captures the `+5.0 pp` `parallel` lift without `irrelevance` over-calling or `think`'s latency tax, and verify `0` JSON/tool-parser errors under forced `</think>`.

### Phase 3 — Live Hermes Dual-Mode Routing & Server Safety-Net Cutover (~10s Restart)
- Back up live model launcher (`run-model.rc12-pre-budget.bak`) and Hermes profile config (`config.yaml.rc12-pre-budget.bak`) prior to any change.
- Add the empirically winning server-wide safety-net `--reasoning-budget <B_safe>` + `--reasoning-budget-message` (e.g., `B_safe = 4096` or `6144`) to `run-model` so no client request can ever hang in `<think>` and emit empty `content`, while preserving per-request `enable_thinking: false` and explicit per-request `reasoning_budget_tokens` overrides.
- Update Hermes routing defaults per the December 5 + Phase 1–2 Pareto frontier (`nothink` default for fast tool dispatch, Librarian scanning/extraction, and formatting; budget-capped `think` for coding/STEM/math/multi-doc synthesis).
- Restart `hermes-inference-model.service` cleanly (holding `/dev/dri/renderD128` across the restart to avoid `amdgpu` runtime-PM `-62`), verify `card1` `runtime_status=active`, `VRAM ~11,481 MiB`, `/health` `ok`, and pass a 5-case live Hermes smoke check (`nothink`, budget-capped `think`, forced-`</think>` tool call, strict JSON schema, and 3-turn cached session).

### Phase 4 — Comparative Analysis & Sanitized SSH GitHub Publish
- Publish `repo/docs/RC12-REASONING-BUDGET-RESULTS-2026-12-XX.md` with a 3-way Pareto comparison (`nothink` vs. uncapped `think` vs. budget-capped `think`) covering accuracy, truncation %, mean tokens, wall latency, and updated comparative standings.
- Update `repo/README.md` and `repo/docs/HANDOFF.md`, run the strict `0`-hit sanitization scan, and push directly via SSH to `anpao47/URI-bonsai-2.5` (`main`).
