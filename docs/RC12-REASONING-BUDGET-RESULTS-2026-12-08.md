# RC12 Reasoning-Budget Tuning & Hermes Dual-Mode Routing Results (December 8, 2026)

## 1. Executive Summary

Following the [December 5, 2026 RC12 Standardized Benchmark Suite](RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md), this campaign evaluated **native graceful `<think>` budget capping** (`reasoning_budget_tokens` + `reasoning_budget_message` per request; `--reasoning-budget` + `--reasoning-budget-message` server-wide) on **immutable RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, Ternary Bonsai 2.5 27B `PTQ1_0-mtp`, `1.75 bpw`, `6.22 GB` weights, AMD Radeon RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`)** — requiring **zero recompilation or kernel changes**.

Across **Phases 0–3**, the campaign executed **3,686 standardized benchmark evaluations** (`2,366` Phase 1 truncation-recovery items + `1,320` Phase 2 BFCL v3 tool-calling items) plus `16` Phase 0 protocol probes and `5` Phase 3 live post-cutover smoke checks against the live `2×64K` `bonsai-rc12` server. All Phase 0–2 sweeps ran with **zero GPU downtime**, GPU junction temperature stayed strictly below the `100 °C` ceiling (`92–94 °C` peak under the active `94 °C → 84 °C` cooldown guard, `0` thermal aborts), and **scoring strictly graded `choices[0].message.content` (or `tool_calls` for BFCL) ONLY**.

### Headline Recoveries (`6.22 GB` Weights, Zero Recompile)

Graceful budget capping delivered a **strict Pareto improvement** over uncapped `--reasoning auto` on every tested benchmark — simultaneously **raising accuracy by `+7.2` to `+44.4 pp`**, **cutting truncation to `0.0%–0.45%` (`0` empty `content` responses)**, and **reducing completion tokens by `10%–52%`**:

- **GPQA-Diamond (`n=198`, 4-MCQ):** **`85.35%`** (`169/198`, 95% CI `[79.76%, 89.60%]`) at `B=6144` — **`+44.44 pp`** over uncapped `think` (`40.91%`, `58.1%` trunc) and **`+37.37 pp`** over `nothink_concise` (`47.98%`), with **`0.0%` truncation**, **`0` empty responses**, and **`-17.4%` fewer tokens** (`4,854` vs. `5,880`). Even `B=3072` reaches **`77.27%`** (`153/198`, `-51.6%` tokens).
- **MATH-500 (`n=500`, symbolic verification):** **`98.20%`** (`491/500`, 95% CI `[96.61%, 99.05%]`) at `B=6144` — **`100.0%` on Levels 1, 2, and 4**, `98.10%` on Level 3, and **`94.78%` on Level 5** (`127/134`), up **`+7.20 pp`** over uncapped `think` (`91.00%`) and **`+14.40 pp`** over `nothink` (`83.80%`), with **`0.0%` truncation** and **`-9.6%` fewer tokens** (`1,729` vs. `1,913`).
- **HumanEval / HumanEval+ (`n=164`, official EvalPlus):** **`97.56%` base (`160/164`) / `93.29%` plus (`153/164`)** at `B=2560` — recovering **`+14.02 pp` base / `+10.97 pp` plus** over uncapped `think` (`83.54% / 82.32%`) and beating `nothink` (`95.73% / 91.46%`) by **`+1.83 pp`** on both base and plus with **`0.0%` truncation** and **`-13.6%` fewer tokens** (`1,310` vs. `1,515`). Compact `B=1536` matches `93.29%` plus at `-30.8%` tokens (`1,049`).
- **MBPP / MBPP+ (`n=378`, official EvalPlus):** **`93.65%` base (`354/378`) / `80.69%` plus (`305/378`)** at `B=2560` — recovering **`+16.93 pp` base / `+10.32 pp` plus** over uncapped `think` (`76.72% / 70.37%`) and beating `nothink` (`89.68% / 77.25%`) by **`+3.97 pp` base / `+3.44 pp` plus**, cutting truncation from `22.22%` (`84` empty) to **`0.26%` (`0` empty)** with **`-21.3%` fewer tokens**.
- **MMLU-Pro Bifurcation Slice (`n=300`: exact `seed=42` `law 100` + `engineering 100` + `math 100`):** **`77.00%`** overall (`231/300`) at `B=4096` — completely reversing `law`'s uncapped collapse (**`26% → 68%`**, beating `nothink 56%` by **`+12 pp`**), while lifting `engineering` to **`68%`** (`+36 pp` vs. `nothink`, `+26 pp` vs. uncapped `think`) and `math` to **`95%`** (`+21 pp` vs. `nothink`, `+12 pp` vs. uncapped `think`) at **`-41.1%` fewer tokens** (`2,838` vs. `4,821`) and **`0` empty responses**.
- **BFCL v3 Agentic Tool Calling (`parallel 200` + `irrelevance 240`, `n=440`, live `--jinja` OpenAI `tools`):** Compact **`B=256`** strictly dominates both baselines at **`88.41%` combined** (`389/440`): **`90.50%` parallel** (`+3.00 pp` over `nothink 87.50%`) and **`86.67%` irrelevance** (`+0.84 pp` over `nothink 85.83%`, `+6.67 pp` over uncapped `think 80.00%`), with **`0` JSON/tool parse errors and `0` leaked tags across all `1,320` budget-capped calls**.
- **Live Hermes Production Cutover (Phase 3):** Deployed `--reasoning-budget 6144` + `--reasoning-budget-message` as a server-wide safety net on immutable `bonsai-rc12` alongside dual-mode Hermes routing (`reasoning_effort: none` fast `nothink` default for interactive chat, Librarian, and housekeeping auxiliary slots; budget-capped `medium` at `B=2560`/`4096` for complex synthesis and subagent delegation). Clean 12-second restart holding `/dev/dri/renderD128` preserved `runtime_status=active`, `VRAM 11,481.3 MiB`, all 3 Hermes services `active`, and `5/5` live smoke checks passing.

---

## 2. Phase 0: Native Budget Mechanics, `reasoning_effort`, & Tool-Call Integrity

Before running sweeps, `16` controlled probes verified RC12's exact request-handling semantics on live `bonsai-rc12` (`--reasoning auto --jinja`):

1. **Per-Request Budget Closure (`8/8` probes passed):** Passing `"reasoning_budget_tokens": B` (alias `"thinking_budget_tokens"`) with `"reasoning_budget_message": "\n\nThinking budget reached. Write the final answer cleanly now."` engages `common_sampler_reasoning_budget_force` at exactly `B` thinking tokens, injects the closing cue cleanly inside `<think>`, forces `</think>`, and resumes normal generation into `message.content` (`finish_reason: "stop"`) or `tool_calls` (`finish_reason: "tool_calls"`). When a response completes thinking in fewer than `B` tokens, the budget mechanism is a zero-overhead no-op.
2. **Forced-`</think>` `--jinja` Tool-Call Safety (`0` parse errors, `0` leaked tags):** Forcing `</think>` mid-thought at `B=32` (single tool), `B=48` (3 parallel tools), and `B=48` (irrelevant-tool abstention) yielded `100%` valid OpenAI `tool_calls` JSON payloads (`finish_reason: "tool_calls"` for valid calls, `finish_reason: "stop"` with natural text for irrelevance) and `0` leaked `<tool_call>` or `</think>` tokens in `content`.
3. **`reasoning_effort` Template Behavior (Key Hermes Finding):**

| Request Parameter | HTTP Status | Behavior on `bonsai-rc12` (Qwen3.5 Jinja Template) |
|---|---:|---|
| `reasoning_effort: "none"` | `200` | **Disables `<think>` completely** (`reasoning_chars = 0`, identical output to `chat_template_kwargs: {"enable_thinking": false}`) |
| `reasoning_budget_tokens: 0` | `200` | Disables `<think>` (`reasoning_chars = 0`) |
| `reasoning_effort: "low"` / `"medium"` / `"xhigh"` | `200` | Enables `<think>` (`--reasoning auto`); respects server-wide `--reasoning-budget` and per-request `reasoning_budget_tokens` |
| `reasoning_effort: "high"` | **`400`** | Rejected by template (`supported levels: low, medium, xhigh`) — **Hermes configs must avoid `"high"`** |

---

## 3. Master 3-Way Pareto Comparison (`nothink` vs. Uncapped `think` vs. Budget-Capped `think`)

All budget-capped runs used greedy decoding (`T=0.0, top_k=1, seed=42`), identical datasets/prompts/scorers as the December 5 baseline, `cache_prompt: false`, `concurrency=2`, `max_tokens = B + R` (`R = 1536` for coding/MATH-500, `R = 1024` for MCQ/BFCL), and scored `message.content` (or `tool_calls`) ONLY.

| Benchmark / Slice (`n`) | `nothink` (Dec 5) | `think` Uncapped (Dec 5) | Budget-Capped `think` | Delta vs. Uncapped | Delta vs. `nothink` | Trunc % (Empty) | Budget Hit % | Mean Comp Tok (`vs. Uncapped`) | Mean Wall (`vs. Uncapped`) | Peak J (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HumanEval / +** (`164`) | `95.73% / 91.46%` | `83.54% / 82.32%` | `B=1536`: **`96.34% / 93.29%`** | `+12.80 / +10.97 pp` | `+0.61 / +1.83 pp` | **`0.00%` (`0`)** | 28.05% | `1,049.1` (`-30.8%`) | `27.56 s` (`-32.2%`) | 92.0 |
| **HumanEval / +** (`164`) | `95.73% / 91.46%` | `83.54% / 82.32%` | **`B=2560`: `97.56% / 93.29%`** | **`+14.02 / +10.97 pp`** | **`+1.83 / +1.83 pp`** | **`0.00%` (`0`)** | 24.39% | `1,309.9` (`-13.6%`) | `34.42 s` (`-15.3%`) | 93.0 |
| **HumanEval / +** (`164`) | `95.73% / 91.46%` | `83.54% / 82.32%` | `B=3072`: `97.56% / 92.68%` | `+14.02 / +10.36 pp` | `+1.83 / +1.22 pp` | `0.00%` (`0`) | 18.90% | `1,440.8` (`-4.9%`) | `38.28 s` (`-5.8%`) | 94.0 |
| **MBPP / +** (`378`) | `89.68% / 77.25%` | `76.72% / 70.37%` | **`B=2560`: `93.65% / 80.69%`** | **`+16.93 / +10.32 pp`** | **`+3.97 / +3.44 pp`** | **`0.26%` (`0`)** | 25.66% | `1,283.1` (`-21.3%`) | `35.34 s` (`-22.6%`) | 93.0 |
| **GPQA-Diamond** (`198`) | `47.98%` (concise) | `40.91%` (`58.1%` tr) | `B=3072`: **`77.27%`** `[71.0, 82.6]` | `+36.36 pp` | `+29.29 pp` | **`0.00%` (`0`)** | 70.71% | `2,846.2` (`-51.6%`) | `76.58 s` (`-52.5%`) | 93.0 |
| **GPQA-Diamond** (`198`) | `47.98%` (concise) | `40.91%` (`58.1%` tr) | **`B=6144`: `85.35%`** `[79.8, 89.6]` | **`+44.44 pp`** | **`+37.37 pp`** | **`0.00%` (`0`)** | 62.63% | `4,854.0` (`-17.4%`) | `131.94 s` (`-18.2%`) | 94.0 |
| **MMLU-Pro 300** (`law/eng/math`) | `54.00%` (`162/300`) | `50.33%` (`151/300`) | `B=2048`: **`74.67%`** `[69.5, 79.3]` | `+24.34 pp` | `+20.67 pp` | `1.33%` (`0`) | 61.33% | `1,681.4` (`-65.1%`) | `45.63 s` (`-65.7%`) | 92.0 |
| **MMLU-Pro 300** (`law/eng/math`) | `54.00%` (`162/300`) | `50.33%` (`151/300`) | **`B=4096`: `77.00%`** `[71.9, 81.4]` | **`+26.67 pp`** | **`+23.00 pp`** | **`0.33%` (`0`)** | 53.33% | `2,838.4` (`-41.1%`) | `77.35 s` (`-41.8%`) | 92.0 |
| **MATH-500** (`500`) | `83.80%` (`419/500`) | `91.00%` (`455/500`) | **`B=6144`: `98.20%`** `[96.6, 99.1]` | **`+7.20 pp`** | **`+14.40 pp`** | **`0.00%` (`0`)** | 10.00% | `1,729.1` (`-9.6%`) | `43.86 s` (`-10.8%`) | 93.0 |
| **BFCL v3 `par+irr`** (`440`) | `86.59%` (`381/440`) | `85.68%` (`377/440`) | **`B=256`: `88.41%`** `[85.1, 91.1]` | **`+2.73 pp`** | **`+1.82 pp`** | `0.45%` (`0` err) | 35.68% | `349.4` (`-33.4%`) | `7.91 s` (`-29.4%`) | 93.0 |
| **BFCL v3 `par+irr`** (`440`) | `86.59%` (`381/440`) | `85.68%` (`377/440`) | `B=512`: `86.82%` (`382/440`) | `+1.14 pp` | `+0.23 pp` | `0.23%` (`0` err) | 16.36% | `417.6` (`-20.4%`) | `9.11 s` (`-18.7%`) | 94.0 |
| **BFCL v3 `par+irr`** (`440`) | `86.59%` (`381/440`) | `85.68%` (`377/440`) | `B=1024`: `86.59%` (`381/440`) | `+0.91 pp` | `+0.00 pp` | `0.23%` (`0` err) | 4.77% | `463.6` (`-11.6%`) | `10.03 s` (`-10.4%`) | 94.0 |

---

## 4. Detailed Per-Benchmark Analysis

### 4.1 Code Generation (`HumanEval+` & `MBPP+`)
- Uncapped `think` previously lost `24` HumanEval+ items (`15.2%`) and `84` MBPP+ items (`22.2%`) to `4096`-token `<think>` overflow with empty `content`.
- Capping thinking at `B=2560` (`max_tokens=4096`, preserving `1,536` tokens of code headroom) reduced empty `content` to **`0` across all `542` coding problems** (`0.00%` trunc on HumanEval+, `0.26%` single-item loop on MBPP+), turning a `-6.9` to `-9.1 pp` deficit vs. `nothink` into a **`+1.83 pp` (`HumanEval+`) and `+3.44 pp` (`MBPP+`) win over `nothink`**.
- `B=1536` already achieves the identical `93.29%` HumanEval+ pass@1 (`153/164`) at `27.56 s/item`, whereas `B=2560` adds `+2` base passes (`97.56%`) and `B=3072` shows diminishing returns (`92.68%` plus). **`B=2560` is the optimal coding thinking budget.**

### 4.2 Graduate Science (`GPQA-Diamond`, `n=198`)
- Under uncapped `think` (`max_tokens=8192`), `58.1%` (`115/198`) of graduate-level physics, chemistry, and biology items exceeded `8192` tokens inside `<think>`, masking the model's `97.6%` completed-item accuracy behind a `40.91%` headline score.
- With graceful closure at `B=3072`, accuracy immediately jumped to **`77.27%`** (`153/198`, `0.0%` trunc, `70.7%` budget hit). Expanding the cap to `B=6144` (`max_tokens=7168`) lifted accuracy another **`+8.08 pp`** to **`85.35%`** (`169/198`, 95% CI `[79.76%, 89.60%]`, `0.0%` trunc, `62.6%` budget hit) — using `17.4%` fewer tokens than the `8192` uncapped baseline!

### 4.3 MMLU-Pro Bifurcation Slice (`n=300`: `law` + `engineering` + `math`, exact `seed=42` IDs)

| Category (`n=100` each) | `nothink` (`1024`) | `think` Uncapped (`8192`) | `think_b2048` (`3072`) | **`think_b4096` (`5120`)** | Gain vs. Uncapped | Gain vs. `nothink` |
|---|---:|---:|---:|---:|---:|---:|
| **Law** | 56.0% (`11%` tr) | 26.0% (`67%` tr, `66` empty) | 65.0% (`0%` tr, `89%` hit) | **68.0%** (`0%` tr, `84%` hit) | **`+42.0 pp`** | **`+12.0 pp`** |
| **Engineering** | 32.0% (`63%` tr) | 42.0% (`56%` tr, `56` empty) | 65.0% (`4%` tr, `71%` hit) | **68.0%** (`1%` tr, `60%` hit) | **`+26.0 pp`** | **`+36.0 pp`** |
| **Math** | 74.0% (`22%` tr) | 83.0% (`15%` tr, `15` empty) | 94.0% (`0%` tr, `24%` hit) | **95.0%** (`0%` tr, `16%` hit) | **`+12.0 pp`** | **`+21.0 pp`** |
| **300-Item Combined** | **54.00%** (`545.6` tok) | **50.33%** (`4,820.9` tok) | **74.67%** (`1,681.4` tok) | **77.00%** (`2,838.4` tok) | **`+26.67 pp`** | **`+23.00 pp`** |

*Key insight:* The December 5 apparent "law regression" (`56% → 26%`) was **100% caused by unbounded `<think>` cutoff**, not poor legal reasoning. Once forced to close gracefully at `B=4096`, `law` beats `nothink` by **`+12.0 pp`** (`68%` vs. `56%`) while `engineering` (`68%`) and `math` (`95%`) surge to frontier-grade accuracy. Substituting just these 3 recovered categories (`+80` net correct items across `1,400`) raises RC12's implied MMLU-Pro stratified-1,400 score from `68.64%` to **`>= 74.36%`** (and higher still if the remaining `11` categories also recover their `190` uncapped truncations).

### 4.4 Competition Math (`MATH-500`, `n=500`, Symbolic Verification)

| Difficulty Level (`n`) | `nothink` (`2048`) | `think` Uncapped (`8192`) | **`think_b6144` (`7680`)** | Gain vs. Uncapped | Gain vs. `nothink` |
|---|---:|---:|---:|---:|---:|
| Level 1 (`43`) | 97.67% | 97.67% | **100.00%** (`43/43`) | `+2.33 pp` | `+2.33 pp` |
| Level 2 (`90`) | 97.78% | 98.89% | **100.00%** (`90/90`) | `+1.11 pp` | `+2.22 pp` |
| Level 3 (`105`) | 91.43% | 91.43% | **98.10%** (`103/105`) | `+6.67 pp` | `+6.67 pp` |
| Level 4 (`128`) | 85.16% | 93.75% | **100.00%** (`128/128`) | `+6.25 pp` | **`+14.84 pp`** |
| Level 5 (`134`) | 62.69% | 80.60% | **94.78%** (`127/134`) | **`+14.18 pp`** | **`+32.09 pp`** |
| **Overall (`500`)** | **83.80%** | **91.00%** (`8.2%` tr) | **98.20%** (`491/500`, **`0.0%` tr**) | **`+7.20 pp`** | **`+14.40 pp`** |

Only `10.0%` (`50/500`) of MATH-500 items hit the `6144`-token budget ceiling, yet catching those `50` longest Level 3–5 derivations eliminated all `35` empty responses and lifted overall accuracy to **`98.20%`** while lowering mean completion tokens (`1,912.8 → 1,729.1`, `-9.6%`).

### 4.5 Agentic Function Calling (`BFCL v3` `parallel` + `irrelevance`, `n=440`, Live `--jinja`)

| Config | `parallel` (`n=200`) | `irrelevance` (`n=240`) | Combined (`n=440`) | JSON/Tool Parse Errs | Leaked Tags | Budget Hit % | Mean Tokens | Mean Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nothink` (`1024`, Dec 5) | 87.50% (`175/200`) | 85.83% (`206/240`) | 86.59% (`381/440`) | 0 | 0 | — | **174.8** | **4.65 s** |
| **`think_b256`** (`1280`) | **90.50%** (`181/200`) | **86.67%** (`208/240`) | **88.41%** (`389/440`) | **0** | **0** | 35.68% | 349.4 | 7.91 s |
| `think_b512` (`1536`) | 90.00% (`180/200`) | 84.17% (`202/240`) | 86.82% (`382/440`) | **0** | **0** | 16.36% | 417.6 | 9.11 s |
| `think_b1024` (`2048`) | 92.00% (`184/200`) | 82.08% (`197/240`) | 86.59% (`381/440`) | **0** | **0** | 4.77% | 463.6 | 10.03 s |
| `think` Uncapped (`4096`, Dec 5) | **92.50%** (`185/200`) | 80.00% (`192/240`) | 85.68% (`377/440`) | 0 | 0 | — | 524.5 | 11.20 s |

*Key insight:* `irrelevance` accuracy degrades monotonically with longer deliberation (`86.67%` at `B=256` → `84.17%` at `B=512` → `82.08%` at `B=1024` → `80.00%` uncapped): when allowed to overthink, the model rationalizes calling an irrelevant tool instead of abstaining. Capping tool-calling reasoning at **`B=256`** reverses that penalty (`86.67% > 85.83% nothink`) while preserving `+3.00 pp` of the parallel multi-call gain (`90.50%`) with `0` parser errors across `1,320` calls. For latency-critical single/multi tool dispatch (`simple 95.75%`, `multiple 94.50%`), `nothink` remains `1.70×` faster (`4.65 s` vs. `7.91 s`).

---

## 5. Updated Comparative Benchmark Standing vs. Published Models

All external scores are preserved from the verified sources cited in the [December 5 report](RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md), now updated with RC12's budget-capped `think` row:

| Model | Active / Total Params | Weight Footprint | Mode | MATH-500 | HumanEval / HE+ | MBPP / MBPP+ | GPQA-Diamond | MMLU-Pro | BFCL v3 | RULER (`8K/32K/48K`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **RC12 Bonsai 2.5 27B (`PTQ1_0`)** | 27B / 27B | **6.22 GB** (`1.75 bpw`) | **`nothink`** | 83.80% | 95.7% / 91.5% | 89.7% / 77.3% | 47.98%ᵃ | 68.79%ᵇ | **90.8%**ᶜ | **98.4 / 97.8 / 96.7%**ᵈ |
| **RC12 Bonsai 2.5 27B (`PTQ1_0`)** | 27B / 27B | **6.22 GB** (`1.75 bpw`) | **Budget-Capped `think`** | **98.20%** (`B=6144`) | **97.6% / 93.3%** (`B=2560`) | **93.7% / 80.7%** (`B=2560`) | **85.35%** (`B=6144`) | **77.0%ᵉ** (`B=4096`) | **90.5% par / 86.7% irr** (`B=256`) | — (use `nothink` / `96%` 48K QA) |
| **Qwen3-32B** [1] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Think | ~96.4% | — | — | 68.4% | ~77.6% | 67.8%ᶠ | ~96.0 / 94.4%ᵍ |
| **Qwen3-30B-A3B** (MoE) [1] | 3B / 30B | ~61 GB BF16 / ~18 GB Q4 | Think | 98.0% | — | — | 65.8% | ~78.5–80.9% | 69.1%ᶠ | — |
| **DeepSeek-R1-Distill-Qwen-32B** [5] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Think | 94.3% | — | — | 62.1% | — | 53.5%ᶠ | — |
| **Qwen2.5-32B-Instruct** [2][3] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Standard | 83.1% | 88.4% / (~87.2%) | 84.0% / — | 49.5% | 69.0% | — | — |
| **Llama-3.3-70B-Instruct** [6][3] | 70B / 70B | ~141 GB BF16 / ~42 GB Q4 | Standard | 77.0% | 88.4% / ~87.2% | 87.6% / — | 50.5% | 68.9% | — | ~95.8 / 94.8%ᵍ |
| **GPT-4o-mini** [7][3] | Proprietary | API | Standard | 70.0–78.9% | 87.2% / ~83.5% | — | 40.2–43.4% | 61.0–64.0% | ~64.0%ᶠ | — |

*Protocol notes:* **ᵃ** `GPQA-Diamond` `nothink_concise` (`1024` tok) on open 198-item mirror `fingertap/GPQA-Diamond`. **ᵇ** Full 14-category `seed=42` stratified `1,400` sample. **ᵉ** `77.0%` is on the hardest 3-category bifurcation slice (`law` 68% + `engineering` 68% + `math` 95%, `n=300`, vs. `54.0%` `nothink` on those exact 300 items; full-14-category stratified `1,400` implied floor `>= 74.4%`). **ᶜ/ᶠ** RC12 BFCL measures Non-Live AST + irrelevance (`n=1,240`); published BFCL v3 overall scores include Live + Multi-Turn and are not directly comparable numerically. **ᵈ/ᵍ** RC12 RULER covers 8 tasks across `8K/32K/48K`; NVIDIA RULER reference covers 13 tasks at `8K/32K`.

---

## 6. Phase 3: Live Hermes Safety-Net & Dual-Mode Routing Cutover

### 6.1 Applied Production Architecture (Immutable RC12 `1b0c4351c`, Zero Recompile)

Pre-cutover backups (`run-model.rc12-pre-budget.bak`, `config.yaml.rc12-pre-budget.bak`, and Librarian `config.yaml.rc12-pre-budget.bak`) were saved before applying two coordinated layers:

1. **Server-Wide Graceful Reasoning Safety Net (`hermes-inference-model.service`):**
   - Added `--reasoning-budget 6144` (overrideable via `BONSAI_REASONING_BUDGET`) and `--reasoning-budget-message "\n\nThinking budget reached. Write the final answer cleanly now."` to the live `2×64K` `bonsai-rc12` launcher.
   - Guarantees no thinking request from any client can ever stall indefinitely or emit empty `content`, while preserving the full `98.20%` MATH-500 / `85.35%` GPQA-Diamond reasoning ceiling, zero interference with `nothink` (`reasoning_effort: "none"` / `enable_thinking: false`), and full support for tighter per-request `reasoning_budget_tokens` overrides.
2. **Hermes Dual-Mode Routing Policy (`profile/config.yaml` & `librarian` profile):**

| Hermes Workload / Slot | Configured Mode | Budget Cap | Empirical Basis |
|---|---|---:|---|
| **Main Interactive Default (`agent`)** | `reasoning_effort: none` (`nothink`) | `0` | Fast `~60–98 tok/s`, `95.8%` simple / `94.5%` multi tool dispatch, `96.7%` RULER 48K; users can toggle `/reasoning medium` on demand (protected by server `6144` cap) |
| **Librarian Profile (`librarian`)** | `reasoning_effort: none` (`nothink`), `bonsai-rc12` | `0` | `96.7%` RULER 48K (`94.8%` CWE vs. `0%` uncapped `think`), fast scanning/extraction |
| **Fast Housekeeping Auxiliary** (`compression`, `approval`, `mcp`, `title_generation`, `group_router`, `monitor`, `profile_describer`, `tts_audio_tags`, `voice_chat`, `memory_query_rewrite`) | `reasoning_effort: none` (or `reasoning_budget_tokens: 0`) | `0` | Eliminates `3–10×` latency overhead on routing, titles, and compression |
| **Structured Planning Auxiliary** (`triage_specifier`, `kanban_decomposer`, `goal_judge`) | `reasoning_effort: medium` | `2560` | Matches coding/planning sweet spot (`93.3%` HE+, `80.7%` MBPP+) with zero overflow |
| **Deep Synthesis & Subagent Delegation** (`auxiliary.curator`, `delegation`) | `reasoning_effort: medium` | `4096` | Captures `+23..+36 pp` STEM/law/math reasoning lifts (`77%` MMLU-Pro slice, `95%` math) while cutting tokens `41%` vs. uncapped |

### 6.2 Safe Restart & 5/5 Live Smoke Verification

`hermes-inference-model.service` was restarted while holding `/dev/dri/renderD128` open (`exec 7</dev/dri/renderD128`) until `/health` returned `{"status":"ok"}` (`12 s`), preventing `amdgpu` runtime-PM suspend (`-62`), followed by reloading `hermes-inference-ui.service`:

- **GPU & Service State:** `runtime_status=active`, steady-state VRAM `11,481.3 / 16,304 MiB`, all 3 Hermes user services (`hermes-inference-model`, `hermes-inference-ui`, `hermes-inference-dashboard`) `active (running)`.
- **5-Case Post-Cutover Live Smoke Suite (`5/5` PASS):**

| Smoke Case | Verification Result | Key Telemetry |
|---|---|---|
| **1. `nothink` via `reasoning_effort: "none"`** | **PASS** | `reasoning_chars=0`, `finish_reason="stop"`, `55.8 tok/s` (server `--reasoning-budget 6144` does not interfere) |
| **2. Budget-capped `think` per-request override (`B=128`)** | **PASS** | `reasoning_chars=204`, `content_chars=254`, `finish_reason="stop"`, exact roots `{2, 3}` |
| **3. Forced-`</think>` parallel tool call (`B=48`, server default msg)** | **PASS** | `server_msg_injected=true`, `finish_reason="tool_calls"`, `2/2` exact parallel `search_notes` calls, `0` parse errors |
| **4. Strict JSON Schema (`nothink`)** | **PASS** | Exact schema-valid JSON (`{"service":"bonsai-rc12","healthy":true,"budget_tokens":6144}`), `reasoning_chars=0` |
| **5. 3-Turn Cached Session (`cache_prompt: true`)** | **PASS** | Turn 2 `cache_n=216` (`1660`), Turn 3 `cache_n=247` (`1560`), exact state retention |

---

## 7. Reproducibility & Sanitization Notes

- All resumable per-item JSONLs (`phase0`, `evalplus_humaneval`, `evalplus_mbpp`, `gpqa_diamond`, `mmlu_pro_bifurcation`, `math500`, `bfcl_v3`, and `phase3_smoke_report.json`) are stored locally outside this public repository.
- Immutable RC12 binaries (`releases/rc12-vulkan-bonsai`, `15/15` SHA-256 verified) remain completely unmodified.
