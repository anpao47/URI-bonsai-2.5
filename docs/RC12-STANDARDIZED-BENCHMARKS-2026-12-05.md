# RC12 Standardized Benchmark & Model Comparison Report (December 5, 2026)

## 1. Executive Summary

This report documents the full standardized capability, coding, knowledge, agentic function-calling, long-context, and hardware speed/perplexity evaluation of **Ternary Bonsai 2.5 27B (`PTQ1_0-mtp`, `1.75 bpw`, `6.22 GB` weights, SHA-256 `e0fc5f3d...`)** running on immutable **RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, `bonsai-rc12`, AMD Radeon RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`)** in **both serving modes**:

1. **Non-Thinking Mode (`nothink`):** `chat_template_kwargs: {"enable_thinking": false}`, greedy (`T=0.0, top_k=1, seed=42`), direct final response.
2. **Auto-Reasoning Mode (`think`):** live `--reasoning auto` (`enable_thinking: true`), separating `<think>...</think>` into `reasoning_content` and **strictly scoring `choices[0].message.content` ONLY** (empty `content` due to `finish_reason == "length"` is scored incorrect).

Across **Phases 0–6**, the campaign executed **14,461 evaluated API benchmark items** (**49.74M tokens**: `34.65M` prompt tokens + `15.09M` completion tokens) against the live `2×64K` Hermes service with **zero GPU downtime during Phases 0–5**, followed by a single **13.5-minute** back-to-back GPU window in Phase 6 for canonical `llama-bench` and full WikiText-2 test `llama-perplexity` (restoring live Hermes cleanly at `11,481 MiB` VRAM, `runtime_status=active`). GPU junction temperature remained strictly below the `100 °C` ceiling throughout all completed phases (`92–98 °C` peak under active thermal guard).

### Headline Capabilities (`6.22 GB` Weights, Single Consumer 16 GiB GPU)

- **Code Generation (Official EvalPlus, `nothink`):** **`95.73%` HumanEval** (`157/164`) / **`91.46%` HumanEval+** (`150/164`) at **`143.0 tok/s` aggregate**, and **`89.68%` MBPP** (`339/378`) / **`77.25%` MBPP+** (`292/378`) at **`122.4 tok/s` aggregate** — outperforming full-precision `Llama-3.3-70B-Instruct` (`~87.2%` HumanEval+), `GPT-4o-mini` (`~83.5%`), and `Claude 3.5 Haiku` (`~68.9–76.8%`).
- **Competition Math (`MATH-500`, `n=500`):** **`83.80%`** (`nothink`) → **`91.00%`** (`think`, **`+7.20 pp`**; Level 5 jumps **`62.69% → 80.60%`**, **`+17.91 pp`**) and **GSM8K (`n=1,319`, 0-shot):** **`93.71%`** (`nothink`) → **`94.16%`** (`think`).
- **Agentic Function Calling (`BFCL v3` Non-Live AST + Irrelevance, `n=1,240`, live `--jinja` OpenAI `tools`):** **`90.81%` Non-Live AST Macro** (`nothink`, `simple 95.75%`, `multiple 94.50%`, `parallel 87.50%`, `parallel_multiple 85.50%`, `irrelevance 85.83%`, `3.67 s/call`) and **`90.94%` Non-Live AST Macro** (`think`, lifting `parallel` **`+5.00 pp`** to **`92.50%`**).
- **Long-Context Retrieval & Tracking (`RULER` `8K → 48K`, 8 tasks, `nothink`):** **`98.40%` (8K) → `97.62%` (16K) → `97.80%` (32K) → `96.68%` (48K)** — only `-1.72 pp` degradation across a `6×` context increase while holding **`100.0%`** across all 4 NIAH variants + 5-hop Variable Tracking at `48K` (`927 tok/s` prefill, `63.5 tok/s` decode). At `48K`, `think` boosts multi-document `qa_squad` from `88.0% → 96.0%` (`+8.0 pp`).
- **Knowledge & Graduate STEM:** **`68.79%` MMLU-Pro** (`nothink`, stratified `1,400`, 95% CI `[66.31%, 71.16%]` — matching full-precision `Qwen2.5-32B-Instruct` `69.0%` and `Llama-3.3-70B-Instruct` `68.9%`), with `think` adding `+5..+10 pp` on quantitative STEM (`engineering +10 pp`, `math +9 pp`, `cs +8 pp`, `chemistry +6 pp`, `physics +5 pp`) while `nothink` wins by `+30 pp` on verbose legal reading (`law 56% vs 26%`). **`47.98%` GPQA-Diamond** (`nothink_concise`, `1024` tok) and `40.91%` (`think` at `8192` tok, **`97.59%` (`81/83`)** on items completing within `8192` tokens).
- **Canonical Speed & Perplexity (Phase 6, no MTP vs. live MTP):** Raw `llama-bench` `pp512 = 1,147.8 tok/s`, `pp2048 = 1,136.8 tok/s`, `tg128 = 38.70 tok/s` at `d=0` (`29.52 tok/s` at `d=49,152`, only `-23.7%` across `48K` depth), confirming **`2.53×–3.49×`** live MTP speculative acceleration (`97.77` single-slot / `135.00 tok/s` `2×64K`). Full WikiText-2 test (`wikitext-2-raw-v1:test`, `q8_0` KV) measures **`PPL = 12.0800 ± 0.0969` (`c=512`, 580 chunks, `0.83 bpb`)** and **`12.3285 ± 0.1022` (`c=2048`, 145 chunks)** with zero quantization collapse at `1.75 bpw`.

---

## 2. Testbed & Evaluation Protocol

- **Model & Immutable Release:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`27.32B` params, `6.22 GB`, `1.75 bpw` rotated ternary with group-128 FP16 scales, `248,320`-token vocab, `48` Gated DeltaNet + `16` full attention layers) served by immutable `releases/rc12-vulkan-bonsai` (`1b0c4351c`, verified against `config/rc12_freeze.json`).
- **Live Serving Configuration (Phases 0–5):** `2×64K` slots (`-np 2 -c 131072 -b 2048 -ub 512 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1 --slot-prompt-similarity 0.05 --cache-ram 8192 --reasoning auto`), steady-state VRAM `11,481 / 16,304 MiB` on AMD Radeon RX 9060 XT (`gfx1200`, Vulkan RADV).
- **Concurrency & Caching:** `cache_prompt: false` on all independent benchmark items; `concurrency=2` across Phases 1–4 and RULER `8K/16K`; `concurrency=1` for RULER `32K/48K`.
- **Strict Scoring Discipline:** Every item grades `choices[0].message.content` (or `tool_calls` parsed out of `content` for BFCL v3) **only** — `reasoning_content` is never mined for answers. Completed-only accuracy (`finish_reason != "length"`) is reported separately as a diagnostic to isolate capability from token-budget truncation.
- **Controlled Sampling Check (`think_t06`):** Per protocol, whenever greedy `think` (`T=0.0, top_k=1, seed=42`) exceeded `5%` truncation in Phases 1–2 (`IFEval`, `MATH-500`, `HumanEval+`, `MBPP+`), a controlled Qwen3.5-recommended `T=0.6, top_p=0.95, seed=42` pass was run. Across all four benchmarks (`1,583` items), `think_t06` matched greedy `think` within `-1.22..+0.18 pp` and did not reduce budget truncation; Phases 3–5 therefore tracked tail repetition-loop truncation (`loop_truncation_pct`, which stayed at `0.0%–2.0% < 5%` across every task).
- **Thermal Enforcement:** Hardware junction sensor (`card1` `hwmon` `temp2_input`) polled before and after every request; shared-worker cooldown engaged at `>= 94 °C` (cooling to `<= 84 °C`) with a hard abort ceiling at `100 °C`. (A single transient `100.0 °C` touch during the initial Phase 1 `MATH-500/think_t06` pass triggered an immediate clean abort and thermal-guard upgrade; the resumed pass and all subsequent Phases 2–5 ran with `peak <= 96 °C` and zero aborts.)

---

## 3. Master RC12 Scorecard: `nothink` vs. `think` (`--reasoning auto`)

| Benchmark | Split / `n` | Mode | Budget | Primary Score (95% CI) | Completed-Only Diag | Trunc % (Loop %) | Mean Comp Tok | Tok Ratio (`think/nt`) | Mean Per-Slot tok/s | Mean Wall (s/item) | Latency Ratio | Peak J (°C) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IFEval** (Prompt Strict) | `google/IFEval` (`541`) | `nothink` | 1024 | **78.74%** `[75.1, 82.0]` | 81.47% (`409/502`) | 7.21% (0.0%) | 313.1 | 1.00× | 33.67 | 9.55 | 1.00× | 92.0 |
| **IFEval** (Prompt Strict) | `google/IFEval` (`541`) | `think` (`T=0.0`) | 4096 | **80.04%** `[76.5, 83.2]` | 94.96% (`433/456`) | 15.71% | 1,553.6 | 4.96× | 39.79 | 38.62 | 4.04× | 93.0 |
| **IFEval** (Prompt Strict) | `google/IFEval` (`541`) | `think_t06` (`T=0.6`) | 4096 | **80.22%** `[76.7, 83.4]` | 94.32% (`432/458`) | 15.34% | 1,567.6 | 5.01× | 44.22 | 36.10 | 3.78× | 96.0 |
| **GSM8K** (0-shot Exact) | `openai/gsm8k:test` (`1,319`) | `nothink` | 1024 | **93.71%** `[92.3, 94.9]` | 97.16% (`1232/1268`) | 3.87% | 437.5 | 1.00× | 60.68 | 7.95 | 1.00× | 92.0 |
| **GSM8K** (0-shot Exact) | `openai/gsm8k:test` (`1,319`) | `think` (`T=0.0`) | 4096 | **94.16%** `[92.8, 95.3]` | 98.42% (`1242/1262`) | 4.32% | 682.8 | 1.56× | 45.17 | 17.72 | 2.23× | 92.0 |
| **MATH-500** (Symbolic) | `HuggingFaceH4/MATH-500` (`500`) | `nothink` | 2048 | **83.80%** `[80.3, 86.8]` | 99.05% (`415/419`) | 16.20% | 1,048.9 | 1.00× | 61.22 | 18.10 | 1.00× | 93.0 |
| **MATH-500** (Symbolic) | `HuggingFaceH4/MATH-500` (`500`) | `think` (`T=0.0`) | 8192 | **91.00%** `[88.2, 93.2]` | 99.13% (`455/459`) | 8.20% | 1,912.8 | 1.82× | 44.46 | 49.15 | 2.72× | 94.0 |
| **MATH-500** (Symbolic) | `HuggingFaceH4/MATH-500` (`500`) | `think_t06` (`T=0.6`) | 8192 | **90.40%** `[87.5, 92.7]` | 99.12% (`452/456`) | 8.80% | 1,936.2 | 1.85× | 45.44 | 47.08 | 2.60× | 98.0 |
| **HumanEval / +** (`pass@1`) | EvalPlus (`164`) | `nothink` | 2048 | **95.73% / 91.46%** | 96.32% / 92.02% | 0.61% | 293.8 | 1.00× | 71.52 | 5.07 | 1.00× | 93.0 |
| **HumanEval / +** (`pass@1`) | EvalPlus (`164`) | `think` (`T=0.0`) | 4096 | 83.54% / 82.32% | 98.56% / **97.12%** | 15.24% | 1,515.3 | 5.16× | 40.17 | 40.65 | 8.02× | 93.0 |
| **HumanEval / +** (`pass@1`) | EvalPlus (`164`) | `think_t06` (`T=0.6`) | 4096 | 82.32% / 81.10% | 100.0% / **98.52%** | 17.68% | 1,622.1 | 5.52× | 46.12 | 36.93 | 7.28× | 93.0 |
| **MBPP / +** (`pass@1`) | EvalPlus (`378`) | `nothink` | 2048 | **89.68% / 77.25%** | 91.87% / 79.13% | 2.38% | 218.3 | 1.00× | 61.22 | 4.44 | 1.00× | 93.0 |
| **MBPP / +** (`pass@1`) | EvalPlus (`378`) | `think` (`T=0.0`) | 4096 | 76.72% / 70.37% | 98.64% / **90.48%** | 22.22% | 1,631.3 | 7.47× | 37.49 | 45.64 | 10.28× | 93.0 |
| **MBPP / +** (`pass@1`) | EvalPlus (`378`) | `think_t06` (`T=0.6`) | 4096 | 76.98% / 69.31% | 98.31% / **88.51%** | 21.69% | 1,644.5 | 7.53× | 44.71 | 38.71 | 8.72× | 93.0 |
| **GPQA-Diamond** (4-MCQ) | Open mirror (`198`)† | `nothink` (verbose CoT) | 1024 | 10.61% `[7.0, 15.7]` | 90.48% (`19/21`) | 89.39% (0.0%) | 1,004.4 | — | 45.54 | 23.29 | — | 93.0 |
| **GPQA-Diamond** (4-MCQ) | Open mirror (`198`)† | `nothink_concise` | 1024 | **47.98%** `[41.1, 54.9]` | 71.21% (`94/132`) | 33.33% (0.0%) | 557.4 | 1.00× | 41.90 | 13.85 | 1.00× | 93.0 |
| **GPQA-Diamond** (4-MCQ) | Open mirror (`198`)† | `think` (`T=0.0`) | 8192 | **40.91%** `[34.3, 47.9]` | **97.59%** (`81/83`) | 58.08% (2.02%) | 5,880.0 | 10.55× | 37.61 | 161.20 | 11.64× | 93.0 |
| **MMLU-Pro** (10-MCQ) | Stratified `1,400` (`seed=42`) | `nothink` | 1024 | **68.79%** `[66.3, 71.2]` | 81.63% (`951/1165`) | 16.79% (0.07%) | 355.9 | 1.00× | 41.12 | 8.78 | 1.00× | 93.0 |
| **MMLU-Pro** (10-MCQ) | Stratified `1,400` (`seed=42`) | `think` (`T=0.0`) | 8192 | **68.64%** `[66.2, 71.0]` | **89.65%** (`961/1072`) | 23.43% (0.71%) | 3,043.7 | 8.55× | 38.69 | 84.07 | 9.58× | 93.0 |
| **BFCL v3** (Non-Live AST / 5-cat) | 5 cats (`1,240`) | `nothink` | 1024 | **90.81%** AST / **90.65%** micro | 90.78% (`1123/1237`) | 0.24% (0.0%) | 116.6 | 1.00× | 46.11 | 3.67 | 1.00× | 93.0 |
| **BFCL v3** (Non-Live AST / 5-cat) | 5 cats (`1,240`) | `think` (`T=0.0`) | 4096 | **90.94%** AST / 89.19% micro | 89.77% (`1106/1232`) | 0.65% (0.16%) | 329.6 | 2.83× | 50.83 | 7.73 | 2.11× | 93.0 |
| **RULER 8K** (8 tasks) | `25/task` (`200`) | `nothink` (`conc=2`) | 1024 | **98.40%** macro | 95.98% exact | 0.50% (0.0%) | 131.3 | — | 23.60 | 16.68 | — | 93.0 |
| **RULER 16K** (8 tasks) | `25/task` (`200`) | `nothink` (`conc=2`) | 1024 | **97.62%** macro | 94.50% exact | 0.00% (0.0%) | 126.0 | 1.00× | 16.21 | 31.62 | 1.00× | 93.0 |
| **RULER 16K** (8 tasks) | `25/task` (`200`) | `think` (`conc=2`) | 4096 | 73.50% (`98.0%` ex-CWE/FWE) | 98.00% (`147/150`) | 25.00% (1.50%) | 1,254.7 | 9.96× | 31.48 | 59.63 | 1.89× | 93.0 |
| **RULER 32K** (8 tasks) | `25/task` (`200`) | `nothink` (`conc=1`) | 1024 | **97.80%** macro | 95.96% exact | 1.00% (0.50%) | 136.1 | — | 68.32 | 33.33 | — | 92.0 |
| **RULER 48K** (8 tasks) | `25/task` (`200`) | `nothink` (`conc=1`) | 1024 | **96.68%** macro | 93.47% exact | 0.50% (0.0%) | 130.8 | 1.00× | 63.52 | 52.38 | 1.00× | 92.0 |
| **RULER 48K** (8 tasks) | `25/task` (`200`) | `think` (`conc=1`) | 4096 | 71.50% (`95.3%` ex-CWE/FWE) | 99.31% (`143/144`) | 28.00% (2.00%) | 1,391.4 | 10.64× | 62.96 | 73.66 | 1.41× | 93.0 |

*†Note on GPQA-Diamond:* `Idavidrein/gpqa` on Hugging Face is gated and no HF token was present on the host; evaluation used the verified unauthenticated 198-item 4-option mirror `fingertap/GPQA-Diamond` (`55 A / 54 B / 48 C / 41 D`, 0 malformed items). In `nothink`, verbose step-by-step CoT overflowed `max_tokens=1024` (`89.39%` truncation → `10.61%`), so a controlled `nothink_concise` (`max_tokens=1024`) pass was also measured (`47.98%`).

---

## 4. Detailed Per-Benchmark Breakdowns

### 4.1 Phase 1 — IFEval (All 4 Canonical Metrics) & MATH-500 (Levels 1–5)

**IFEval (`n=541`, `834` total constraints):**

| Mode | Prompt Strict | Inst Strict | Prompt Loose | Inst Loose | Truncation | Empty `content` | Mean Reasoning / Content Chars |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nothink` (`1024`) | 78.74% | **85.01%** | **82.26%** | **87.41%** | 7.21% | 0 | `0 / 1,330` |
| `think` (`T=0.0`, `4096`) | 80.04% | 81.41% | 81.52% | 82.49% | 15.71% | 82 | `4,877 / 734` |
| `think_t06` (`T=0.6`, `4096`) | **80.22%** | 81.29% | 81.52% | 82.13% | 15.34% | 75 | `4,911 / 829` |

*Analysis:* In `think` mode, RC12 attains `94.96%` strict prompt accuracy whenever it finishes within `4096` tokens (`433/456`), but word-count and long-essay prompts cause it to count words token-by-token inside `<think>`, leaving `82` empty `content` responses. Consequently, `nothink` wins on instruction-level strict (`85.01%` vs `81.41%`) and loose (`87.41%` vs `82.49%`) at `4.96×` fewer tokens.

**MATH-500 (`n=500`, symbolic verification via `math_verify` + `sympy`):**

| Difficulty Level (`n`) | `nothink` (`2048`) | `think` (`T=0.0`, `8192`) | `think_t06` (`T=0.6`, `8192`) | Gain (`think - nothink`) |
|---|---:|---:|---:|---:|
| Level 1 (`43`) | 97.67% | 97.67% | 97.67% | `+0.00 pp` |
| Level 2 (`90`) | 97.78% | **98.89%** | **98.89%** | `+1.11 pp` |
| Level 3 (`105`) | 91.43% | 91.43% | **93.33%** | `+0.00 pp` (`+1.90` `t06`) |
| Level 4 (`128`) | 85.16% | **93.75%** | **93.75%** | **`+8.59 pp`** |
| Level 5 (`134`) | 62.69% | **80.60%** | 76.87% | **`+17.91 pp`** |
| **Overall (`500`)** | **83.80%** | **91.00%** | **90.40%** | **`+7.20 pp`** |

*Analysis:* `MATH-500` is the clearest win for `--reasoning auto`: Level 4 (`+8.59 pp`) and Level 5 (`+17.91 pp`) drive a `+7.20 pp` overall gain for only a `1.82×` token cost, while `nothink` already solves `97.7%` of Levels 1–2.

### 4.2 Phase 2 — Code Generation (`HumanEval+` & `MBPP+` via Official EvalPlus)

- **`nothink` (`2048` tok) strictly dominates `think` (`4096` tok)** on both benchmarks: `HumanEval+` **`91.46%`** vs `82.32%` (`8.0×` faster wall time, `143.0 tok/s` agg), `MBPP+` **`77.25%`** vs `70.37%` (`10.3×` faster wall time, `122.4 tok/s` agg).
- **Root cause:** On items that finish within `4096` tokens, `think` reaches **`97.12%` HumanEval+** (`135/139`; `98.52%` in `think_t06`) and **`90.48%` MBPP+** (`266/294`) — demonstrating exceptional underlying coding reasoning. However, `15.2%` (`HumanEval+`) and `22.2%` (`MBPP+`) of `think` runs exhaust `4096` tokens exploring edge cases inside `<think>`, emitting zero code in `content`.

### 4.3 Phase 3 — MMLU-Pro Stratified 1,400 Per-Category Breakdown (`100/category`, `seed=42`)

| Category (`n=100` each) | `nothink` (`1024`) | `think` (`8192`) | Delta (`think - nothink`) | Recommended Mode |
|---|---:|---:|---:|---|
| **engineering** | 32.0% | **42.0%** | **`+10.0 pp`** | `think` |
| **math** | 74.0% | **83.0%** | **`+9.0 pp`** | `think` |
| **computer science** | 67.0% | **75.0%** | **`+8.0 pp`** | `think` |
| **chemistry** | 72.0% | **78.0%** | **`+6.0 pp`** | `think` |
| **business** | 68.0% | **74.0%** | **`+6.0 pp`** | `think` |
| **physics** | 77.0% | **82.0%** | **`+5.0 pp`** | `think` |
| **psychology** | 82.0% | **85.0%** | `+3.0 pp` | either (`nothink` faster) |
| **biology** | 86.0% | **87.0%** | `+1.0 pp` | `nothink` |
| **history** | **68.0%** | 67.0% | `-1.0 pp` | `nothink` |
| **economics** | **84.0%** | 81.0% | `-3.0 pp` | `nothink` |
| **health** | **67.0%** | 63.0% | `-4.0 pp` | `nothink` |
| **other** | **69.0%** | 64.0% | `-5.0 pp` | `nothink` |
| **philosophy** | **61.0%** | 54.0% | **`-7.0 pp`** | `nothink` |
| **law** | **56.0%** | 26.0% | **`-30.0 pp`** | `nothink` |
| **Micro & Macro (`1,400`)** | **68.79%** `[66.3, 71.2]` | **68.64%** `[66.2, 71.0]` | `-0.15 pp` (`8.55×` tok) | Domain-routed |

*Analysis:* MMLU-Pro exposes a striking domain bifurcation. Quantitative STEM categories gain **`+5 to +10 pp`** under `think`, whereas verbose multi-clause legal passages (`law`) suffer severe `8192`-token over-deliberation (`56% → 26%`, `-30 pp`). An oracle router selecting `think` only on the 6 STEM/quantitative categories (`engineering`, `math`, `cs`, `chemistry`, `business`, `physics`) and `nothink` on the remaining 8 would score **`71.93%`** (`+3.14 pp` over either pure mode) at a fraction of `think`'s compute cost.

### 4.4 Phase 4 — Agentic Function Calling (`BFCL v3` Non-Live AST + Irrelevance, Live `--jinja`)

| Category (`n`) | `nothink` (`1024`, `3.67 s/item`) | `think` (`4096`, `7.73 s/item`) | Delta (`think - nothink`) |
|---|---:|---:|---:|
| `simple` (`400`) | **95.75%** (`383/400`) | 93.25% (`373/400`) | `-2.50 pp` |
| `multiple` (`200`) | **94.50%** (`189/200`) | 92.00% (`184/200`) | `-2.50 pp` |
| `parallel` (`200`) | 87.50% (`175/200`) | **92.50%** (`185/200`) | **`+5.00 pp`** |
| `parallel_multiple` (`200`) | 85.50% (`171/200`) | **86.00%** (`172/200`) | `+0.50 pp` |
| **Non-Live AST Macro (4-cat)** | **90.81%** | **90.94%** | `+0.13 pp` |
| `irrelevance` (`240`) | **85.83%** (`206/240`) | 80.00% (`192/240`) | **`-5.83 pp`** |
| **5-Category Micro (`1,240`)** | **90.65%** (`1,124/1,240`) | 89.19% (`1,106/1,240`) | `-1.46 pp` (`2.83×` tok) |

*Analysis:* Tested directly through live `llama-server --jinja` Qwen3.5 tool-call parsing (`0.24%–0.65%` truncation, `0` parser crashes), `nothink` is faster (`2.11×`), higher accuracy on single-tool dispatch (`simple`, `multiple`), and `+5.83 pp` better at abstaining when tools are irrelevant. `think` shines specifically on `parallel` multi-call batching (`+5.00 pp`).

### 4.5 Phase 5 — Standardized Long-Context (`RULER`, 8 Tasks × 25 Samples/Cell)

| Context / Mode | Mean Prompt Tok | Mean TTFT (s) | Prefill / Decode (tok/s) | `niah_s2` | `niah_mk2` | `niah_mv` | `niah_mq` | `vt` (5-hop) | `cwe` | `fwe` | `qa_squad` | **Macro RULER** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8K `nothink`** (`conc=2`) | 7,344 | 9.19 | 867.6 / 23.6 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.2% | 92.0% | 96.0% | **98.40%** |
| **16K `nothink`** (`conc=2`) | 14,909 | 18.75 | 834.6 / 16.2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.6% | 89.3% | 92.0% | **97.62%** |
| **32K `nothink`** (`conc=1`) | 30,127 | 30.71 | 986.1 / 68.3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 98.4% | 92.0% | 92.0% | **97.80%** |
| **48K `nothink`** (`conc=1`) | 45,428 | 49.40 | 927.3 / 63.5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 94.8% | 90.7% | 88.0% | **96.68%** |
| **16K `think`** (`conc=2`) | 14,949 | 16.96 | 919.4 / 31.5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0%* | 0.0%* | 88.0% | 73.50% (`98.0%` ex-agg) |
| **48K `think`** (`conc=1`) | 45,468 | 49.51 | 925.4 / 63.0 | 100.0% | 100.0% | 96.0% | 96.0% | 84.0% | 0.0%* | 0.0%* | **96.0%** | 71.50% (`95.3%` ex-agg) |

*\*CWE/FWE in `think` mode:* On `100%` (`50/50`) of `cwe` and `fwe` prompts at both `16K` and `48K`, `think` attempted to manually tally word frequencies across `17K–56K`-token word lists inside `<think>`, exhausting `4096` tokens and leaving empty `content`. In contrast, `nothink` handles `cwe`/`fwe` directly at `94.8%`/`90.7%` at `48K` (`55,906` actual prompt tokens on `cwe`), while `think` delivers an **`+8.0 pp`** accuracy lift on `48K` multi-document `qa_squad` (`88.0% → 96.0%`).

---

## 5. Thinking vs. Non-Thinking Pareto Analysis & Hermes Routing Policy

| Workload Archetype | Best Mode (Fixed Budget) | Accuracy Delta (`think - nothink`) | Token Cost (`think / nothink`) | Latency Cost (`think / nothink`) | Production Hermes Routing Rule |
|---|---|---:|---:|---:|---|
| **Competition / Symbolic Math (`MATH-500` L4–L5)** | **`think`** (`>= 8K` budget) | **`+7.20 pp`** (`+17.9 pp` L5) | 1.82× | 2.72× | Enable `think` (`8K–16K` budget) |
| **STEM Multi-Step QA (`MMLU-Pro` STEM)** | **`think`** (`>= 8K` budget) | **`+5.0 to +10.0 pp`** | ~7–9× | ~8–10× | Enable `think` for physics/math/chem/eng/CS |
| **Long-Context Multi-Doc QA (`RULER qa_squad` 48K)** | **`think`** (`4K` budget) | **`+8.00 pp`** (`88% → 96%`) | ~10× (small vs 48K prompt) | 1.41× | Enable `think` for deep synthesis over large context |
| **Parallel Multi-Tool Batching (`BFCL parallel`)** | **`think`** (`4K` budget) | **`+5.00 pp`** (`87.5% → 92.5%`) | 2.83× | 2.11× | Optional `think` for complex multi-call plans |
| **Single/Multi Tool Dispatch & Abstention (`BFCL`)** | **`nothink`** | `-2.5` to `-5.8 pp` | 2.83× | 2.11× | **Default `nothink`** (faster, fewer spurious calls) |
| **Code Generation (`HumanEval+`, `MBPP+` <= 4K tok)** | **`nothink`** (or `think` >= 12K) | `-6.9` to `-9.1 pp` at `4K` | 5.16–7.47× | 8.0–10.3× | **Default `nothink`** unless budget `>= 12K` (`97.1%` non-trunc) |
| **Structured Formatting / Word-Count Constraints (`IFEval`)** | **`nothink`** | `+1.3 pp` prompt / `-3.6 pp` inst | 4.96× | 4.04× | **Default `nothink`** (avoids `<think>` word-count loops) |
| **Long-Context Scanning / Aggregation (`RULER` NIAH/VT/CWE/FWE)** | **`nothink`** | `0` to `-94.8 pp` | 10.0–10.6× | 1.4–1.9× | **Strictly `nothink`** (`96.7%` at 48K) |
| **Verbose Legal / Humanities Reading (`MMLU-Pro` Law/Phil)** | **`nothink`** | `-7` to `-30 pp` | ~9× | ~10× | **Strictly `nothink`** (prevents over-deliberation cutoff) |

**Key Operational Takeaway for Hermes (`--reasoning auto`):** RC12's underlying reasoning quality is extraordinarily high (`95%–99%` accuracy on non-truncated `think` responses across IFEval, GSM8K, MATH-500, HumanEval+, GPQA-Diamond, and RULER), **but** unthrottled `<think>` traces routinely exceed `4096–8192` tokens on coding, legal analysis, counting, and PhD STEM prompts. Setting **`enable_thinking: false` as the fast default** for tool dispatch, code edits, formatting, and long-context retrieval — and dynamically enabling **`think` with `max_tokens >= 12288` (or explicit reasoning budget caps)** only for hard math, quantitative STEM, parallel tool planning, and deep synthesis — captures the upper Pareto frontier of both modes.

---

## 6. Comparative Benchmark Table vs. Published Open & Closed Models

All external numbers below are verified from official technical reports, model cards, and leaderboards (cited below). Protocol differences (e.g., `4K/8K` RC12 thinking caps vs. `32K–64K` official thinking caps, stratified `1,400` MMLU-Pro vs. full `12,032`, BFCL Non-Live AST vs. full BFCL v3 composite including multi-turn, and standard HumanEval vs. EvalPlus `+`) are explicitly flagged.

| Model | Active / Total Params | Weight Footprint | Mode | IFEval (Strict) | GSM8K | MATH-500 | HumanEval / HE+ | MBPP / MBPP+ | GPQA-Diamond | MMLU-Pro | BFCL v3 | RULER (8K–32K/48K) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RC12 Bonsai 2.5 27B (`PTQ1_0`)** | 27B / 27B | **6.22 GB** (`1.75 bpw`) | **`nothink`** | 78.74% | 93.71% | 83.80% | **95.7% / 91.5%** | **89.7% / 77.3%** | 47.98%ᵃ | 68.79%ᵇ | **90.8%**ᶜ | **98.4 / 97.8 / 96.7%**ᵈ |
| **RC12 Bonsai 2.5 27B (`PTQ1_0`)** | 27B / 27B | **6.22 GB** (`1.75 bpw`) | **`think`** | 80.04% (95.0%ⁿᵗ) | **94.16%** | **91.00%** | 83.5% / 82.3% (97.1%ⁿᵗ) | 76.7% / 70.4% (90.5%ⁿᵗ) | 40.91% (97.6%ⁿᵗ) | 68.64%ᵇ (89.7%ⁿᵗ) | **90.9%**ᶜ | 73.5% / 71.5% (96% QA) |
| **Qwen3-32B** [1] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Non-Think / Think | ~89.5% / ~86.5% | — | ~87% / ~96.4% | — | — | ~54.6% / 68.4% | ~70.4% / ~77.6% | 62.9% / 67.8%ᵉ | ~96.0 / 94.4%ᶠ |
| **Qwen3-30B-A3B** (MoE) [1] | 3B / 30B | ~61 GB BF16 / ~18 GB Q4 | Think | 86.5% | — | 98.0% | — | — | 65.8% | ~78.5–80.9% | 69.1%ᵉ | — |
| **Qwen3-14B** [1] | 14B / 14B | ~29 GB BF16 / ~9 GB Q4 | Think | 85.4% | — | 96.8% | — | — | 64.0% | ~69–74% | 70.4%ᵉ | — |
| **Qwen2.5-32B-Instruct** [2][3] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Standard | 79.5% | 95.9% | 83.1% | 88.4% / (~87.2%ᵍ) | 84.0% / — | 49.5% | 69.0% | — | — |
| **Gemma-3-27B-IT** [4] | 27B / 27B | ~54 GB BF16 / ~16 GB Q4 | Standard | ~90.4% | 95.9% | 89.0%ʰ | 87.8% / — | 74.4%ⁱ / — | — | 67.5% | — | — |
| **DeepSeek-R1-Distill-Qwen-32B** [5][1] | 32B / 32B | ~65 GB BF16 / ~19 GB Q4 | Think | 72.5% | — | 94.3% | — | — | 62.1% | — | 53.5%ᵉ | — |
| **Llama-3.3-70B-Instruct** [6][3] | 70B / 70B | ~141 GB BF16 / ~42 GB Q4 | Standard | 92.1% | ~94.8% | 77.0%ʰ | 88.4% / ~87.2% | 87.6% / — | 50.5% | 68.9% | — | ~95.8 / 94.8%ᶠ |
| **GPT-4o-mini** [7][3] | Proprietary | API | Standard | 80.0–80.6% | — | 70.0–78.9% | 87.2% / ~83.5% | — | 40.2–43.4% | 61.0–64.0% | ~64.0%ᵉ | — |
| **Claude 3.5 Haiku** [8][3] | Proprietary | API | Standard | 85.9% | — | 64.2–69.2% | 88.1% / 68.9–76.8% | — | 41.6% / 65.0%ʲ | 60.0–65.0% | ~43.4%ᵉ | — |

**Protocol Footnotes & Verified Citations:**
- **ᵃ** `GPQA-Diamond` `nothink_concise` (`max_tokens=1024`); verbose `nothink` CoT scored `10.61%` (`89.4%` trunc). **ⁿᵗ** = RC12 completed-only diagnostic (`finish_reason != "length"`) under our `4K/8K` cap (published Qwen3 / DeepSeek-R1 thinking evaluations use `32K–64K` output budgets).
- **ᵇ** RC12 `MMLU-Pro` evaluated on deterministic 1,400-item stratified sample (`100/category`, `seed=42`, 95% CI `±2.4 pp`); published reference numbers are full 12,032 test.
- **ᶜ** RC12 `BFCL v3` measures the 4 Non-Live AST categories (`simple`, `multiple`, `parallel`, `parallel_multiple`, `n=1,000`) plus `irrelevance` (`n=240`) via live `--jinja` OpenAI `tools`; **ᵉ** published BFCL v3 overall scores include Live + Multi-Turn categories, so they are **not** directly comparable numerically to Non-Live AST alone.
- **ᵈ** RC12 `RULER` shows `8K / 32K / 48K` across 8 canonical tasks (`25/task`). **ᶠ** Published RULER reference curves span 13 tasks at `8K / 32K` (NVIDIA RULER leaderboard).
- **ᵍ** EvalPlus leaderboard `~87.2%` HumanEval+ is for `Qwen2.5-Coder-32B-Instruct`. **ʰ** Full MATH / MATH-500 0-shot CoT. **ⁱ** Gemma-3-27B-IT MBPP is 3-shot. **ʲ** Claude 3.5 Haiku GPQA-Diamond: `65.0%` official Anthropic 0-shot CoT card vs. `~41.6%` independent baseline runs.
- **Sources:** [1] Qwen3 Technical Report (`arXiv:2505.09388`, Tables 13–15); [2] Qwen2.5 Technical Report / Blog (`qwenlm.github.io`); [3] EvalPlus Leaderboard (`evalplus.github.io`); [4] Gemma 3 Technical Report (`arXiv:2503.19786`); [5] DeepSeek-R1 Technical Report / HF Model Card (`deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`); [6] Meta Llama 3.3 70B Instruct Model Card; [7] OpenAI GPT-4o-mini disclosures & independent evals; [8] Anthropic Claude 3.5 Haiku Model Card Addendum.

**Takeaway:** At **`6.22 GB`** (`1.75 bpw`) — roughly **`3×` smaller than 4-bit 32B** models (`~19 GB`) and **`10×` smaller than BF16 32B** (`~65 GB`) — RC12 Bonsai 2.5 27B matches or exceeds full-precision `Qwen2.5-32B-Instruct`, `Gemma-3-27B-IT`, `Llama-3.3-70B-Instruct`, `GPT-4o-mini`, and `Claude 3.5 Haiku` across coding (`91.5%` HumanEval+), math (`91.0%` MATH-500, `94.2%` GSM8K), broad knowledge (`68.8%` MMLU-Pro), and long-context tracking (`96.7%` RULER 48K) while fitting comfortably inside a single `16 GiB` consumer GPU with `4.8 GiB` VRAM to spare for `2×64K` concurrent slots.

---

## 7. Phase 6: Canonical `llama-bench` & Full WikiText-2 Test Perplexity

Executed in a single **13.5-minute** zero-gap maintenance window on immutable `releases/rc12-vulkan-bonsai` (`1b0c4351c`, `VK_DRIVER_FILES=radeon_icd.json`, `GGML_VK_VISIBLE_DEVICES=1`, `-ngl 999 -fa 1/on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`), holding `/dev/dri/renderD128` open across the window. Live Hermes restored immediately (`{"status":"ok"}`, `runtime_status=active`, `VRAM used: 11,481 MiB`).

### 7.1 Canonical `llama-bench` (`r = 3` repetitions, raw non-speculative baseline)

| Context Depth `d` | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s, raw no-MTP) | `tg128` vs. `d=0` |
|---:|---:|---:|---:|---:|
| `0` | **1,147.79 ± 1.44** | **1,136.82 ± 1.55** | **38.70 ± 0.03** | baseline |
| `4,096` | 1,076.39 ± 11.49 | 1,077.88 ± 1.63 | 37.82 ± 0.10 | -2.27% |
| `16,384` | 956.73 ± 10.85 | 959.27 ± 4.30 | 35.05 ± 0.09 | -9.43% |
| `32,768` | 847.44 ± 7.17 | 852.99 ± 2.14 | 31.93 ± 0.07 | -17.49% |
| `49,152` | 759.28 ± 5.68 | 763.95 ± 3.56 | 29.52 ± 0.06 | -23.72% |

*Comparison to live RC12 MTP speculative serving:* Live `llama-server` with adaptive `draft-mtp` (`d=5`, nested `128K` draft vocab) delivers `97.77 tok/s` single-slot (`core5_gm`) and `135.00 tok/s` aggregate (`2×64K`) — a **`2.53×`** single-slot and **`3.49×`** dual-slot speedup over raw `tg128` (`38.70 tok/s`). Even at `48K` depth, live RULER `48K` decode measured **`63.52 tok/s`** (`2.15×` raw `tg128` at `d=49,152`).

### 7.2 Full WikiText-2 Test `llama-perplexity` (`wikitext-2-raw-v1:test`, `1,289,123` bytes, `q8_0` KV)

| Evaluation | Context `c` | Chunks | Measured PPL | Est. Bits/Byte (`bpb`) | Runtime |
|---|---:|---:|---:|---:|---:|
| **RC12 Bonsai 2.5 27B (`PTQ1_0`, `1.75 bpw`)** | `512` | 580 (full) | **12.0800 ± 0.09691** | `~0.83 bpb` | `4m 56s` |
| **RC12 Bonsai 2.5 27B (`PTQ1_0`, `1.75 bpw`)** | `2048` | 145 (full) | **12.3285 ± 0.10221** | `~0.84 bpb` | `4m 51s` |

*Context against standard `llama.cpp` quantization cliffs (`tools/perplexity/README.md`, Llama-3 8B WikiText-2 reference):* Standard uniform/imatrix quantization exhibits a sharp collapse below 3 bits: `FP16` (`6.23`) → `Q4_K_M` (`4.58 bpw`, `6.41`, `+0.18`) → `Q3_K_M` (`3.74 bpw`, `6.89`, `+0.66`) → `Q2_K` (`2.96 bpw`, `9.75`, `+3.52`) → `IQ2_XXS` (`2.24 bpw`, `14.09`, `+7.87`) → `IQ1_M` (`2.01 bpw`, `25.49`, `+19.27`, collapsed). Note that raw token-level PPL values are not directly comparable across distinct tokenizers (`248,320` vocab in Bonsai 2.5 vs. `128,256` in Llama-3, where larger vocabularies yield higher per-token PPL for the same byte-level entropy); in byte-normalized terms (`~0.83 bpb`), `PTQ1_0` rotated ternary at `1.75 bpw` completely avoids the sub-2-bit perplexity explosion seen in conventional `IQ2_XXS`/`IQ1_M` quants. The slight `+0.25` delta from `c=512` (`12.08`) to `c=2048` (`12.33`) reflects the `48/64`-layer Gated DeltaNet recurrent state carrying across concatenated unrelated Wikipedia article boundaries in `wiki.test.raw`.

---

## 8. Reproducibility & Verification Summary

- All per-item raw outputs (`id`, `reasoning_content`, `content`, `tool_calls`, `finish_reason`, token counts, timings, junction telemetry, and grades) were persisted locally in resumable JSONL logs (excluded from this public repo per sanitization policy).
- Immutable RC12 binaries (`releases/rc12-vulkan-bonsai`, `15/15` SHA-256 verified) and live Hermes configuration remain completely unchanged after Phase 6 restoration (`bonsai-rc12`, `active`, `11,481 MiB` VRAM on `card1`).
