# RC12 Standardized Benchmark & Model Comparison Plan (December 4, 2026)

## 1. Objective

Evaluate **Ternary Bonsai 2.5 27B (`PTQ1_0-mtp`, 1.75 bpw, 6.22 GB weights)** running on immutable **RC12 (`1b0c4351c`, `bonsai-rc12`, AMD Radeon RX 9060 XT 16 GiB, Vulkan RADV)** across a **full standardized capability, coding, tool-calling, long-context, and speed/perplexity benchmark suite** in **both serving modes**:

1. **Non-Thinking Mode (`nothink`):** `chat_template_kwargs: {"enable_thinking": false}` — direct final answer, lowest latency.
2. **Auto-Reasoning Mode (`think`):** live `--reasoning auto` (`enable_thinking: true`), separating `<think>...</think>` into `reasoning_content` and scoring only final `content`.

The output is a reproducible, apples-to-apples comparison report against published results for comparable open-weight and API models (`Qwen3-32B`, `Qwen3-30B-A3B`, `Qwen3-14B`, `Qwen2.5-32B-Instruct`, `Gemma-3-27B-IT`, `DeepSeek-R1-Distill-Qwen-32B`, `Llama-3.3-70B-Instruct`, `GPT-4o-mini`, `Claude 3.5 Haiku`), plus an empirical **Thinking vs. Non-Thinking Pareto table** (accuracy gain vs. token/latency cost) to guide live Hermes routing.

---

## 2. Target System & Protocol Anchors

- **Model & Release:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (SHA-256 `e0fc5f3d...`) served by immutable `releases/rc12-vulkan-bonsai` (`1b0c4351c`, verified against `config/rc12_freeze.json`).
- **Live Server Configuration (Phases 1–5 — zero GPU downtime):**
  - Endpoint: `http://127.0.0.1:18180/v1/chat/completions`, alias `bonsai-rc12`
  - Flags: `-np 2 -c 131072 -b 2048 -ub 512 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1 --slot-prompt-similarity 0.05 --cache-ram 8192 --reasoning auto`
  - Steady-state VRAM: `11,481 / 16,304 MiB` (`4,823 MiB` headroom); concurrency = **`2`** (matches 2×64K slots for ~135 tok/s aggregate throughput).
- **Critical Scoring & Reproducibility Rules:**
  - **Score `choices[0].message.content` ONLY** — never score `reasoning_content`. If `content` is empty due to `finish_reason == "length"`, record as truncated/incorrect (do not mine answers from unfinished `<think>` traces unless explicitly reported as a secondary diagnostic).
  - **Token budgets:**
    - `nothink`: `max_tokens = 1024` (GSM8K/IFEval/BFCL/RULER/MMLU-Pro/GPQA), `2048` (MATH-500/HumanEval+/MBPP+).
    - `think`: `max_tokens = 4096` (IFEval/GSM8K/HumanEval+/MBPP+/BFCL/RULER), `8192` (MATH-500/GPQA-Diamond/MMLU-Pro).
  - **Sampling:** Greedy (`temperature: 0.0, top_k: 1, seed: 42`) for `nothink` (100% deterministic). For `think`, start with greedy (`T=0.0, top_k=1, seed=42`) and monitor `finish_reason == "length"` / repetition-loop rate; if any task shows `> 5%` greedy reasoning-loop truncation, run a controlled Qwen3.5-recommended `T=0.6, top_p=0.95, seed=42` pass on that task and report both explicitly.
  - **Prompt Caching:** Set `"cache_prompt": false` on independent benchmark items (except multi-turn/prefix-shared tests) so per-item timing is clean and unbiased.
  - **Per-Item Checkpointing & Telemetry:** Persist every raw item (`id`, `prompt`, `reasoning_content`, `content`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `wall_s`, `correct`) to resumable `.jsonl` logs, and monitor GPU junction temperature (`< 100 °C` hard ceiling; pause 30s if `>= 98 °C`).

---

## 3. Phased Execution Plan

### Phase 0 — Isolated Eval Environment & Dual-Mode Sanity Check (Zero GPU Downtime)
- Create isolated Python 3.12 virtual environment (`uv venv --python 3.12 eval_rc12/.venv`) and install canonical packages (`httpx`, `openai`, `datasets`, `huggingface_hub`, `tqdm`, `numpy`, `scipy`, `sympy`, `math-verify`, `nltk`, `langdetect`, `immutabledict`, `evalplus`, `lm-eval`).
- Build a shared, resumable async 2-slot OpenAI-compatible eval client (`eval_rc12/eval_client.py`) supporting `nothink` and `think` modes, JSONL resume, retry on transient timeouts, `reasoning_content`/`content` separation, and GPU thermal polling.
- Run a 5-problem sanity check across `nothink` and `think` verifying clean `reasoning_content` separation, `0` parse errors, and live VRAM/junction health.

### Phase 1 — Instruction Following & Math Reasoning (`IFEval`, `GSM8K`, `MATH-500`)
| Benchmark | Dataset / Split | Items | Official Metric | Modes | Est. Time (2 slots) |
|---|---|---:|---|---|---|
| **IFEval** | `google/IFEval` | 541 | Prompt-level & Instruction-level Strict / Loose | `nothink` + `think` | ~10m + ~35m |
| **GSM8K** | `openai/gsm8k` (`test`) | 1,319 | 0-shot Exact Numeric Match | `nothink` + `think` | ~15m + ~55m |
| **MATH-500** | `HuggingFaceH4/MATH-500` | 500 | Symbolic Equivalence (`math_verify` + `sympy`) | `nothink` + `think` | ~15m + ~55m |

### Phase 2 — Code Generation (`HumanEval+` & `MBPP+` via EvalPlus)
| Benchmark | Dataset / Split | Items | Official Metric | Modes | Est. Time (2 slots) |
|---|---|---:|---|---|---|
| **HumanEval / HumanEval+** | EvalPlus `humaneval` | 164 | `pass@1` (base & `+` strict tests) | `nothink` + `think` | ~5m + ~20m |
| **MBPP / MBPP+** | EvalPlus `mbpp` | 378 | `pass@1` (base & `+` strict tests) | `nothink` + `think` | ~10m + ~40m |

- Extract clean Python code blocks from `content` only (never `reasoning_content`) and grade inside the official `evalplus.evaluate` sandbox.

### Phase 3 — Knowledge & Graduate Reasoning (`GPQA-Diamond` & `MMLU-Pro`)
| Benchmark | Dataset / Split | Items | Official Metric | Modes | Est. Time (2 slots) |
|---|---|---:|---|---|---|
| **GPQA-Diamond** | `gpqa_diamond` (4-option MCQ) | 198 | 0-shot CoT Accuracy | `nothink` + `think` | ~8m + ~35m |
| **MMLU-Pro** | `TIGER-Lab/MMLU-Pro` (10-option MCQ, 14 categories) | 1,400 stratified (100/cat, seed=42) + optional full 12,032 `nothink` | Macro & Micro Accuracy (report 95% CI on stratified) | `nothink` + `think` | ~25m + ~110m |

- Note on `GPQA-Diamond`: If HuggingFace `Idavidrein/gpqa` requires a gated HF token that is not present on the host, check available mirrors/local cache and log explicitly rather than fabricating or substituting a non-standard dataset.

### Phase 4 — Agentic Function Calling (`BFCL v3` Non-Live AST & Irrelevance)
| Benchmark | Categories | Items | Official Metric | Modes | Est. Time (2 slots) |
|---|---|---:|---|---|---|
| **BFCL v3** | `simple`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance` | ~1,040 | Official BFCL AST Match & Irrelevance Accuracy | `nothink` + `think` | ~20m + ~65m |

- Pass function definitions through the standard OpenAI `tools` field against `llama-server --jinja` (testing the exact live Hermes Qwen3.5 tool-call parser!), and evaluate parsed `tool_calls` with BFCL AST verification.

### Phase 5 — Standardized Long-Context (`RULER` at `8K, 16K, 32K, 48K`)
| Benchmark | Tasks | Context Lengths | Samples | Metric | Modes |
|---|---|---|---|---|---|
| **RULER** | `niah_single_2`, `niah_multikey_2`, `niah_multivalue`, `niah_multiquery`, `vt` (variable tracking), `cwe` (common words), `fwe` (freq words), `qa_squad` | `8K`, `16K`, `32K`, `48K` | 25/task/len (800 `nothink`; `16K` & `48K` `think` = 400) | RULER Exact / Substring Score + real TTFT & decode tok/s | `nothink` (all 4) + `think` (`16K`/`48K`) |

- Run at `concurrency=1` for `32K/48K` (`concurrency=2` for `8K/16K`) to stay well within VRAM & thermal envelopes (`< 98 °C`).

### Phase 6 — Standardized `llama-bench` & Full WikiText-2 Perplexity (Single Brief GPU Maintenance Window)
- **Only phase that stops Hermes.** Keep the GPU maintenance window tight (no multi-second idle gaps between binaries to avoid `amdgpu` runtime-PM suspend/resume timeouts) and verify `hermes-inference-model.service` returns healthy (`bonsai-rc12`, `11,481 MiB` VRAM on `card1`).
- Run canonical **`llama-bench`** on `releases/rc12-vulkan-bonsai` (`-fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`):
  - `pp512`, `pp2048`, `tg128` at depths `d = 0, 4096, 16384, 32768, 49152` (3 reps each).
- Run full **WikiText-2 test** (`wikitext-2-raw-v1` full test split) **`llama-perplexity`** at `c = 512` and `c = 2048` (`-ctk q8_0 -ctv q8_0 -fa on`), enabling direct comparison against standard `llama.cpp` quantization tables (`BF16`, `Q4_K_M`, `Q3_K_M`, `Q2_K`, `IQ2_XXS`, `IQ1_M`).

### Phase 7 — Comparative Analysis & Sanitized GitHub Publish
- Produce `repo/docs/RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md` containing:
  1. Complete `bonsai-rc12` `nothink` vs. `think` scorecard (accuracy, 95% CIs where stratified, truncation %, mean reasoning tokens, mean content tokens, tok/s, latency ratio).
  2. Apples-to-apples comparison table against published open/closed model scores (`Qwen3-32B`, `Qwen3-30B-A3B`, `Qwen3-14B`, `Qwen2.5-32B`, `Gemma-3-27B-IT`, `DeepSeek-R1-Distill-Qwen-32B`, `Llama-3.3-70B`, `GPT-4o-mini`, `Claude 3.5 Haiku`) with explicit source citations and protocol notes (0-shot vs. few-shot, thinking vs. non-thinking, `1.75 bpw` 6.2 GB VRAM footprint).
  3. Standardized `llama-bench` + WikiText-2 PPL hardware comparison table.
  4. Practical Hermes routing recommendations (when `--reasoning auto` pays off vs. when `enable_thinking: false` is strictly better).
- Update `repo/README.md` and `repo/docs/HANDOFF.md`, run the strict sanitization scan (`0` hits for local paths, usernames, IPs, credentials, raw private logs), and push directly via SSH to `anpao47/URI-bonsai-2.5` (`main`).
