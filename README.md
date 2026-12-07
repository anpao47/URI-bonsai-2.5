# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC12 (`1b0c4351c`)

- **Status:** Qualified on December 4, 2026 (`450/450` GFX1200 kernel audit across 3× back-to-back runs with `5x_rep_diff = 0.000000`; dual-suite counterbalanced AB/BA vs. immutable RC11 & Frozen RC4: **Legacy `2×64K` concurrent decode `+10.06%`** (`122.66 → 135.00 tok/s`, `4/0/0` wins; **`+65.37%`** vs. Frozen RC4) via chunked `gqa_q_batch` `N <= 16` + context-aware short-context 2-slot `d=5`, **Legacy `16K` cached TTFT `-18.21%`** (`380.85 → 312.00 ms`, `4/0/0`; **`-27.97%`** vs. RC4), **Bench v2 `16K` cached TTFT `-18.15%`** (`381.80 → 312.50 ms`), **Bench v2 `48K` cached TTFT `-15.04%`** (`457.85 → 389.00 ms`), and **Bench v2 `2×64K 16K` concurrent decode `+2.42%`** (`72.81 → 74.58 tok/s`) via skipping the exact duplicate 170 MiB GDN prompt checkpoint copy on cached turns, `4/4` exact golden RC4 SHA-256 pairs, `61K` needle + exact SHA-256 `b4e3662fae33e853`, `TV = 0.0 / JSD = 0.0` at `T = 0.8` (`30/30` exact seeds), `20/20` valid `grammar_T08`, `3/3` bit-exact `grammar_d5`, `4/4` & `8/8` bit-exact GDN rollback parity, perplexity `11.0366 ± 0.4723` vs. Frozen RC4 `11.0670`, peak `2×64K` VRAM `11,477.06 MiB` legacy / `11,753.47 MiB` Bench v2, peak junction `94.0 °C`), promoted as an immutable read-only release (`releases/rc12-vulkan-bonsai` + `config/rc12_freeze.json`), and cut over & smoke-verified live on Hermes (`2×64K`, `--reasoning auto`, `--slot-prompt-similarity 0.05`, alias `bonsai-rc12`, steady-state VRAM `11,481 / 16,304 MiB`).
- **Immutable rollback references:** **RC11 (`bfcac5ab5`)**, **RC10 (`dcc1bfd7c`)**, **RC9 (`ced1860b5`)**, **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain intact and untouched on disk.

| Metric | Frozen RC4 (`64K`) | RC10 (`dcc1bfd7c`) | RC11 (`bfcac5ab5`) | **RC12 (`1b0c4351c`)** | RC12 vs. RC11 | RC12 vs. RC4 |
|---|---:|---:|---:|---:|---:|---:|
| `2×64K` concurrent decode (tok/s) | 81.69 | 122.61 | 122.66 | **135.00** | **+10.06%** (`4/0/0`) | **+65.37%** (`2/0/0`) |
| `agent_16k_cached` TTFT (ms) | 432.15 | 381.7 | 380.85 | **312.00** | **-18.21%** (`4/0/0`) | **-27.97%** (`2/0/0`) |
| Bench v2 `16K` cached 256-tok TTFT (ms) | — | — | 381.80 | **312.50** | **-18.15%** | — |
| Bench v2 `48K` cached 256-tok TTFT (ms) | — | — | 457.85 | **389.00** | **-15.04%** | — |
| Bench v2 `2×64K 16K` conc decode (tok/s) | — | — | 72.81 | **74.58** | **+2.42%** | — |
| Bench v2 Hermes 3-turn `--reasoning auto` | — | `17.99 s` | `17.31 s` | **`17.23 s`** | **-0.48%** | — |
| `61K` near-capacity prefill (`60,387` tok) | 465.1 (`129.86 s`) | 841.6 (`71.79 s`) | 884.1 (`68.34 s`) | **884.0 (`68.35 s`)** | -0.02% (neutral) | **+90.06%** (**`-61.51 s`**) |
| Bench v2 `48K` cold prefill / cached decode | — | 862.2 / 46.72 | 895.9 / 50.84 | **895.4 / 50.85** | -0.06% / +0.02% | — |
| `agent_16k_cold` prefill (tok/s / TTFT) | 560.57 (`28.31 s`) | 1,028.1 (`15.47 s`) | 1,041.8 (`15.27 s`) | **1,041.5 (`15.27 s`)** | -0.07% (neutral) | **+85.70%** (`2/0/0`) |
| `short6_pp_gm` prefill (tok/s) | 266.76 | 387.24 | 388.19 | **388.62** | +0.11% (neutral) | **+44.46%** (`2/0/0`) |
| `agent_16k_cached` decode (tok/s) | 70.55 | 92.13 | 92.12 | **92.10** | -0.21% (neutral) | **+30.41%** (`2/0/0`) |
| `core5_gm` / `all6_gm` decode (tok/s) | 87.41 / 82.66 | 98.28 / 93.88 | 98.41 / 93.98 | **97.77 / 93.47** | -0.67% / -0.58% | **+11.60% / +12.87%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | 11.0366 ± 0.4723 | 11.0366 ± 0.4723 | **11.0366 ± 0.4723** | +0.0000 (identical) | **-0.0304** (passes `<= 11.067`) |

### Standardized Capability, Long-Context, & Hardware Benchmarks — RC12 (`1b0c4351c`, December 5, 2026)

Full dual-mode (`enable_thinking: false` vs. `--reasoning auto`) evaluation across `14,461` API items (`49.74M` tokens) plus canonical `llama-bench` and full WikiText-2 test `llama-perplexity` — see **[RC12 Standardized Benchmark & Model Comparison Report](docs/RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md)**:

| Benchmark | `nothink` (`enable_thinking: false`) | `think` (`--reasoning auto`) | Headline Note (`6.22 GB`, `1.75 bpw`) |
|---|---:|---:|---|
| **HumanEval / HumanEval+** (`n=164`, EvalPlus) | **95.73% / 91.46%** | 83.54% / 82.32% (`97.1%` non-trunc) | Beats `Llama-3.3-70B` / `GPT-4o-mini` at `143 tok/s` agg |
| **MBPP / MBPP+** (`n=378`, EvalPlus) | **89.68% / 77.25%** | 76.72% / 70.37% (`90.5%` non-trunc) | `nothink` `10.3×` faster at `4K` budget (`122 tok/s` agg) |
| **GSM8K** (`n=1,319`, 0-shot) | 93.71% | **94.16%** | `+0.45 pp` for `1.56×` tokens |
| **MATH-500** (`n=500`, symbolic) | 83.80% (L5 `62.69%`) | **91.00%** (L5 **`80.60%`**) | **`+7.20 pp`** overall, **`+17.91 pp`** on Level 5 |
| **IFEval** (`n=541`, prompt / inst strict) | 78.74% / **85.01%** | **80.04%** / 81.41% (`80.22%` `T=0.6`) | `95.0%` non-trunc `think`; `nothink` uses `5.0×` fewer tok |
| **MMLU-Pro** (stratified `1,400`, 14 cats) | **68.79%** `[66.3, 71.2]` | 68.64% (`89.7%` non-trunc) | Matches `Qwen2.5-32B` / `Llama-3.3-70B`; `think` `+5..+10 pp` STEM |
| **GPQA-Diamond** (`n=198`, 4-MCQ) | **47.98%** concise (`10.6%` verb `1K`) | 40.91% (**`97.6%`** non-trunc) | `58.1%` of PhD items exceed `8K` budget (`2.0%` loops) |
| **BFCL v3** (`n=1,240`, live `--jinja` tools) | **90.81%** AST / **85.83%** irrel | **90.94%** AST (`92.5%` parallel) | `nothink` `90.65%` 5-cat micro at `3.67 s/call` |
| **RULER Long-Context** (`8K → 48K`, 8 tasks) | **98.40% → 97.62% → 97.80% → 96.68%** | 73.5% (16K) / 71.5% (48K; **96% QA**) | Only `-1.72 pp` across `8K → 48K`; `100%` NIAH+VT at `48K` |
| **Canonical `llama-bench`** (raw, no MTP) | `pp512: 1,147.8` / `tg128: 38.70` (`d=0`) | `tg128: 29.52 tok/s` (`d=49,152`) | Live MTP yields `2.53×–3.49×` speedup (`97.8–135.0 tok/s`) |
| **Full WikiText-2 Test PPL** (`q8_0` KV) | **`12.0800 ± 0.0969`** (`c=512`, 580 chunks) | **`12.3285 ± 0.1022`** (`c=2048`, 145 chunks) | `~0.83 bpb` on `248K` vocab; zero `1.75 bpw` collapse |

## Repository Guide

- **[RC12 reasoning-budget tuning & Hermes dual-mode routing plan (2026-12-07)](docs/RC12-REASONING-BUDGET-ROUTING-PLAN-2026-12-07.md)** — next-phase zero-downtime sweep of RC12's native `reasoning_budget_tokens` / `--reasoning-budget` graceful `</think>` closure across `HumanEval+`, `MBPP+`, `GPQA-Diamond`, `MMLU-Pro` (`law` + STEM), and `BFCL v3`, followed by live Hermes safety-net and dual-mode routing cutover.
- **[RC12 standardized benchmark & model comparison report (2026-12-05)](docs/RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md)** — complete dual-mode (`nothink` vs. `--reasoning auto`) results across `IFEval`, `GSM8K`, `MATH-500`, `HumanEval+`, `MBPP+`, `GPQA-Diamond`, `MMLU-Pro`, `BFCL v3`, `RULER 8K–48K`, canonical `llama-bench`, and full `WikiText-2` test perplexity, plus Thinking vs. Non-Thinking Pareto routing policy and web-verified comparisons against published open/closed models.
- **[RC12 standardized benchmark & model comparison plan (2026-12-04)](docs/RC12-STANDARDIZED-EVAL-PLAN-2026-12-04.md)** — execution protocol for the Phase 0–7 benchmark suite.
- **[RC12 source handoff](rc12-handoff/README.md)** — incremental RC11→RC12 (`09-rc11-to-rc12-1b0c4351c.patch`, `+48/-7`) and cumulative RC4→RC12 (`rc4-to-rc12-1b0c4351c.patch`) patches, [checksum manifest](rc12-handoff/MANIFEST.sha256), portable [RC12 serving profiles](rc12-handoff/profiles/rc12_profiles.env), and [freeze manifest](rc12-handoff/profiles/rc12_freeze.json).
- **[RC12 qualification & promotion report (2026-12-04)](docs/RC12-QUALIFICATION-2026-12-04.md)** — Sprint 9 engineering stack (RC12a chunked `gqa_q_batch` `N <= 16` + short-context 2-slot `d=5` + skip duplicate 170 MiB GDN prompt checkpoint on cached turns), 450/450 GFX1200 op audit, dual-suite AB/BA tables (Legacy + Bench v2), `61K` & `48K` needle/SHA parity, 4/4 & 8/8 GDN rollback parity, fidelity gates, and retired/skipped tracks.
- **[Sprint 9 (RC12) phased optimization plan & handoff (2026-12-04)](docs/RC12-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC12.
- **[RC11 source handoff](rc11-handoff/README.md)** — incremental RC10→RC11 (`08-rc10-to-rc11-bfcac5ab5.patch`) and cumulative RC4→RC11 (`rc4-to-rc11-bfcac5ab5.patch`) patches, [checksum manifest](rc11-handoff/MANIFEST.sha256), portable [RC11 serving profiles](rc11-handoff/profiles/rc11_profiles.env), and [freeze manifest](rc11-handoff/profiles/rc11_freeze.json).
- **[RC11 qualification & cutover report (2026-12-04)](docs/RC11-QUALIFICATION-2026-12-04.md)** — Sprint 8 engineering stack (RC11b RDNA4 Wave32 INT8 `Q×K^T` FlashAttention V2 `dequant_q8_0_transpose_i8.comp` + `flash_attn_cm1_flip_q8k.comp` + RC11c `--slot-prompt-similarity 0.05`), 450/450 GFX1200 op audit, dual-suite AB/BA tables (Legacy + Bench v2), `61K` & `48K` needle/SHA parity, fidelity gates, killed/skipped tracks, and live Hermes `bonsai-rc11` cutover verification.
- **[Sprint 8 (RC11) phased optimization plan & handoff (2026-12-04)](docs/RC11-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC11.
- **[RC10 source handoff](rc10-handoff/README.md)** — incremental RC9→RC10 (`07-rc9-to-rc10-dcc1bfd7c.patch`) and cumulative RC4→RC10 (`rc4-to-rc10-dcc1bfd7c.patch`) patches, [checksum manifest](rc10-handoff/MANIFEST.sha256), portable [RC10 serving profiles](rc10-handoff/profiles/rc10_profiles.env), and [freeze manifest](rc10-handoff/profiles/rc10_freeze.json).
- **[RC10 qualification & cutover report (2026-12-04)](docs/RC10-QUALIFICATION-2026-12-04.md)** — Sprint 7 engineering stack (RC10a skinny-batch RDNA4 INT8 WMMA `BN=16` `mul_mmq_cm1` for `M=6..16` + RC10b fused dual-weight `PTQ1_GATE_UP_SWIGLU` across 63/63 FFN layers + RDNA4 `D=256` `FLASH_ATTN_EXT` Wave32 `Br=128` & chunked `gqa_q_batch`), 450/450 GFX1200 op audit, AB/BA tables vs. RC9 & RC4, `61K` needle (`71.88 s`), fidelity gates, retired/skipped tracks, and live Hermes cutover verification.
- **[Sprint 7 (RC10) phased optimization plan & handoff (2026-12-04)](docs/RC10-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC10.
- **[RC9 source handoff](rc9-handoff/README.md)** — incremental RC8→RC9 (`06-rc8-to-rc9-ced1860b5.patch`) and cumulative RC4→RC9 (`rc4-to-rc9-ced1860b5.patch`) patches, [checksum manifest](rc9-handoff/MANIFEST.sha256), portable [RC9 serving profiles](rc9-handoff/profiles/rc9_profiles.env), and [freeze manifest](rc9-handoff/profiles/rc9_freeze.json).
- **[RC9 qualification & cutover report (2026-12-04)](docs/RC9-QUALIFICATION-2026-12-04.md)** — Sprint 6 engineering stack (RC9a decode `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` single-pass `M=6..8` + RC9b shared-`src1` `Q8_128` cache & direct `fwht_signed[_swiglu] -> Q8_128` + `mul_mmq_cm1` V3 coalesced epilogue & `BM=64` small-M tile), 450/450 GFX1200 op audit, undefeated 4/0/0 AB/BA tables vs. RC8 & 2/0/0 vs. RC4, `61K` needle (`79.84 s`), fidelity gates, retired/skipped tracks, and live Hermes cutover verification.
- **[Sprint 6 (RC9) phased optimization plan & handoff (2026-12-04)](docs/RC9-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC9.
- **[RC8 source handoff](rc8-handoff/README.md)** — incremental RC7→RC8 (`05-rc7-to-rc8-868a53440.patch`) and cumulative RC4→RC8 (`rc4-to-rc8-868a53440.patch`) patches, [checksum manifest](rc8-handoff/MANIFEST.sha256), portable [RC8 serving profiles](rc8-handoff/profiles/rc8_profiles.env), and [freeze manifest](rc8-handoff/profiles/rc8_freeze.json).
- **[RC8 qualification & cutover report (2026-12-03)](docs/RC8-QUALIFICATION-2026-12-03.md)** — Sprint 5 engineering stack (RC8a fused GDN `CONCAT+TRANSPOSE+CONT+SSM_CONV+SILU` + RC8b RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` V2), 450/450 GFX1200 op audit, AB/BA tables vs. RC7 & RC4, `61K` needle (`85.37 s`), fidelity gates, retired tracks, and live Hermes cutover verification.
- **[Sprint 5 (RC8) phased optimization plan & handoff (2026-12-03)](docs/RC8-PHASED-SPRINT-PLAN-2026-12-03.md)** — profiler-grounded Phase 0–6 plan executed to produce RC8.
- **[RC7 source handoff](rc7-handoff/README.md)** — incremental RC6→RC7 (`04-rc6-to-rc7-78a6566ba.patch`) and cumulative RC4→RC7 (`rc4-to-rc7-78a6566ba.patch`) patches, [checksum manifest](rc7-handoff/MANIFEST.sha256), portable [RC7 serving profiles](rc7-handoff/profiles/rc7_profiles.env), and [freeze manifest](rc7-handoff/profiles/rc7_freeze.json).
- **[RC7 qualification & cutover report (2026-12-03)](docs/RC7-QUALIFICATION-2026-12-03.md)** — Sprint 4 engineering stack (`fwht_signed_swiglu` + FWHT graph-optimizer protection + speculative target GPU sampling + `set_sampler` fast-path), 450/450 GFX1200 op audit, 4/0/0 AB/BA tables vs. RC6 & RC4, `61K` needle, fidelity gates, retired tracks, and live Hermes cutover verification.
- **[Sprint 4 (RC7) phased optimization plan (2026-12-03)](docs/RC7-PHASED-SPRINT-PLAN-2026-12-03.md)** — profiler-grounded Phase 0–5 plan executed to produce RC7.
- **[RC6 source handoff](rc6-handoff/README.md)** & **[RC6 qualification report (2026-12-03)](docs/RC6-QUALIFICATION-2026-12-03.md)** — Sprint 3 (`Q8_128` Hadamard INT8 WMMA + fused `CM1_ADD`) provenance and immutable release.
- **[RC5.1 source handoff](rc5.1-handoff/README.md)** & **[RC5.1 qualification report (2026-12-03)](docs/RC5_1-QUALIFICATION-2026-12-03.md)** — Sprint 1 (RC5) + Sprint 2 (RC5.1) provenance and immutable intermediate release.
- **[Hermes RC5.1 prefix-cache audit & cutover (2026-12-03)](docs/HERMES-RC5_1-CUTOVER-2026-12-03.md)** — `1×64K` vs. `2×64K` multi-turn tool-loop + subagent prefix-cache benchmark (`99.86%` cache hit).
- **[Sprint 3 (RC6) further optimization plan (2026-12-03)](docs/SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)** — profiler-grounded design plan that produced RC6.
- **[Handoff & continuation log](docs/HANDOFF.md)** — current RC9 operational state, RC8/RC7/RC6/RC5.1 records, and preserved December 2, 2026 pause record.
- **[Neon’s exact RC4 source handoff](rc4-handoff/README.md)** — immutable RC4 baseline provenance, [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- **[Astra’s continuation and prior gate record](docs/ASTRA-CONTINUATION.md)**.

The repo does not include model weights, compiled executables, private benchmark logs, live service configuration, or credentials.
