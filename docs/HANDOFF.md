# URI Bonsai 2.5 optimization: handoff and current state

## Project Status: RC12 Frozen & Complete — December 9, 2026

**Optimization and evaluation on immutable RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, `bonsai-rc12`) are formally frozen and complete at the owner's direction.**

- **Frozen production state:** Immutable `releases/rc12-vulkan-bonsai` (`2×64K` slots, `--reasoning auto --reasoning-budget 6144`, steady-state VRAM `~11,521 MiB`), persistent `145 W` zero-loss RX 9060 XT board power cap (`rx9060xt-powercap.service` enabled, temporary sweep helper removed), hardened Hermes `v0.23.6-inference-ui` (`bonsai-rc12` effort-clamp patch archived + native `bonsai-delegation-tiers` plugin wiring `fast`/`tools`/`code`/`standard`/`deep B=12288` tiers), all 3 Hermes user services `active (running)`, `/health` `{"status":"ok"}`.
- **Re-open criteria:** Do not run further micro-tuning or GPU sweeps against RC12 unless the owner initiates a new campaign for a new model checkpoint, major Mesa/RADV Vulkan driver update, or major Hermes upgrade.

---

## RC12 Thermal Efficiency, Hermes Hardening, & Frontier Eval Campaign Completed — December 8–9, 2026

**All four tracks of the post-cutover RC12 campaign (`Track 1 Thermal → Track 2 Hermes Hardening → Track 3 Frontier Evals → Track 4 Publish`) completed on immutable RC12 (`1b0c4351c`, `bonsai-rc12`, zero recompile, zero GPU downtime).** Full telemetry, E2E workflow results, and benchmark tables are documented in [RC12-THERMAL-HERMES-FRONTIER-RESULTS-2026-12-09.md](RC12-THERMAL-HERMES-FRONTIER-RESULTS-2026-12-09.md):

- **Track 1 (`160 W → 145 W / 135 W / 125 W` RX 9060 XT Sustained Thermal & Power Pareto Sweep):** Executed the complete 4-point 3-minute dual-slot sweep using an owner-installed bounded root helper. All capped levels stayed **`<= 82.0 °C` peak junction** (`-3.0 °C` vs. `160 W` `85.0 °C` peak) with **`0` thermal pauses** and **`<= 1.29%` aggregate decode loss**: **`145 W`** (`72.36 tok/s`, **`+1.80%` agg / `+0.24%` per-slot**, `0%` loss, `+3.0%` `tok/s/W`, `81 °C` p95 / `82 °C` peak junc, identical `78 °C` peak mem), **`135 W`** (`70.46 tok/s`, **`-0.87%` agg**, `-10.9 W` steady power, **`+7.6%` `tok/s/W`**, `-141 RPM` fan), and **`125 W`** (`70.16 tok/s`, **`-1.29%` agg**, `-18.2 W` / `-13.1%` steady power, **`+13.6%` `tok/s/W`**, `-385 RPM` / `-26%` fan speed). The owner subsequently persisted the **`145 W`** zero-loss knee via `rx9060xt-powercap.service` and removed the temporary sweep helper. Across `~14.2 h` of stock `160 W` Track 3 continuous dual-slot thinking load, `card1` stayed `<= 92.0 °C` on 4 of 5 runs and triggered only 2 clean `94 °C → 62–63 °C` pauses on the `7.45 h` `MMLU-Pro` run.
- **Track 2 (Live Hermes `reasoning_effort` Hardening, `bonsai_tiers` Deep Delegation Route, & `5/5` E2E Workflows):** Patched Hermes `v0.23.6-inference-ui` (`agent/reasoning_effort.py` + `plugins/model-providers/custom/__init__.py`, `.pre-hardening.bak` backups preserved; portable patch archived at [hermes-patches/01-bonsai-rc12-reasoning-effort-clamp.patch](../hermes-patches/01-bonsai-rc12-reasoning-effort-clamp.patch)) so `bonsai-rc12` clamps cleanly onto `("none", "low", "medium", "xhigh")` across main transport, auxiliary client, and UI labels, and wired the native `bonsai-delegation-tiers` plugin (`delegation.backend: bonsai_tiers`, archived at [hermes-patches/bonsai-delegation-tiers/](../hermes-patches/bonsai-delegation-tiers/)) adding per-task `delegate_task` tiers (`fast` `B=0`, `tools` `B=256`, `code` `B=2560`, `standard` `B=4096` default, and **`deep` `B=12288` / `xhigh` / `max_tokens=14336`** — live-verified end-to-end). Verified **`8/8` effort levels return HTTP 200** (`minimal → low`, `high → medium`, `max/ultra → xhigh`, `0` HTTP 400s). Restarted only `hermes-inference-ui` and `hermes-inference-dashboard` (`0` GPU/model downtime; all 3 Hermes user services `active (running)`, `card1` `active`). All **`5/5` live E2E workflows passed**: interactive Q&A/JSON/table (`agent: none`, `65.2% → 88.4%` cache hit), Librarian `search_approved_bonsai` + `submit_bonsai_draft` (`librarian: none`, `83.7% → 96.3%` cache hit), parallel multi-tool + irrelevance (`nothink 6/6 @ 1.71 s` vs. `B=256 6/6 @ 2.99 s`, `0` parse errors), cached `B=2560` multi-turn `TTLCache` code debugging (`41.0% → 68.4%` cache hit, `100%` live Python unit tests passed), and delegated `B=4096` STEM + live `effort="high" → "medium"` clamp (`2/2` exact, `0` empty responses).
- **Track 3 (Gap-Closing & Un-Saturated Frontier Evals — `2,511` new evals, `5.21M` tokens, `0` empty `content` responses, strict `message.content`/`tool_calls`-only scoring):**
  - **`IFEval` (`n=541`, `B=1536`, `max_tokens=3072`):** **`90.76%` prompt-strict** (`491/541`, `+12.02 pp` vs. `nothink`, `+10.72 pp` vs. uncapped `think`), **`93.76%` inst-strict**, `93.53%` prompt-loose, `95.80%` inst-loose, `2.40%` trunc (`0` empty).
  - **`AIME 2024 + AIME 2025` (`n=60`):** **`80.00%`** (`48/60`: `90.0%` '24 / `70.0%` '25) at `B=6144` (`60%` budget-hit) → **`86.67%`** (`52/60`: **`93.33%` AIME 2024** / **`80.00%` AIME 2025**, `+6.67 pp`) at `B=12288` (`0` empty, `1.67%` trunc).
  - **`MMLU-Pro` Full 14-Category Stratified 1,400 (`B=4096`, `max_tokens=5120`, exact `seed=42` merge):** Ran remaining `1,100` (`82.45%`, `0%` trunc) and merged with prior `300`-item `law+eng+math` JSONL (`77.00%`) → **`81.29%` overall** (`1,138/1,400`, `+12.50 pp` vs. `nothink`, `+12.65 pp` vs. uncapped `think`, **strict win in `14/14` categories**, `0.07%` trunc, `0` empty).
  - **`LiveCodeBench v6` (`test6.jsonl`, `n=175`, 2025-01..04):** **`49.14%` Pass@1** (`86/175`: `100.0%` Easy / `50.0%` Med / `21.25%` Hard) at `B=2560` → **`53.14%` Pass@1** (`93/175`, **`+4.00 pp`**: `97.67%` Easy / **`57.69%` Med** / **`26.25%` Hard**, `71.43%` functional, `3.43%` trunc, `0` empty) at `B=6144` (`145 W` cap: peak `90.0 °C`, `0` pauses over `3.45 h`).
  - **`BFCL v4 multi_turn_base` (`n=200`, official Gorilla 8-env stateful simulator):** **`66.50%`** (`133/200`, `2,133` calls, `25.7 s/item`) in `nothink` → **`70.00%`** (`140/200`, **`+3.50 pp`**, `2,286` calls, `46.5 s/item`) at `B=256`, with **`0` parse errors, `0` leaked tags, `0` truncations, and peak `89.0 °C` (`0` pauses at `145 W`) across all `4,419` tool-loop calls**.

---

## RC12 Reasoning-Budget Tuning & Live Hermes Dual-Mode Routing Cutover Completed — December 8, 2026

**Phases 0–4 of the native `<think>` reasoning-budget tuning and live Hermes dual-mode routing cutover completed on immutable RC12 (`1b0c4351c`, `bonsai-rc12`, zero recompile).** Across `3,686` evaluated benchmark items (`0` GPU downtime during Phases 0–2, peak junction `<= 94.0 °C`, `0` thermal aborts, `0` tool-parser errors), graceful budget closure (`reasoning_budget_tokens` + `reasoning_budget_message`) achieved strict Pareto dominance over uncapped `--reasoning auto` on every tested slice — documented in full in [RC12-REASONING-BUDGET-RESULTS-2026-12-08.md](RC12-REASONING-BUDGET-RESULTS-2026-12-08.md):

- **Coding (`EvalPlus`, `B=2560`):** `HumanEval 97.56% / HumanEval+ 93.29%` (`+10.97 pp` vs. uncapped `think`, `+1.83 pp` vs. `nothink`, `0.0%` trunc), `MBPP 93.65% / MBPP+ 80.69%` (`+10.32 pp` vs. uncapped `think`, `+3.44 pp` vs. `nothink`, `0.26%` trunc, `0` empty).
- **Graduate STEM & Math (`B=6144`):** `GPQA-Diamond 85.35%` (`169/198`, `+44.44 pp` vs. uncapped `think`, `+37.37 pp` vs. `nothink_concise`, `0.0%` trunc, `-17.4%` tokens); `MATH-500 98.20%` (`491/500`, `100%` L1/L2/L4, `94.78%` L5, `0.0%` trunc, `-9.6%` tokens).
- **MMLU-Pro Bifurcation Slice (`n=300`, `B=4096`):** `77.00%` overall (`law 26% → 68%` beating `nothink 56%`, `engineering 42% → 68%`, `math 83% → 95%`, `-41.1%` tokens, `0` empty).
- **Agentic Tools (`BFCL v3` `parallel` + `irrelevance`, `n=440`, `B=256`):** `88.41%` combined (`90.50%` parallel / `86.67%` irrelevance — beating both `nothink` and uncapped `think`, with `0` JSON/tool parse errors and `0` leaked tags across all `1,320` budget-capped calls).
- **Live Production Cutover (Phase 3, `.rc12-pre-budget.bak` backups saved):** Wired server-wide `--reasoning-budget 6144` + `--reasoning-budget-message` safety net into `hermes-inference-model.service`, updated Hermes main/Librarian defaults to fast `nothink` (`reasoning_effort: none`, verified natively supported by RC12's Qwen3.5 Jinja template; note `"high"` returns HTTP 400 so only `none`/`low`/`medium`/`xhigh` are valid) with budget-capped `medium` (`B=2560`/`4096`) on planning, curation, and subagent delegation. Clean `12 s` restart holding `/dev/dri/renderD128` verified `runtime_status=active`, steady-state VRAM `11,481.3 MiB`, all 3 Hermes user services `active`, and `5/5` post-cutover smoke checks passing.
- **Next planned follow-up (`3 → 1 → 2` order):** [RC12 thermal efficiency, Hermes hardening, & frontier eval plan (2026-12-08)](RC12-THERMAL-HERMES-FRONTIER-PLAN-2026-12-08.md) — RX 9060 XT sustained thermal/power-cap tuning (`160 W → 145/135/125 W`), Hermes `"high"`-effort HTTP 400 guard + E2E Librarian/delegation workflow benchmark, and zero-downtime `IFEval` (`B=1536`), `AIME 24/25`, full `1,400` `MMLU-Pro` (`B=4096` merge), and `BFCL v3 Multi-Turn` / `LiveCodeBench` frontier evals.

---

## RC12 Standardized Benchmark Suite Completed — December 5, 2026

**Full Phase 0–7 dual-mode (`enable_thinking: false` vs. `--reasoning auto`) standardized evaluation and comparative analysis completed on live immutable RC12 (`1b0c4351c`, `bonsai-rc12`, RX 9060 XT `gfx1200`).** Across `14,461` evaluated API items (`49.74M` tokens) plus a single `13.5`-minute back-to-back Phase 6 GPU window for canonical `llama-bench` and full WikiText-2 test `llama-perplexity`, live Hermes remained untouched during Phases 0–5 and restored cleanly post-Phase 6 (`active`, `11,481 MiB` VRAM on `card1`, `/health` `ok`). Full results, Thinking vs. Non-Thinking Pareto routing rules, and web-verified published model comparisons are documented in [RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md](RC12-STANDARDIZED-BENCHMARKS-2026-12-05.md):

- **Coding (EvalPlus, `nothink`):** `HumanEval 95.73% / HumanEval+ 91.46%` (`143.0 tok/s` agg), `MBPP 89.68% / MBPP+ 77.25%` (`122.4 tok/s` agg); `think` hits `97.1%` HE+ / `90.5%` MBPP+ on completed items but `15–22%` overflow `4096` tokens.
- **Math & Instruction Following:** `GSM8K 93.71% → 94.16%`, `MATH-500 83.80% → 91.00%` (Level 5 `62.69% → 80.60%`, `+17.91 pp`), `IFEval 78.74% → 80.04%` strict (`85.01%` inst-strict in `nothink`).
- **Knowledge & Agentic Tools:** `MMLU-Pro` stratified `1,400` `68.79%` (`nothink`) / `68.64%` (`think`, `+5..+10 pp` on STEM vs `-30 pp` on `law`); `GPQA-Diamond` `47.98%` (`nothink_concise`) / `40.91%` (`think`, `97.6%` completed-only); `BFCL v3` live `--jinja` `90.81%` AST / `85.83%` irrelevance (`nothink`) vs `90.94%` AST (`92.50%` parallel, `+5.0 pp`) / `80.00%` irrelevance (`think`).
- **Long Context (`RULER` `8K → 48K`, `nothink`):** `98.40%` (8K) → `97.62%` (16K) → `97.80%` (32K) → `96.68%` (48K) (`100%` NIAH+VT at `48K`; `think` lifts `48K qa_squad` `88% → 96%`).
- **Canonical Hardware & PPL (Phase 6):** `llama-bench` raw `pp512 = 1,147.8`, `pp2048 = 1,136.8`, `tg128 = 38.70 tok/s` (`d=0`) → `29.52 tok/s` (`d=49,152`); full WikiText-2 test PPL (`q8_0` KV) `12.0800 ± 0.0969` (`c=512`, 580 chunks) and `12.3285 ± 0.1022` (`c=2048`, 145 chunks).
- **Next planned follow-up:** [RC12 reasoning-budget tuning & Hermes dual-mode routing plan (2026-12-07)](RC12-REASONING-BUDGET-ROUTING-PLAN-2026-12-07.md) — zero-downtime sweep of native per-request `reasoning_budget_tokens` (`HumanEval+`, `MBPP+`, `GPQA-Diamond`, `MMLU-Pro` bifurcation slice, `BFCL v3` `parallel`/`irrelevance`) and live Hermes server-wide `--reasoning-budget` safety-net + dual-mode routing cutover.

---

## Sprint 9 qualified and promoted: RC12 (`1b0c4351c`) — December 4, 2026

**Sprint 9 (RC12a chunked `gqa_q_batch` `N <= 16` + short-context 2-slot `d=5` + skip exact duplicate 170 MiB GDN prompt checkpoint copy on cached turns) executed, qualified across both Legacy and Bench v2 suites, and promoted as an immutable release on December 4, 2026.** Clean source work (`exp/v9-rc12`, `2 files changed, +48/-7`) and a fresh, cache-disabled Ninja build (`build/v9-rc12-clean`, `[560/560]`, zero shader warnings, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Promoted release:** **RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, tree `124d459020dd196366f7bf7641523f5c155cc99c`)**, promoted as an immutable read-only release (`releases/rc12-vulkan-bonsai`) and verified against [rc12_freeze.json](../rc12-handoff/profiles/rc12_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile (cut over & smoke-verified, `.rc11.bak` backups saved):** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`**, alias `bonsai-rc12`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.05`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,481 / 16,304 MiB` (`4,823 MiB` headroom), all 3 Hermes user services `active (running)`, `--reasoning auto`, `enable_thinking: false`, and strict JSON schema smoke-verified.
- **Headline measured gains (`RC12` vs. `RC11` / `Frozen RC4`):**
  - Legacy `2×64K` concurrent decode (4-pair AB/BA): `122.66 → 135.00 tok/s` (**`+10.06%`**, `4/0/0` vs. RC11; **`+65.37%`** vs. RC4, `2/0/0`).
  - Legacy `16K` cached TTFT (4-pair AB/BA): `380.85 → 312.00 ms` (**`-18.21%`**, `4/0/0` vs. RC11; **`-27.97%`** vs. RC4, `2/0/0`).
  - Bench v2 `16K` cached 256-tok TTFT (2-pair AB/BA): `381.80 → 312.50 ms` (**`-18.15%`** vs. RC11).
  - Bench v2 `48K` cached 256-tok TTFT (2-pair AB/BA): `457.85 → 389.00 ms` (**`-15.04%`** vs. RC11).
  - Bench v2 `2×64K 16K` concurrent decode (2-pair AB/BA): `72.81 → 74.58 tok/s` (**`+2.42%`** vs. RC11); Hermes 3-turn `--reasoning auto` wall `17.31 → 17.23 s` (`-0.48%`).
  - Orthogonal prefill & decode neutral within noise: `61K` prefill `884.14 → 883.99` (`-0.02%`, `68.35 s`, exact SHA `b4e3662fae33e853`), Bench v2 `48K` cold prefill `-0.06%` & cached decode `+0.02%`, `16K` cold prefill `-0.07%` (`+85.70%` vs. RC4), `short6_pp_gm` `+0.11%` (`+44.46%` vs. RC4), `core5_gm` `-0.67%` (`+11.60%` vs. RC4).
  - Fidelity & safety (11/11 gates): `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact golden RC4 SHA-256 pairs, `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid `grammar_T08`, `3/3` bit-exact `grammar_d5` (`108.35 tok/s`), **`4/4` and `8/8` bit-exact GDN rollback parity**, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak `2×64K` VRAM `11,477.06 MiB` legacy / `11,753.47 MiB` Bench v2, peak junction `94.0 °C`.
- **Killed/reverted & skipped Sprint 9 tracks:** Phase 2a defer `ctx_dft` `process()` (`< +0.25%` 16K/48K, `-2.82%` 2×64K; killed/reverted), Phase 3 `-ctv q4_0` (`-18.7%..-40.6%` prefill) & `FAST_Q8_DEC` / `FA_SCALAR MMQ` / `SHMEM_STAGING=1` / Wave32 decode FA (`+1.7%..+351%` slower; killed/reverted), Phase 4a `NO_CM_M1` chunked `bf16` CM1 GDN (`+18.9%..+161.3%` slower at `M=512`; killed/reverted), Phase 4b `V` pre-transpose (`<= +0.77%` Amdahl ceiling; skipped), Phase 5 2-branch MTP tree (48-layer recurrent GDN has no tree mask; `n_seqs=2` + `48K N=6` cliff yields `~-15%`; skipped).
- **Immutable rollback references:** **RC11 (`bfcac5ab5`)**, **RC10 (`dcc1bfd7c`)**, **RC9 (`ced1860b5`)**, **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc11.bak`, `config.yaml.rc11.bak`).
- **Key RC12 records:**
  - [RC12 standardized benchmark & model comparison plan](RC12-STANDARDIZED-EVAL-PLAN-2026-12-04.md) — ready-to-execute Phase 0–7 dual-mode (`nothink` vs. `--reasoning auto`) standardized benchmark suite (`IFEval`, `GSM8K`, `MATH-500`, `HumanEval+`, `MBPP+`, `GPQA-Diamond`, `MMLU-Pro`, `BFCL v3`, `RULER 8K–48K`, `llama-bench`, full `WikiText-2` test PPL).
  - [RC12 source handoff](../rc12-handoff/README.md) & [patches](../rc12-handoff/patches/) (`bfcac5ab5..1b0c4351c`, `2 files changed, +48/-7`)
  - [RC12 qualification & promotion report](RC12-QUALIFICATION-2026-12-04.md)
  - [Sprint 9 (RC12) phased optimization plan & handoff](RC12-PHASED-SPRINT-PLAN-2026-12-04.md)

---

## Sprint 8 qualified and promoted: RC11 (`bfcac5ab5`) — December 4, 2026

**Sprint 8 (RC11b RDNA4 Wave32 INT8 `Q×K^T` FlashAttention V2 + RC11c `--slot-prompt-similarity 0.05`) executed, qualified across both Legacy and Bench v2 suites, promoted, and cut over on December 4, 2026.** Clean source work (`exp/v8-rc11`) and a fresh, cache-disabled Ninja build (`build/v8-rc11-clean`, `[560/560]`, zero shader warnings, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC11 (`bfcac5ab519ab7e7ef89ed7c0d4befeb75e1e7ee`, tree `3ab07158d7c3991a3e594fceecf8da480377769f`)**, promoted as an immutable read-only release (`releases/rc11-vulkan-bonsai`) and verified against [rc11_freeze.json](../rc11-handoff/profiles/rc11_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`**, alias `bonsai-rc11`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, **`--slot-prompt-similarity 0.05`**, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,481 / 16,304 MiB` (`4,823 MiB` headroom).
- **Headline measured gains (`RC11` vs. `RC10` / `Frozen RC4`):**
  - `FA_49K` (`D=256 q8_0` kernel): `269.31 → 224.03 ms` (`37.13 → 44.63 TFLOPS`, **`+20.2%`**, `0` VGPR spills, `47.7 KB` LDS).
  - `61K` near-capacity (`60,387` tok, 2-pair AB/BA): `841.59 → 882.80 tok/s` (`71.79 s → 68.44 s`, **`+4.90%`**, **`-3.35 s`** vs. RC10; **`+89.8%`**, **`-61.42 s`** vs. RC4; exact SHA-256 `b4e3662fae33e853`, 2/2 needle).
  - Bench v2 `48K` cold prefill (`52,853` tok, 2-pair AB/BA): `862.18 → 892.20 tok/s` (`61.94 s → 59.89 s`, **`+3.48%`**, **`-2.05 s`** vs. RC10, 100% needle); `48K` cached 256-tok decode `46.72 → 50.75 tok/s` (**`+8.65%`**).
  - Bench v2 Hermes 3-turn `--reasoning auto` (`--slot-prompt-similarity 0.05` vs `0.2`): `17.99 s → 17.26 s` (**`-4.09%`**, **`-0.73 s`**), Turn 2 prefix cache `0 → 743` tokens (`9.74%`), `100%` `2×64K 16K` dual-slot isolation (`agg = 72.84 tok/s`, `+1.07%`).
  - `16K` cold prefill (4-pair AB/BA): `1,028.09 → 1,039.72 tok/s` (**`+1.13%`**, `4/0/0` vs. RC10; **`+85.64%`** vs. RC4, `2/0/0`); `short6_pp_gm` **`+1.05%`** (`4/0/0`).
  - Orthogonal decode within `<= 0.5%`: `core5_gm` `-0.43%` (`+13.02%` vs. RC4), `all6_gm` `-0.35%` (`+14.10%` vs. RC4), `2×64K` `-0.15%` (`+49.39%` vs. RC4), `16K` cached decode `-0.38%` (`+30.53%` vs. RC4; Bench v2 `+0.01%`).
  - Fidelity & safety (10/10 gates): `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact golden RC4 SHA-256 pairs, `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid `grammar_T08`, `3/3` exact `grammar_d5` (`108.58 tok/s`), `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak `2×64K` VRAM `11,477.72 MiB` legacy / `11,753.77 MiB` Bench v2, peak junction `94.0 °C`.
- **Killed/reverted & skipped Sprint 8 tracks:** Phase 1 decode/skinny `PTQ1_GATE_UP_SWIGLU` + `SK32_K4` (`-0.40%..+0.38%`, killed/reverted), Phase 2 MTP `ctx_dft` variants (RC10 already batches `M=2`; vocab/depth/conf_stop regressed acc/2x64K/SHA, killed/reverted), Phase 4 `QKV`/`QKVZ` prefill (`<= 7.0 ms/chunk = 1.56%` < `2.0%` Go/No-Go, skipped), Phase 5 mixed-contention sub-chunking (`mixed_pp` `-20.1%..-43.9%` > `8%` kill gate, killed/reverted; `--slot-prompt-similarity 0.05` kept).
- **Immutable rollback references:** **RC10 (`dcc1bfd7c`)**, **RC9 (`ced1860b5`)**, **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc10.bak`, `config.yaml.rc10.bak`).
- **Key RC11 records:**
  - [RC11 source handoff](../rc11-handoff/README.md) & [patches](../rc11-handoff/patches/) (`dcc1bfd7c..bfcac5ab5`, `5 files changed, +471/-11`)
  - [RC11 qualification & cutover report](RC11-QUALIFICATION-2026-12-04.md)
  - [Sprint 8 (RC11) phased optimization plan & handoff](RC11-PHASED-SPRINT-PLAN-2026-12-04.md)
  - [Sprint 9 (RC12) phased optimization plan & handoff](RC12-PHASED-SPRINT-PLAN-2026-12-04.md) — ready-to-execute Phase 0–6 plan targeting `N<=16` GQA concurrent verify, fast GPU GDN speculative rollback & avoiding `ctx_dft` draft re-eval, long-context decode KV bandwidth, and chunked `coopmat1` `GATED_DELTA_NET` / pre-transposed `V` prefill.

---

## Sprint 7 qualified and promoted: RC10 (`dcc1bfd7c`) — December 4, 2026

**Sprint 7 (RC10a Skinny-Batch WMMA Decode + RC10b Fused `gate+up+SwiGLU` & Long-Context `FLASH_ATTN_EXT`) executed, qualified, promoted, and cut over on December 4, 2026.** Clean source work (`exp/v7-rc10`) and a fresh, cache-disabled Ninja build (`build/v7-rc10-clean`, zero shader warnings, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC10 (`dcc1bfd7c26a55526ee280f3d33648ddd92f624a`, tree `720f001821f0f66142db11f3274e1494bdf6c301`)**, promoted as an immutable read-only release (`releases/rc10-vulkan-bonsai`) and verified against [rc10_freeze.json](../rc10-handoff/profiles/rc10_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`** (`reasoning_effort: medium`), alias `bonsai-rc10`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,481 / 16,304 MiB` (`4,823 MiB` headroom, `~34 MiB` below RC9).
- **Headline measured gains (`RC10` vs. `RC9` / `Frozen RC4`):**
  - `2×64K` concurrent decode: `103.33 → 122.74 tok/s` (**`+18.75%`** vs. RC9, `4/0/0`; **`+49.60%`** vs. RC4, `2/0/0`).
  - `16K` cold prefill: `959.31 → 1,027.64 tok/s` (**`+7.05%`**, **`-1.10 s`** TTFT vs. RC9, `4/0/0`, breaking **`1,000 tok/s`**; **`+83.52%`**, **`-12.88 s`** vs. RC4, `2/0/0`).
  - `61K` near-capacity (`60,387` tok): `756.90 → 840.54 tok/s` (`79.82 s → 71.88 s`, **`+11.05%`**, **`-7.94 s`** vs. RC9; **`+80.72%`**, **`-57.98 s`** vs. RC4; exact SHA-256 `b4e3662fae33e853`).
  - `core5_gm` / `all6_gm` decode: `96.83 → 97.84 tok/s` (`+0.61%` vs. RC9; **`+12.82%`** vs. RC4, `2/0/0`) and `92.72 → 93.52 tok/s` (`+0.48%` vs. RC9; **`+13.95%`** vs. RC4, `2/0/0`).
  - `16K` cached decode / TTFT: `91.64 → 91.84 tok/s` (`+0.42%` vs. RC9; **`+30.61%`** vs. RC4, `2/0/0`), TTFT `380.5 → 379.5 ms` (`-0.11%` vs. RC9; **`-11.84%`** vs. RC4, `2/0/0`).
  - `short6_pp_gm` prefill: `388.49 → 387.89 tok/s` (`-0.24%` vs. RC9; **`+44.06%`** vs. RC4, `2/0/0`).
  - Fidelity & safety (10/10 gates): `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact golden RC4 SHA-256 pairs (all 8 cases), `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid JSON on `grammar_T08`, `3/3` exact `grammar_d5` (`108.06 tok/s`), `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak `2×64K` VRAM `11,477.72 MiB` (`-40 MiB` vs. RC9), peak junction `94.0 °C`.
- **Immutable rollback references:** **RC9 (`ced1860b5`)**, **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc9.bak`, `config.yaml.rc9.bak`).
- **Key RC10 records:**
  - [RC10 source handoff](../rc10-handoff/README.md) & [patches](../rc10-handoff/patches/) (`ced1860b5..dcc1bfd7c`, `5 files changed, +728/-30`)
  - [RC10 qualification & cutover report](RC10-QUALIFICATION-2026-12-04.md)
  - [Sprint 7 (RC10) phased optimization plan & handoff](RC10-PHASED-SPRINT-PLAN-2026-12-04.md)
  - [Sprint 8 (RC11) phased optimization plan & handoff](RC11-PHASED-SPRINT-PLAN-2026-12-04.md) — ready-to-execute Phase 0–6 plan grounded in both RC10 qualification and Bench v2 Hermes baselines (`17.7K`/`52.8K` sustained 256-tok decode, `2×17.7K` long-context concurrent, mixed `17.7K` decode ∥ `13.1K` prefill, and 3-turn `--reasoning auto` tool loop).

---

## Sprint 6 qualified and promoted: RC9 (`ced1860b5`) — December 4, 2026

**Sprint 6 (RC9a Decode + RC9b Prefill) executed, qualified, promoted, and cut over on December 4, 2026.** Clean source work (`exp/v6-rc9`) and a fresh, cache-disabled Ninja build (`build/v6-rc9-clean`, `[556/556]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC9 (`ced1860b5663dacf8cc9a1d52fea92f5255ff158`, tree `c24decc6d6b42c78b231ab1e2488fa99ad69a6fd`)**, promoted as an immutable read-only release (`releases/rc9-vulkan-bonsai`) and verified against [rc9_freeze.json](../rc9-handoff/profiles/rc9_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`** (`reasoning_effort: medium`), alias `bonsai-rc9`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,515 / 16,304 MiB` (`4,789 MiB` headroom).
- **Headline measured gains (`RC9` vs. `RC8` / `Frozen RC4`, undefeated `4/0/0` & `2/0/0` sweeps on all 8 metrics):**
  - `16K` cold prefill: `883.01 → 958.58 tok/s` (**`+8.51%`**, **`-1.41 s`** TTFT vs. RC8, `4/0/0`; **`+71.44%`**, **`-11.81 s`** vs. RC4, `2/0/0`).
  - `61K` near-capacity (`60,387` tok): `710.35 → 756.73 tok/s` (`85.05 s → 79.84 s`, **`-5.21 s`** vs. RC8; **`-50.02 s`** vs. RC4; decode `62.88 → 64.32 tok/s`; exact SHA-256 `b4e3662fae33e853`).
  - `2×64K` concurrent decode: `96.25 → 103.13 tok/s` (**`+7.03%`** vs. RC8, `4/0/0`; **`+26.16%`** vs. RC4, `2/0/0`).
  - `short6_pp_gm` prefill: `365.26 → 382.34 tok/s` (**`+5.28%`** vs. RC8, `4/0/0`; **`+44.87%`** vs. RC4, `2/0/0`).
  - `16K` cached decode / TTFT: `88.97 → 91.91 tok/s` (**`+3.58%`** vs. RC8, `4/0/0`; **`+30.23%`** vs. RC4, `2/0/0`), TTFT `393.1 → 380.5 ms` (**`-2.98%`** vs. RC8, `4/0/0`; **`-11.03%`** vs. RC4, `2/0/0`).
  - `core5_gm` / `all6_gm` decode: `94.55 → 97.15 tok/s` (**`+2.64%`** vs. RC8, `4/0/0`; **`+12.19%`** vs. RC4, `2/0/0`) and `90.55 → 92.93 tok/s` (**`+2.46%`** vs. RC8, `4/0/0`; **`+13.40%`** vs. RC4, `2/0/0`).
  - Fidelity & safety (10/10 gates): `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact golden RC4 SHA-256 pairs (all 8 cases including `math_reasoning`), `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid JSON on `grammar_T08`, `3/3` exact `grammar_d5` (`107.03 tok/s`), `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak VRAM `11,517.73 MiB`, peak junction `96.0 °C`.
- **Immutable rollback references:** **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc8.bak`, `config.yaml.rc8.bak`).
- **Key RC9 records:**
  - [RC9 source handoff](../rc9-handoff/README.md) & [patches](../rc9-handoff/patches/) (`868a53440..ced1860b5`, `8 files changed, +780/-37`)
  - [RC9 qualification & cutover report](RC9-QUALIFICATION-2026-12-04.md)
  - [Sprint 6 (RC9) phased optimization plan & handoff](RC9-PHASED-SPRINT-PLAN-2026-12-04.md)
  - [Sprint 7 (RC10) phased optimization plan & handoff](RC10-PHASED-SPRINT-PLAN-2026-12-04.md) — ready-to-execute Phase 0–6 plan covering **RC10a** (skinny-batch RDNA4 INT8 WMMA `BN=16` `mul_mmq_cm1` decode/verify `M=4..16` + conditional deeper adaptive MTP / width-2 branching) and **RC10b** (fused `gate+up+SwiGLU` `PTQ1_0` for `m=17408` + small-M F32 `alpha`/`beta` fix + RDNA4 `FLASH_ATTN_EXT` `D=256 q8_0` tuning + `-ub 1024` screen).

---

## Sprint 5 qualified and promoted: RC8 (`868a53440`) — December 3, 2026

**Sprint 5 (RC8a + RC8b) executed, qualified, promoted, and cut over on December 3, 2026.** Clean source work (`exp/v5-rc8`) and a fresh, cache-disabled Ninja build (`build/v5-rc8-clean`, `[556/556]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC8 (`868a53440559967a1f550b416ed8403be6de7018`, tree `6d5763b388def912c3f1b2cc3559fd88c25f98c8`)**, promoted as an immutable read-only release (`releases/rc8-vulkan-bonsai`) and verified against [rc8_freeze.json](../rc8-handoff/profiles/rc8_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`** (`reasoning_effort: medium`), alias `bonsai-rc8`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,515 / 16,304 MiB` (`4,789 MiB` headroom).
- **Headline measured gains (`RC8` vs. `RC7` / `Frozen RC4`):**
  - `16K` cold prefill: `752.45 → 882.88 tok/s` (**`+17.28%`**, **`-3.11 s`** TTFT vs. RC7, `4/0/0`; **`+57.78%`**, **`-10.37 s`** vs. RC4).
  - `61K` near-capacity (`60,387` tok): `621.2 → 707.7 tok/s` (`97.25 s → 85.37 s`, **`-11.88 s`** vs. RC7; **`-44.49 s`** vs. RC4; exact SHA-256 `b4e3662fae33e853`).
  - `short6_pp_gm` prefill: `329.39 → 371.92 tok/s` (**`+12.76%`** vs. RC7, `4/0/0`; **`+39.27%`** vs. RC4).
  - `2×64K` concurrent decode: `95.27 → 96.37 tok/s` (**`+1.11%`** vs. RC7, `4/0/0`; **`+17.77%`** vs. RC4).
  - `core5_gm` / `all6_gm` / `16K` cached decode: `95.04 → 94.39` (`-0.59%`), `91.00 → 90.50` (`-0.50%`), `89.69 → 89.16` (`-0.61%`) — all within the `<= 1.0%` non-regression budget (`+7.64%` / `+9.21%` / `+26.79%` vs. RC4); `16K` cached TTFT `380.7 → 377.5 ms` (`-0.83%` vs. RC7; `-11.19%` vs. RC4).
  - Fidelity & safety (10/10 gates): `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact SHA-256 pairs vs. RC7, `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid JSON on `grammar_T08`, `3/3` exact `grammar_d5` (`101.92 tok/s`), `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak VRAM `11,510.57 MiB`, peak junction `94.0 °C`.
- **Immutable rollback references:** **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc7.bak`, `config.yaml.rc7.bak`).
- **Key RC8 records:**
  - [RC8 source handoff](../rc8-handoff/README.md) & [patches](../rc8-handoff/patches/) (`78a6566ba..868a53440`, `8 files changed, +511/-22`)
  - [RC8 qualification & cutover report](RC8-QUALIFICATION-2026-12-03.md)
  - [Sprint 5 (RC8) phased optimization plan & handoff](RC8-PHASED-SPRINT-PLAN-2026-12-03.md)
  - [Sprint 6 (RC9) phased optimization plan & handoff](RC9-PHASED-SPRINT-PLAN-2026-12-04.md) — ready-to-execute Phase 0–6 plan covering **RC9a** (decode `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` single-pass `M=6..8` + confidence-gated draft early-exit) and **RC9b** (shared-`src1` `Q8_128` cache + fused `FWHT → Q8_128`, `mul_mmq_cm1` V3, and conditional chunkwise parallel `GATED_DELTA_NET`).

---

## Sprint 4 qualified and promoted: RC7 (`78a6566ba`) — December 3, 2026

**Sprint 4 executed, qualified, promoted, and cut over on December 3, 2026.** Clean source work (`exp/v4-rc7`) and a fresh, cache-disabled Ninja build (`build/v4-rc7-clean`, `[548/548]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC7 (`78a6566ba0bd1f673e83c831fb9621fc99cfc31d`, tree `0ce84705ec683c28e3500de6f4de3201e2e9e30f`)**, promoted as an immutable read-only release (`releases/rc7-vulkan-bonsai`) and verified against [rc7_freeze.json](../rc7-handoff/profiles/rc7_freeze.json) (13 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`**, alias `bonsai-rc7`, `-b 2048 -ub 512`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,515 / 16,304 MiB` (`4,789 MiB` headroom).
- **Headline measured gains (`RC7` vs. `RC6` / `Frozen RC4`, 4/0/0 & 2/0/0 undefeated sweeps):**
  - `core5_gm` decode: `91.06 → 94.93 tok/s` (**`+4.24%`** vs. RC6; **`+8.76%`** vs. RC4).
  - `all6_gm` decode: `87.27 → 90.92 tok/s` (**`+4.19%`** vs. RC6; **`+10.16%`** vs. RC4).
  - `2×64K` concurrent decode: `92.26 → 95.19 tok/s` (**`+2.47%`** vs. RC6; **`+18.12%`** vs. RC4).
  - `16K` cold prefill: `715.1 → 753.2 tok/s` (**`+5.29%`**, `-1.12 s` TTFT vs. RC6; **`+34.48%`**, `-7.25 s` vs. RC4).
  - `16K` cached decode / TTFT: `86.44 → 89.44 tok/s` (**`+3.40%`** vs. RC6; **`+27.60%`** vs. RC4), TTFT `384.7 → 381.4 ms` (`-0.87%` vs. RC6; `-13.72%` vs. RC4).
  - `61K` near-capacity (`60,387` tok): `595.6 → 622.0 tok/s` (`101.42 s → 97.12 s`, **`-4.30 s`** vs. RC6; **`-32.74 s`** vs. RC4; exact SHA-256 `b4e3662fae33e853`).
  - Fidelity & safety: `450/450` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `4/4` exact SHA-256 pairs vs. RC6, `TV = 0.0 / JSD = 0.0` (`30/30` exact seeds at `T = 0.8`), `20/20` valid JSON on `grammar_T08`, `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`).
- **Immutable rollback references:** **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc6.bak`, `config.yaml.rc6.bak`).
- **Key RC7 records:**
  - [RC7 source handoff](../rc7-handoff/README.md) & [patches](../rc7-handoff/patches/) (`570f2387f..78a6566ba`, `10 files changed, +223/-19`)
  - [RC7 qualification & cutover report](RC7-QUALIFICATION-2026-12-03.md)
  - [Sprint 5 (RC8) phased optimization plan & handoff](RC8-PHASED-SPRINT-PLAN-2026-12-03.md) — ready-to-execute Phase 0–6 plan covering **RC8a** (Adaptive MTP `d=5`/`6`, `RMS_NORM_MUL + fwht_signed` + `SILU_MUL`/`SIGMOID_MUL` grouping, GDN `CONCAT+CONT` elimination, conditional `ctx_dft` device `h_nextn`) and **RC8b** (RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` unpack ALU & LDS optimization).

---

## Sprint 3 qualified and promoted: RC6 (`570f2387f`) — December 3, 2026

**Sprint 3 executed, qualified, promoted, and cut over on December 3, 2026.** Clean source work (`exp/v3-sprint3`) and a fresh, cache-disabled Ninja build (`build/v3-rc6-clean`, `[548/548]`, Vulkan SDK `glslc`) were executed in `neon-bonsai-lab`, verified via SHA-256 transfer to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV).

### Current Production & Source State
- **Live Hermes release:** **RC6 (`570f2387f688543ef109104893a62a28b3475568`, tree `e35e8b8bede172bf863c4814cb5530b8888ff8aa`)**, promoted as an immutable read-only release (`releases/rc6-vulkan-bonsai`) and verified against [rc6_freeze.json](../rc6-handoff/profiles/rc6_freeze.json) (13 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`).
- **Live Hermes profile:** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`**, alias `bonsai-rc6`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `11,471 / 16,304 MiB` (`4,833 MiB` headroom).
- **Headline measured gains (`RC6` vs. `RC5.1` / `Frozen RC4`):**
  - `16K` cold prefill: `635.5 → 715.9 tok/s` (`+12.65%`, `-2.80 s` TTFT vs. RC5.1; `+27.61%`, `-6.12 s` vs. RC4).
  - `61K` near-capacity (`60,387` tok): `539.2 → 595.9 tok/s` (`112.02 s → 101.38 s`, **`-10.64 s`** vs. RC5.1; **`-28.48 s`** vs. RC4; exact SHA-256 `b4e3662fae33e853`).
  - `short6_pp_gm`: `+8.22%` vs. RC5.1 (`+20.35%` vs. RC4); `16K` cached TTFT `-3.87%` vs. RC5.1 (`-9.05%` vs. RC4).
  - Decode & fidelity: `750/750` GFX1200 op-audit (`5x_rep_diff = 0.000000`), `core5_gm` `+0.21%` / `all6_gm` `+0.24%` vs. RC5.1, `TV = 0.0 / JSD = 0.0` at `T = 0.8`, `4/4` GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`).
- **Immutable rollback references:** Both **RC5.1 (`ab1b52a03`)** and **Frozen RC4 (`086933edd`)** remain completely untouched on disk alongside their freeze manifests and service backups.
- **Key RC6 records:**
  - [RC6 source handoff](../rc6-handoff/README.md) & [patches](../rc6-handoff/patches/) (`ab1b52a03..570f2387f`, `7 files changed, +206/-13`)
  - [RC6 qualification & cutover report](RC6-QUALIFICATION-2026-12-03.md)
  - [Sprint 4 (RC7) phased optimization plan & handoff](RC7-PHASED-SPRINT-PLAN-2026-12-03.md) — ready-to-execute Phase 0–5 plan (`GLU+MUL` prefill fusion, graph-level GDN replay cleanup, draft-loop GPU `ARGMAX`, conditional `61K` FA incremental KV, and live Hermes trace/reasoning audit).

---

## Resumed, qualified, and promoted: RC5.1 (`ab1b52a03`) — December 3, 2026

**Project resumed at the owner's direction on December 3, 2026.** Rather than replaying the halted Dec 2 diagnostic wrapper, clean source work and fresh Ninja builds (`build/v2-rc51-clean` with Vulkan SDK `glslc`) were executed inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, branch `exp/v2-opt`), transferred with SHA-256 verification to URI, and qualified on the RX 9060 XT (`gfx1200`, RADV) in two measured sprints (**RC5 `76f7ba73f`** → **RC5.1 `ab1b52a03`**).

### Current Production & Source State
- **Live Hermes release:** **RC5.1 (`ab1b52a035d280565c27fda90f87068b198eca02`, tree `b1450bc6f033ff695f83a9390d792e458838be3b`)**, promoted as an immutable read-only release and verified against [rc5.1_freeze.json](../rc5.1-handoff/profiles/rc5.1_freeze.json) (15 SHA-256 verified files + unified `DVM2` nested draft vocab `draft_vocab_nested_128k.bin`, SHA-256 `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`).
- **Live Hermes profile (owner-approved):** **`2×64K` concurrent slots (`-np 2 -c 131072`)**, **`--reasoning auto`**, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `--slot-prompt-similarity 0.2`, `--cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`, steady-state VRAM `~11.48 GiB` (`> 4.5 GiB` headroom on RX 9060 XT).
- **Immutable rollback reference:** Frozen **RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`)** remains completely untouched on disk alongside its freeze manifest and prior service backups for instant rollback.
- **Key records added on December 3, 2026:**
  - [RC5.1 source handoff](../rc5.1-handoff/README.md) & [ordered patches](../rc5.1-handoff/patches/) (`086933edd..ab1b52a03`, `13 files changed, +420/-46`)
  - [RC5.1 qualification report](RC5_1-QUALIFICATION-2026-12-03.md)
  - [Hermes prefix-cache audit & RC5.1 cutover](HERMES-RC5_1-CUTOVER-2026-12-03.md)
  - [Sprint 3 (RC6) further optimization plan](SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)
- **Operational guard for future benchmarks:** `hermes-inference-model.service` is active on URI using `~11.48 GiB` VRAM. Any future Sprint 3 GPU benchmark run on URI must explicitly coordinate a clean maintenance window (stop the live model service before benchmarking, verify clean idle VRAM, and restore the live service afterward).

---

## Historical pause record (December 2, 2026)

*Preserved verbatim below for complete provenance.*

**Paused at the owner's direction on December 2, 2026.** Do not start GPU jobs, replay a queued run, or change production while paused. The latest F6-R A/B attempt ended at launch; B never started. There is no new physical result to finish. Frozen RC4 remains the reference; RC5 is not qualified.

### What this project optimizes

Ternary Bonsai 2.5 27B PTQ1_0-MTP on the RX 9060 XT 16 GB (RDNA 4 `gfx1200`, Vulkan), for reliable Hermes inference and Librarian work. Optimize useful response latency and validated output, not decode speed alone. Keep the existing Hermes/Hindsight setup separate. Development and offline qualification belong inside GYLF's `neon-bonsai-lab`, not the GYLF host or the `gylf-sandbox` Hermes VM. URI is for reviewed physical runs only. The integrated GPU drives the desktop; do not change display configuration or device permissions to make a test work.

### Reproduce the frozen reference, not a new release

- Start with [Neon's source handoff](../rc4-handoff/README.md), its [40-file manifest](../rc4-handoff/MANIFEST.sha256), ordered patch series, profiles, fixtures and reproduction scripts. The source handoff entered this private repository at `4e06ce02dec6b923aa56b5dcffa234bcf1ea6183`. The original transfer is under `~/.gemini/antigravity/scratch/bonsai-optimization/handoff/rc4-source-handoff` on URI.
- RC4 commit `086933edd77aa4d1214d9fb3c499b4e3182abc5a`, tree `e351ae9ce84b343ba10a77047f46e7ee22c38f3b`; upstream llama.cpp b12760 `d9dae03443bd8cae19b2ecd75d5da316b0b238e7`. The RC3 and RC3 fix-only controls are distinct. The exact patch order and upstream trees are in Neon's handoff. A matching source tree does not imply a byte-identical rebuilt binary.
- The archived primary profile is 64K per agent with two slots; archived single-slot and full-vocabulary fallbacks are documented. Do not infer the live profile from these examples. Keep shipped artifacts and model weights immutable. This repository deliberately excludes binaries, weights, credentials, private logs and live service configuration.

### What was measured

- Earlier RC4 screening reduced short-prompt response time from 3.48 s to 2.10 s in that comparison; the long-prompt case changed little. Both arms passed 3/4 quality cases and missed the same rare-text case. A seven-pair screen completed, but a later long sweep stopped with a server left running; do not infer a reliable long-context speculative break-even. Offline teardown fixes later passed 31 CPU cleanup trials.
- An early warm-up exceeded the original 128 MiB device-wide GTT limit (+252.6 MiB) before the adaptive arm. The log separately showed a 149.6 MiB context checkpoint, not proof it caused the full increase. Use the exact reviewed profile for future guards; do not import the old limit or raise it simply to complete a run.
- Astra physically confirmed one uncached 32K request against the exact archived answer and one uncached 61,440-token single-slot request: exact 326-byte answer, 66 tokens through EOS, 129.098 s and 5.660 Wh GPU board energy. These were control confirmations, not throughput claims or proof for every slot/workload.
- Historical F6-R arm A passed its exact golden response and required snapshots. Arm B matched all 32 comparable fields but failed because four mandatory scheduling receipts were missing from its linked Vulkan artifact. A stale object survived an incremental build; the executable version and registered hash were not proof every final source file was linked. Historical A and B used Vulkan logits and host selection; native Vulkan sampling, compact-vocabulary physical arms C/D, and any gain from the catch-up path remain unqualified. See [Astra's continuation](ASTRA-CONTINUATION.md) for CPU sampler evidence and diagnostic scope.

### Where the project stopped

Clean, cache-disabled GYLF builds used separate directories under `~/workspace/bonsai-optimization/f6r-clean-pair-dec02`. Four CPU-only pairs passed and the stale-library negative check worked. No offline Vulkan ICD was available. The reviewed archive is `~/workspace/bonsai-optimization/f6r-ab-bind-dec02/uri-clean-ab-review.tar.gz` (SHA-256 `fec545a88616076e09c8bf99cb768f2acaffeb9e76e80d0ad71acf63661a2b1c`). Review the bound package record for the diagnostic commits, manifest and mapped-library identity checks. None of this qualified the actual physical launch path.

The staged URI attempt under `~/Projects/ternary_bonsai_2.5_9060XT_optimization/f6r-clean-ab-dec02` used `uri-clean-ab-dec02.service`. Package receipts passed, then A stopped at **execution privileges**, before the test scope or model started. B never ran. The expected restrictions were UID 1000, NoNewPrivs set, and zero effective, permitted and ambient capabilities. The outer unit reported `NoNewPrivileges=no`, a likely lead but not an original field-by-field witness. Passive follow-up found no remaining server or test listener and a runtime-suspended RX 9060 XT at idle memory. Formal cleanup was not certified: the original-time-window guardian and containment receipts are missing, and admission is pending at sequence 39. Treat this as an invalid attempt, not a failed model comparison.

### How a successor can pick this up

1. Wait for the owner to resume this project. Read the last committed records in this order: [attempt outcome](F6R-AB-EXECUTION-2026-12-02.md), [launch preflight](F6R-LAUNCH-PREFLIGHT-2026-12-02.md), [admission hold](F6R-ADMISSION-HOLD-2026-12-02.md), and [independent recovery review](F6R-RECOVERY-REVIEW-2026-12-02.md). Preserve originals, hashes, prior failures and the full journal head. Do not replay or backdate ordinary closeout, delete or edit the journal, reuse the admission, or call passive idle proof of earlier containment.
2. If the owner wants to resume the held diagnostic, have the maintainer and an independent reviewer establish exact failed dispatch/scope identity, original evidence, current resource recovery and journal integrity. No supported late/no-scope closeout was found. If no documented method applies, pause until an expressly approved incident-recovery path exists; missing or disputed evidence leaves the hold intact.
3. Separately qualify the actual parent, dispatcher and scope with **an inert CPU-only process** before any new admission, including restrictions before claim and after dispatch. The sandbox tests modeled the predicate but did not exercise the real user-scope path. A new exact physical package needs its own review and authorization; old registrations cover nothing new. Do not run C/D or promote RC5 on a paper estimate: the prior eight-request plan budgets 630 s against 600 s, and the six-request 508 s estimate was never measured.
4. Prefer the [simple workflow](SIMPLE-OPTIMIZATION-WORKFLOW.md) for future work through an allowed, existing local path after the hold and applicable reviews are resolved. One short matched setting change at a time: fixed prompts, model, context, cache state, sampling and grading; reverse a promising comparison, then validate on fresh tasks. Record time to first text and correct completion, decode and prefill, exact output or grader deltas, VRAM/GTT, temperatures and cleanup. Stop on failed guards or uncertain teardown; no automatic retry, new runner framework, device/firmware changes, or live-service changes.
