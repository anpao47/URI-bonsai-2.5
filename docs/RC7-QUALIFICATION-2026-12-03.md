# RC7 Qualification & Live Hermes Cutover Report — Ternary Bonsai 2.5 27B on RDNA 4

- **Release Tag:** **RC7 (`78a6566ba0bd1f673e83c831fb9621fc99cfc31d`, tree `0ce84705ec683c28e3500de6f4de3201e2e9e30f`)**
- **Qualification Date:** 2026-12-03
- **Hardware / Stack:** URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV), clean cache-disabled Ninja build (`build/v4-rc7-clean`, `[548/548]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`)
- **Immutable References Preserved Untouched:**
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Checkpoint:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab:** `draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Sprint 4 (RC7) Engineering Summary

RC7 builds directly on RC6 (`570f2387f`) via two clean, bit-exact / distribution-exact tracks that passed every screening and kill gate:

1. **Phase 1 — Fused `GLU + MUL + FWHT` (`fwht_signed_swiglu`) & Graph-Optimizer FWHT Protection (`73b2c45b6`, `GGML_VK_FUSE_GLU_MUL=1` default):**
   - Root-cause profiling of RC6 (`GGML_VK_SYNC_LOGGER=1` + `GGML_VK_PERF_LOGGER=1`) revealed that `ggml_vk_graph_optimize` was interleaving independent layer `FILL`/`GET_ROWS`/`VIEW` nodes between `MUL(signs)`, `RESHAPE`, and `MUL_MAT(hadamard)`, splitting **142 of 257** `MUL_RESHAPE_MUL_MAT` Hadamard fusions in half on GDN layers (`+23 ms/chunk` wasted `MUL` traffic), while all **64** FFN `GLU` dispatches (`21.7 ms/chunk`) performed a separate `17408 × 512` F32 activation round-trip before sign-flip + FWHT.
   - Added `fwht_signed_swiglu` (`#ifdef FWHT_SWIGLU` in `fwht.comp`, 4 bindings: `gate`, `dst`, `signs`, `up`) to fuse `GLU(SWIGLU split) -> MUL(signs) -> RESHAPE -> MUL_MAT(hadamard)` in a single pass (`64/64` FFN layers), and added `keep_pattern` + lookahead + alloc-dependency protection in `ggml_vk_graph_optimize` for both `fwht_signed_swiglu` (`64` hits) and `fwht_signed` (`193` hits).
   - Reduced 512-token prefill GPU time from `632.2 ms → 598.7 ms` (`-33.5 ms/chunk`, `pp512: 805.95 → 851.21 tok/s`) while also accelerating speculative verify decode (`+1.86% core5_gm`, `+1.95% 16K cached tg`, `+1.29% 2×64K`) with `100%` SHA-256 parity and identical `PPL = 11.0366`.

2. **Phase 3 — Speculative Target GPU Sampling (`BONSAI_DRAFT_GPU_ARGMAX=1` default) & `set_sampler` Fast-Path (`78a6566ba`):**
   - While `ctx_dft` already ran backend `TOP_K K=10` on GPU (`13.0 µs/step` on `64K` `DVM2`), `ctx_tgt` defaulted to `backend_sampling = false`, downloading `5 × 248,320 × 4 = 4.97 MB` of F32 logits over PCIe and scanning `1.24M` floats on CPU every verify cycle.
   - Automatically enables target GPU sampling (`GGML_OP_ARGMAX` / `GGML_OP_TOP_K`) when speculative decoding is active and grammar, reasoning budget, pre-sampling `n_probs`, and TTS are absent, with explicit `common_sampler_backend_sampling_enabled()` guarding CPU fallback for grammar and reasoning-budget requests.
   - Skips the redundant `248K` CPU logit copy in `common_sampler_sample` when the backend already returned a sampled token ID without raw logits/probs.
   - Eliminated a `~16–19 ms/request` latency spike caused by `llama_context::set_sampler` unconditionally setting `sched_need_reserve = true` (destroying and re-reserving all 64 layers on every request): now reserves once with sampler headroom in `graph_max_nodes()` and only resets `gf_res_prev` on subsequent sampler switches (`short6_pp_gm` delta flipped from `-5.29%` → `+0.50%`).

---

## 2. Full Qualification Results (`campaign_v4/rc7_final_qual/`)

### A. 4 Counterbalanced AB/BA Pairs vs. Immutable RC6 (`570f2387f`)

Every single metric achieved a **4/0/0 undefeated sweep** over immutable RC6:

| Metric | Immutable RC6 (`570f2387f`) | **RC7 (`78a6566ba`)** | Median Δ | Range | W/L/T |
|---|---:|---:|---:|---:|---:|
| **`core5_gm` decode (tok/s)** | 91.06 | **94.93** | **+4.24%** | `[+3.32%, +4.62%]` | **4/0/0** |
| **`all6_gm` decode (tok/s)** | 87.27 | **90.92** | **+4.19%** | `[+3.46%, +4.54%]` | **4/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 92.26 | **95.19** | **+2.47%** | `[+1.78%, +3.51%]` | **4/0/0** |
| **`agent_16k_cold` prefill (tok/s)** | 715.07 | **753.17** | **+5.29%** | `[+5.19%, +5.39%]` | **4/0/0** |
| **`agent_16k_cold` TTFT (s)** | 22.21 s | **21.09 s** | **-5.00% (`-1.12 s`)** | `[-5.10%, -4.92%]` | **4/0/0** |
| **`agent_16k_cached` decode (tok/s)** | 86.44 | **89.44** | **+3.40%** | `[+2.67%, +4.17%]` | **4/0/0** |
| **`agent_16k_cached` TTFT (ms)** | 384.7 ms | **381.4 ms** | **-0.87%** | `[-1.33%, -0.29%]` | **4/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 321.53 | **329.54** | **+2.14%** | `[+1.83%, +2.80%]` | **4/0/0** |
| **RC6 vs. RC7 SHA-256 parity** | — | **4/4 pairs exact** | **100%** (all 8 single + 2-slot cases) | — | **PASS** |

### B. 2 Counterbalanced AB/BA Pairs vs. Immutable Frozen RC4 (`086933edd`)

| Metric | Frozen RC4 (`64K`) | **RC7 (`78a6566ba`)** | Median Δ | W/L/T |
|---|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s / TTFT)** | 559.43 (`28.37 s`) | **752.33 (`21.11 s`)** | **+34.48% (`-7.25 s`)** | **2/0/0** |
| **`agent_16k_cached` decode / TTFT** | 69.80 / `443.1 ms` | **89.06 / `381.7 ms`** | **+27.60% tg / -13.72% TTFT** | **2/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 267.30 | **329.33** | **+23.21%** | **2/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 80.86 | **95.50** | **+18.12%** | **2/0/0** |
| **`all6_gm` decode (tok/s)** | 82.51 | **90.89** | **+10.16%** | **2/0/0** |
| **`core5_gm` decode (tok/s)** | 87.26 | **94.91** | **+8.76%** | **2/0/0** |

### C. `61K` Near-Capacity Comparison (`60,387` prompt tokens)

| Arm | Prompt (tok) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Needle | Output SHA-256 |
|---|---:|---:|---:|---:|---|---|
| Immutable RC6 (`570f2387f`) | 60,387 | 595.6 | 101.42 s | 61.23 | `True` | `b4e3662fae33e853` |
| **RC7 (`78a6566ba`)** | 60,387 | **622.0 (+4.43%)** | **97.12 s (-4.30 s)** | **63.14 (+3.12%)** | **`True`** | **`b4e3662fae33e853` (EXACT)** |

### D. Numerical, Stochastic, Grammar, GDN Rollback, & Safety Gates (10/10 PASS)

| Gate | Requirement | Measured RC7 Result | Status |
|---|---|---|---|
| **GFX1200 Op Audit (`GGML_VK_VISIBLE_DEVICES=1`)** | 3× back-to-back `450/450`, `5x_rep_diff == 0.000000` | `150/150` × 3 = **`450/450 PASSED (0 FAILED)`**, `max_5x_rep_diff = 0.000000` | **PASS** |
| **Frozen Perplexity (`c=512`, 20 chunks, `q8_0` KV)** | `<= 11.067` | **`11.0366 ± 0.47231`** (identical to RC6 `11.0366`) | **PASS** |
| **`T=0.8` Stochastic Parity (`color`, `digit`, `fruit`)** | `TV == 0.0`, `JSD == 0.0` (`30/30` seeds vs. `d=0`) | **`TV = 0.000000, JSD = 0.000000`, `30/30` exact seeds** on all 3 prompts | **PASS** |
| **`grammar_T08` Strict JSON Validity** | `20/20` valid JSON | **`20/20` valid JSON** | **PASS** |
| **Grammar `d=5` Bit-Exact Check** | `3/3` valid JSON, bit-exact vs. `d=4` | **`3/3` valid JSON**, `100.66 tok/s`, bit-exact `True` | **PASS** |
| **Stateful GDN 4-Turn Rollback Parity** | `4/4` bit-exact (`d=4` vs. `d=0`) | **`4/4` bit-exact** | **PASS** |
| **`2×64K` Peak VRAM** | `<= 12,800 MiB` | **`11,510.57 MiB`** (`+44 MiB` vs. RC6, `4.79 GiB` reserve) | **PASS** |
| **Peak Junction Temperature** | `< 101 °C` | **`94.0 °C`** | **PASS** |

---

## 3. Retired / No-Go Sprint 4 Tracks (Kill Gates Enforced)

- **Phase 0 `-ub 1024` vs. `-ub 512` (Keep `-ub 512`):** Counterbalanced AB/BA on RC6 regressed `16K` cold prefill `-2.31%` (`713.3 → 696.8 tok/s`), `61K` cold prefill `-1.70%`, and added `+342 MiB` VRAM (`11,487 → 11,829 MiB`).
- **Phase 2 Graph-Level GDN Replay Cleanup (Retired):** Removing `gathered=true` on `spk/spv/spgb` cut `GET_ROWS` `193 → 49` but regressed decode `-0.36%` due to 48 serializing WAR barriers before `store_inputs()`. Keeping `gathered=true` and skipping dead `store_inputs()` when `!keep` yielded only `+0.19%` `core5_gm` (`-0.20%` `2×64K`, below the `+1.0%` kill gate); cleanly reverted before Phase 3.
- **Phase 4 `61K` `FLASH_ATTN_EXT` Incremental KV Dequant (No-Go):** Roofline calculation on `use_dequant_kv` (`16` full-attention layers × `118` chunks at `61K`) totals `363.6 GB` (`~1.24 s` at `293.6 GB/s` = `1.27%` of `97.1 s`, strictly below the `+3%` kill gate), while persistent FP16 KV across 16 layers × 64K would require `+4.0 GiB` VRAM and breach the `12,500 MiB` `2×64K` VRAM ceiling.

---

## 4. Phase 0 Live Hermes Trace Findings (Operational Notes)

Non-destructive live endpoint probing identified four operational UX recommendations (documented locally; no live service configs committed):
1. Bonsai 2.5's GGUF Jinja template supports `reasoning_effort` values `none`, `low`, `medium`, `xhigh` (`"high"` returns HTTP 400; `"ultra"` throws HTTP 500 if forwarded verbatim). Using `low` or `none` on routine tool/lookup turns reduces single-turn wall time by `34%–77%` (`5.02 s` default → `3.32 s` `low` / `1.14 s` `none`).
2. Multi-turn prefix-cache reuse (`--slot-prompt-similarity 0.2 --cache-ram 8192`) measured `97.6%–98.7%` hit rate across 3-turn agentic sessions.
3. Recommended compaction threshold: `~54K–56K` tokens (`82%–85%` of `65,536` slot window).
4. Ensure user-service boot ordering / `render` group access so lingering systemd startup does not race `/dev/dri/renderD128` seat ACLs after host reboot.

---

## 5. Immutable Promotion & Live Hermes Cutover

- **Immutable Release:** Promoted read-only `releases/rc7-vulkan-bonsai` (`dr-xr-xr-x`, 13 SHA-256 verified files) with freeze manifest [rc7_freeze.json](../rc7-handoff/profiles/rc7_freeze.json). RC4, RC5.1, and RC6 remain untouched on disk.
- **Live Cutover Verification (`hermes-inference-model.service`, `2×64K`, `--reasoning auto`, alias `bonsai-rc7`):**
  - `/health`: `{"status":"ok"}`
  - `/props`: `model_alias = "bonsai-rc7"`, `total_slots = 2`, `n_ctx = 65536`
  - Steady-state RX 9060 XT VRAM: **`11,515 / 16,304 MiB`** (`4,789 MiB` headroom)
  - Live Smoke 1 (`--reasoning auto`): valid separated `reasoning_content` + concise answer (`RC7 is online.`)
  - Live Smoke 2 (strict JSON schema `d=5`): **`100.92 tok/s`**, **`100%` draft acceptance (`25/25`, mean len `6.00`)**, exact schema match.
