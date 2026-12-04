# RC9 Qualification & Live Hermes Cutover Report — Ternary Bonsai 2.5 27B on RDNA 4

- **Release Tag:** **RC9 (`ced1860b5663dacf8cc9a1d52fea92f5255ff158`, tree `c24decc6d6b42c78b231ab1e2488fa99ad69a6fd`)**
- **Qualification Date:** 2026-12-04
- **Hardware / Stack:** URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV), clean cache-disabled Ninja build (`build/v6-rc9-clean`, `[556/556]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`)
- **Immutable References Preserved Untouched:**
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Checkpoint:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab:** `draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Sprint 6 (RC9 — RC9a Decode + RC9b Prefill) Engineering Summary

RC9 builds directly on RC8 (`868a53440`) via three coordinated tracks (`8 files changed, +780/-37`) that cleared every screening, parity, and kill gate and achieved an **undefeated `4/0/0` sweep vs. RC8 and `2/0/0` sweep vs. Frozen RC4 across all 8 decode, concurrent, and prefill metrics**:

1. **RC9a Phase 1 — Decode `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` Single-Pass `M=6..8` (`36155dc84`, `GGML_VK_PTQ1_MMVQ_Q8_128=1`, `GGML_VK_PTQ1_MMVQ_CG=8`, `LLAMA_MTP_PROMOTE_D5=1` defaults):**
   - `quantize_q8_1.comp` stores the exact `int32_t sum_i` of each 128-element `Q8_128` Hadamard block in the unused `block_q8_1_x4.ds[1]` dword (100% layout-compatible with `mul_mmq_cm1`, which reads only `ds[0].x`).
   - `mul_mat_vecq_ptq1_0.comp` migrates from `Q8_1` (`acc_hi`/`acc_lo`) to `Q8_128` with a single `acc[CG][NUM_ROWS]` accumulator (retaining 6 independent `int32` accumulators + 64-bit `ds` load on `M=1` to avoid `v_dot4` serial RAW stalls), slashing RDNA4 VGPR usage from `192/256/256 (+126 scratch spills)` down to `120/168/192 (0 spills)` across `M=4/6/8`.
   - Unlocks single-pass `CG=8` (`M <= 8`) on RDNA4: raises `adaptive_mtp_conc2_cap()` default `2 -> 3` (`2×64K d=3` = `M=8` in a single pass, `+7.03%` concurrent decode) and adds ultra-high-acceptance `d=4 -> d=5` promotion (`consec_full >= 6 && ema >= 0.97`, `M=6` single-pass).

2. **RC9b Phase 3 — Shared-`src1` Base-Tensor `Q8_128` Cache + Fused Direct `fwht_signed[_swiglu] -> Q8_128` (`e549000ec`, `GGML_VK_FUSE_FWHT_Q8_128=1` default, bit-exact):**
   - Tracks the underlying base tensor across `RESHAPE` views (`prealloc_y_last_base_tensor`, `prealloc_y_last_ne`) so sibling projections (`Q/K/V`, `gate/up`) reuse the already-quantized `Q8_128` buffer in `ctx->prealloc_y`.
   - Adds fused `fwht_signed[_swiglu] -> Q8_128` (`fwht.comp` `#ifdef FWHT_Q8_128` for `N=1024`, `BLOCK_SIZE=256`, `ROWS=1`), writing `Q8_128` directly into `ctx->prealloc_y` for single-consumer `PTQ1_0` projections and eliminating `~8.7 GB/chunk` of F32 VRAM round-trips and `~256` `quantize_q8_128_x4` dispatches (`+3.07%` `16K` cold prefill, `+2.26%` `61K`, `+0.93%` `core5_gm` standalone vs. Phase 1).

3. **RC9b Phase 4 — RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` V3 (`ced1860b5`, `GGML_VK_PTQ1_CM1_V3=1` default, bit-exact):**
   - Replaces the RC8 V2 epilogue's 16-way uncoalesced `68 KB`-strided `data_d` writes (and `MATMUL_ADD` reads) with a zero-extra-LDS, zero-workgroup-barrier per-warp LDS epilogue transpose reusing dead `buf_a_qs`/`buf_b_qs` with 33-stride bank-conflict-free padding.
   - Adds a targeted `BM=64, BN=128, BS=256` (`26.25 KB` LDS, 2 WGs/CU, `max_vgpr=121`, 0 spills) small-M tile for `MATMUL_ADD` shapes `m in (1024, 5120] && k <= 8192`.
   - Delivers an additional `+5.45%` on `16K` cold prefill and `+4.17%` on `61K` over Phase 3 (**`+8.51%` combined `16K` cold prefill over RC8**, **`+71.44%` over Frozen RC4**).

---

## 2. Full Qualification Results (`campaign_v6/rc9_final_qual/`)

### A. 4 Counterbalanced AB/BA Pairs vs. Immutable RC8 (`868a53440`) — Undefeated `4/0/0`

| Metric | Immutable RC8 (`868a53440`) | **RC9 (`ced1860b5`)** | Median Δ | Range | W/L/T |
|---|---:|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s)** | 883.01 | **958.58** | **+8.51%** | `[+8.45%, +8.71%]` | **4/0/0** |
| **`agent_16k_cold` TTFT (s)** | 18.00 s | **16.59 s** | **-7.81% (`-1.41 s`)** | `[-7.98%, -7.77%]` | **4/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 96.25 | **103.13** | **+7.03%** | `[+6.84%, +7.40%]` | **4/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 365.26 | **382.34** | **+5.28%** | `[+3.09%, +5.70%]` | **4/0/0** |
| **`agent_16k_cached` decode (tok/s)** | 88.97 | **91.91** | **+3.58%** | `[+2.95%, +5.03%]` | **4/0/0** |
| **`agent_16k_cached` TTFT (ms)** | 393.1 ms | **380.5 ms** | **-2.98%** | `[-7.79%, -1.01%]` | **4/0/0** |
| **`core5_gm` decode (tok/s)** | 94.55 | **97.15** | **+2.64%** | `[+1.30%, +3.72%]` | **4/0/0** |
| **`all6_gm` decode (tok/s)** | 90.55 | **92.93** | **+2.46%** | `[+1.54%, +3.48%]` | **4/0/0** |
| **Golden RC4 SHA-256 parity** | — | **4/4 pairs exact** | **100%** (all 8 single + 2-slot cases) | — | **PASS** |

*Note:* RC9 improves every single decode, concurrent, and prefill metric `4/0/0` simultaneously and restores exact golden RC4 SHA-256 parity on `math_reasoning` (`4ab1b3c3bc5e208d`) via exact `int32_t sum_i` `Q8_128` bias folding.

### B. 2 Counterbalanced AB/BA Pairs vs. Immutable Frozen RC4 (`086933edd`) — Undefeated `2/0/0`

| Metric | Frozen RC4 (`64K`) | **RC9 (`ced1860b5`)** | Median Δ | W/L/T |
|---|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s / TTFT)** | 558.73 (`28.41 s`) | **957.89 (`16.60 s`)** | **+71.44% (`-11.81 s`)** | **2/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 263.79 | **382.15** | **+44.87%** | **2/0/0** |
| **`agent_16k_cached` decode / TTFT** | 70.20 / `429.8 ms` | **91.42 / `382.4 ms`** | **+30.23% tg / -11.03% TTFT** | **2/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 81.80 | **103.19** | **+26.16%** | **2/0/0** |
| **`all6_gm` decode (tok/s)** | 82.34 | **93.36** | **+13.40%** | **2/0/0** |
| **`core5_gm` decode (tok/s)** | 87.08 | **97.69** | **+12.19%** | **2/0/0** |

### C. `61K` Near-Capacity Comparison (`60,387` prompt tokens)

| Arm | Prompt (tok) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Needle | Output SHA-256 |
|---|---:|---:|---:|---:|---|---|
| Immutable RC8 (`868a53440`) | 60,387 | 710.35 | 85.05 s | 62.88 | `True` | `b4e3662fae33e853` |
| **RC9 (`ced1860b5`)** | 60,387 | **756.73 (+6.53%)** | **79.84 s (-5.21 s)** | **64.32 (+2.29%)** | **`True`** | **`b4e3662fae33e853` (EXACT)** |

*(Cumulative `61K` TTFT reduction vs. Frozen RC4 `129.86 s`: **`-50.02 s`** / **`+62.70%`** prefill throughput — breaking under 80 seconds for a 60K cold prompt!)*

### D. Numerical, Stochastic, Grammar, GDN Rollback, & Safety Gates (10/10 PASS)

| Gate | Requirement | Measured RC9 Result | Status |
|---|---|---|---|
| **GFX1200 Op Audit (`GGML_VK_VISIBLE_DEVICES=1`)** | 3× back-to-back `450/450`, `5x_rep_diff == 0.000000` | `150/150` × 3 = **`450/450 PASSED (0 FAILED)`**, `max_5x_rep_diff = 0.000000` | **PASS** |
| **Frozen Perplexity (`c=512`, 20 chunks, `q8_0` KV)** | `<= 11.067` | **`11.0366 ± 0.47231`** (identical to RC8/RC7/RC6) | **PASS** |
| **`T=0.8` Stochastic Parity (`color`, `digit`, `fruit`)** | `TV == 0.0`, `JSD == 0.0` (`30/30` seeds vs. `d=0`) | **`TV = 0.000000, JSD = 0.000000`, `30/30` exact seeds** on all 3 prompts | **PASS** |
| **`grammar_T08` Strict JSON Validity** | `20/20` valid JSON | **`20/20` valid JSON** | **PASS** |
| **Grammar `d=5` Bit-Exact Check** | `3/3` valid JSON, bit-exact vs. `d=4` | **`3/3` valid JSON**, `d=4: 104.39 -> d=5: 107.03 tok/s`, bit-exact `True` (`f83357e26ea4a55e`) | **PASS** |
| **Stateful GDN 4-Turn Rollback Parity** | `4/4` bit-exact (`d=4` vs. `d=0`) | **`4/4` bit-exact** | **PASS** |
| **Golden RC4 Greedy SHA-256 Parity** | `4/4` exact pairs | **`4/4` pairs exact** (all 8 single + 2-slot cases) | **PASS** |
| **`2×64K` Peak VRAM** | `<= 12,800 MiB` | **`11,517.73 MiB`** (`+0.46 MiB` vs. RC8, `4.79 GiB` reserve) | **PASS** |
| **Peak Junction Temperature** | `< 101 °C` | **`96.0 °C`** | **PASS** |

---

## 3. Retired / Skipped Sprint 6 Tracks (Kill & Go/No-Go Gates Enforced)

- **Phase 1 `d=6` Promotion (Retired):** Single-pass `M=7` (`CG=7`) accelerated `d=6` microbenchmarks `+12.84%`, but full-suite `d=6` promotion added only `+0.5%` on `core5_gm`; retired in favor of `d=4 -> d=5` ultra-high-acceptance promotion (`LLAMA_MTP_PROMOTE_D5=1`).
- **Phase 2 — Confidence-Gated Mid-Cycle Draft Early-Exit (`LLAMA_MTP_CONF_EXIT=1`, Killed & Reverted):** Screened 3 variants (`d1_t50`, `d2_t55`, `d0_t55`) against Phase 1 (`=0`); all 3 regressed (`core5_gm -0.56% to -1.52%`, `math_reasoning -1.94% to -7.08%`, `2×64K -2.36% to -2.80%`) because Phase 1 lowered marginal verify+draft column cost to `~3.8 ms` vs. `~38 ms` fixed cycle cost. Cleanly reverted `common/speculative.h`, `common/speculative.cpp`, and `tools/server/server-context.cpp`.
- **Phase 4b — N-Major Tile Swizzle (Retired):** Swizzling `mul_mmq_cm1` workgroups to N-major thrashed the 5.14× fatter `B` activations in RX 9060 XT's 4 MB L2 (`-10%` TFLOPS on `m=10240`/`12288`); cleanly reverted before shipping Phase 4c's coalesced per-warp LDS epilogue transpose.
- **Phase 5 — Chunkwise Parallel WY-Form `GATED_DELTA_NET` Prefill (Skipped per Go/No-Go Gate):** Confirmed `GATED_DELTA_NET` prefill is already `22.8–23.05 ms/chunk` (`< 25 ms/chunk` Go/No-Go threshold; `3.15%` of `61K`) because chunkwise coopmat WY-form `gated_delta_net_cm.comp` (`C=16, V=64`, `96` WGs = 3.0 waves/CU) is already active on RDNA4.

---

## 4. Immutable Promotion & Live Hermes Cutover

- **Immutable Release:** Promoted read-only `releases/rc9-vulkan-bonsai` (`dr-xr-xr-x`, 15 SHA-256 verified files) with freeze manifest [rc9_freeze.json](../rc9-handoff/profiles/rc9_freeze.json). RC4, RC5.1, RC6, RC7, and RC8 remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc8.bak`, `config.yaml.rc8.bak`).
- **Live Cutover Verification (`hermes-inference-model.service`, `2×64K`, `--reasoning auto`, alias `bonsai-rc9`):**
  - `/health`: `{"status":"ok"}` (healthy in `26 s` on first-run RADV shader cache compile)
  - `/props`: `model_alias = "bonsai-rc9"`, `total_slots = 2`, `n_ctx = 65536`, `build_info = "b62-ced1860b5"`
  - Steady-state RX 9060 XT VRAM: **`11,515.3 / 16,304.0 MiB`** (`4,788.7 MiB` headroom, identical to RC8), idle junction `52.0 °C`
  - Live Smoke 1 (`--reasoning auto`, `reasoning_effort: medium`): separated `reasoning_content` (`188` chars) + exact concise answer (`437`), `55/68` draft tokens accepted (`80.9%`)
  - Live Smoke 2 (`enable_thinking: false`): exact concise answer (`Tokyo`), `reasoning_content: null`, `0.348 s` wall time
  - Live Smoke 3 (strict JSON schema): valid schema match (`{"release": "RC9", "gpu": "gfx1200", "status": "ok", "score": 99}`), `32/40` draft tokens accepted (`80.0%`), `0.778 s` warm wall time
  - All three Hermes user services (`hermes-inference-model.service`, `hermes-inference-ui.service`, `hermes-inference-dashboard.service`) verified `active`.
