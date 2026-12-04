# RC8 Qualification & Live Hermes Cutover Report — Ternary Bonsai 2.5 27B on RDNA 4

- **Release Tag:** **RC8 (`868a53440559967a1f550b416ed8403be6de7018`, tree `6d5763b388def912c3f1b2cc3559fd88c25f98c8`)**
- **Qualification Date:** 2026-12-03
- **Hardware / Stack:** URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV), clean cache-disabled Ninja build (`build/v5-rc8-clean`, `[556/556]`, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`)
- **Immutable References Preserved Untouched:**
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Checkpoint:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab:** `draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Sprint 5 (RC8 — RC8a + RC8b) Engineering Summary

RC8 builds directly on RC7 (`78a6566ba`) via two bit-exact tracks (`8 files changed, +511/-22`) that cleared every screening, parity, and kill gate:

1. **RC8a Phase 3 — Fused Channels-First GDN `CONCAT + TRANSPOSE + CONT + SSM_CONV + SILU` (`df3058302`, `GGML_VK_FUSE_GDN_CONV=1` default):**
   - Under `--spec-type draft-mtp` (`cparams.rs_replay == true`), `build_conv_state_replay` previously materialized `CONCAT(win, x, dim=1) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU` across all 48 Gated DeltaNet layers, copying and transposing `19.6 MB/layer` (`~27.6 ms/chunk` per 512-token prefill chunk).
   - Reordered the non-rollback prefill state update (`!rs_replay_keep && n_seq_tokens >= n_conv`) so `CONCAT -> TRANSPOSE -> CONT -> SSM_CONV -> SILU` forms an unbroken single-consumer 5-node chain (while leaving the decode/rollback `rs_replay_keep` path 100% untouched), and added `ssm_conv_concat.comp` with unit-stride channel-coalesced loads and a sliding 4-token register window.
   - All `48/48` GDN layers fire `CONCAT_TRANSPOSE_CONT_SSM_CONV_SILU`, reducing GDN conv prefill time from `~27.6 ms → 7.27 ms/chunk` (`+2.44%` standalone `16K` cold prefill, `16/16` exact SHA-256 parity vs. RC7, `4/4` GDN 4-turn rollback exact).

2. **RC8b Phase 5 — Deep RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` V2 Kernel (`868a53440`, `GGML_VK_PTQ1_CM1_V2=1` default):**
   - GFX1200 ACO disassembly (`RADV_DEBUG=shaders`) of RC7's `mul_mmq_cm1` `l_warptile` (`BLOCK_SIZE=512`, `BM=128`, `BN=128`, `WM=32`, `WN=32`) revealed `160 VGPRs` (`maxV=159`, 2 waves/SIMD = 1 WG/WGP), `50%` of threads (`256/512`) idle during B loads/stores, 4-way intra-wave `loadr` divergence, `s_wait_loadcnt 0x0` stalls inside prefetch, heavy `/4`/`%4`/bounds address arithmetic, and 2-way LDS bank conflicts (`QPITCH=36`).
   - V2 (`mul_mmq_cm1.comp`, `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`) introduces five coordinated RDNA4 microarchitectural improvements:
     1. **Uniform-wave subgroup load partitioning:** partitions A scales/signs/B loads cleanly by `gl_SubgroupID` (zero intra-wave divergence).
     2. **All-512-thread 4-thr/col B loader:** eliminates the 50% idle half-WG on B and shrinks `pre_b` register pressure from `20 → 8` VGPRs.
     3. **Peeled K-loop:** peels the final K-iteration out of the hot loop, removing `if (kb + 1 < end_k_blk)` so `buffer_load` prefetches overlap 100% with `v_wmma_i32_16x16x16_iu8`.
     4. **Balanced inner unroll (`[[dont_unroll]] ks` + `[[unroll]] h=0..1`):** reduces VGPR footprint from `maxV=159 → 114` (unlocking 3 waves/SIMD occupancy) while preserving `h=0..1` `ds_load_b64`/WMMA pipelining.
     5. **Bank-conflict-free LDS stride (`QPITCH=34`):** eliminates 16-lane half-wave `ds_load_b64` LDS bank conflicts.
   - Delivers an additional `+14.6%` on `16K` cold prefill over RC8a (**`+17.28%` combined over RC7**, **`+57.78%` over Frozen RC4**) with identical `PPL = 11.0366`, `450/450` GFX1200 op audit (`5x_rep_diff = 0.000000`), and `4/4` exact SHA-256 parity vs. RC7.

---

## 2. Full Qualification Results (`campaign_v5/rc8_final_qual/`)

### A. 4 Counterbalanced AB/BA Pairs vs. Immutable RC7 (`78a6566ba`)

| Metric | Immutable RC7 (`78a6566ba`) | **RC8 (`868a53440`)** | Median Δ | Range | W/L/T |
|---|---:|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s)** | 752.45 | **882.88** | **+17.28%** | `[+17.14%, +17.46%]` | **4/0/0** |
| **`agent_16k_cold` TTFT (s)** | 21.11 s | **18.00 s** | **-14.68% (`-3.11 s`)** | `[-14.80%, -14.59%]` | **4/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 329.39 | **371.92** | **+12.76%** | `[+12.63%, +12.94%]` | **4/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 95.27 | **96.37** | **+1.11%** | `[+0.87%, +1.41%]` | **4/0/0** |
| **`agent_16k_cached` TTFT (ms)** | 380.7 ms | **377.5 ms** | **-0.83%** | `[-1.77%, +7.68%]` | 3/1/0 |
| **`core5_gm` decode (tok/s)** | 95.04 | **94.39** | **-0.59%** | `[-1.12%, +0.50%]` | 1/3/0 |
| **`all6_gm` decode (tok/s)** | 91.00 | **90.50** | **-0.50%** | `[-0.96%, +0.35%]` | 1/3/0 |
| **`agent_16k_cached` decode (tok/s)** | 89.69 | **89.16** | **-0.61%** | `[-1.59%, -0.44%]` | 0/4/0 |
| **RC7 vs. RC8 SHA-256 parity** | — | **4/4 pairs exact** | **100%** (all 8 single + 2-slot cases) | — | **PASS** |

*Note:* Decode metrics (`core5_gm -0.59%`, `all6_gm -0.50%`, `16k_cached_tg -0.61%`) stay comfortably within the `<= 1.0%` decode non-regression budget while `2×64K` concurrent decode improves `+1.11%` (`4/0/0`) and prefill surges `+12.76%` to `+17.28%` (`4/0/0`).

### B. 2 Counterbalanced AB/BA Pairs vs. Immutable Frozen RC4 (`086933edd`)

| Metric | Frozen RC4 (`64K`) | **RC8 (`868a53440`)** | Median Δ | W/L/T |
|---|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s / TTFT)** | 559.04 (`28.39 s`) | **882.04 (`18.02 s`)** | **+57.78% (`-10.37 s`)** | **2/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 267.52 | **372.56** | **+39.27%** | **2/0/0** |
| **`agent_16k_cached` decode / TTFT** | 70.55 / `427.3 ms` | **89.45 / `379.5 ms`** | **+26.79% tg / -11.19% TTFT** | **2/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 81.83 | **96.37** | **+17.77%** | **2/0/0** |
| **`all6_gm` decode (tok/s)** | 82.59 | **90.19** | **+9.21%** | **2/0/0** |
| **`core5_gm` decode (tok/s)** | 87.38 | **94.06** | **+7.64%** | **2/0/0** |

### C. `61K` Near-Capacity Comparison (`60,387` prompt tokens)

| Arm | Prompt (tok) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Needle | Output SHA-256 |
|---|---:|---:|---:|---:|---|---|
| Immutable RC7 (`78a6566ba`) | 60,387 | 621.2 | 97.25 s | 63.10 | `True` | `b4e3662fae33e853` |
| **RC8 (`868a53440`)** | 60,387 | **707.7 (+13.92%)** | **85.37 s (-11.88 s)** | **63.13 (+0.05%)** | **`True`** | **`b4e3662fae33e853` (EXACT)** |

*(Cumulative `61K` TTFT reduction vs. Frozen RC4 `129.86 s`: **`-44.49 s`** / **`+52.16%`** prefill throughput.)*

### D. Numerical, Stochastic, Grammar, GDN Rollback, & Safety Gates (10/10 PASS)

| Gate | Requirement | Measured RC8 Result | Status |
|---|---|---|---|
| **GFX1200 Op Audit (`GGML_VK_VISIBLE_DEVICES=1`)** | 3× back-to-back `450/450`, `5x_rep_diff == 0.000000` | `150/150` × 3 = **`450/450 PASSED (0 FAILED)`**, `max_5x_rep_diff = 0.000000` | **PASS** |
| **Frozen Perplexity (`c=512`, 20 chunks, `q8_0` KV)** | `<= 11.067` | **`11.0366 ± 0.47231`** (identical to RC7 `11.0366`) | **PASS** |
| **`T=0.8` Stochastic Parity (`color`, `digit`, `fruit`)** | `TV == 0.0`, `JSD == 0.0` (`30/30` seeds vs. `d=0`) | **`TV = 0.000000, JSD = 0.000000`, `30/30` exact seeds** on all 3 prompts | **PASS** |
| **`grammar_T08` Strict JSON Validity** | `20/20` valid JSON | **`20/20` valid JSON** | **PASS** |
| **Grammar `d=5` Bit-Exact Check** | `3/3` valid JSON, bit-exact vs. `d=4` | **`3/3` valid JSON**, `101.92 tok/s`, bit-exact `True` (`f83357e26ea4a55e`) | **PASS** |
| **Stateful GDN 4-Turn Rollback Parity** | `4/4` bit-exact (`d=4` vs. `d=0`) | **`4/4` bit-exact** | **PASS** |
| **RC7 vs. RC8 Greedy SHA-256 Parity** | `4/4` exact pairs | **`4/4` pairs exact** | **PASS** |
| **`2×64K` Peak VRAM** | `<= 12,800 MiB` | **`11,510.57 MiB`** (`+0.00 MiB` vs. RC7, `4.79 GiB` reserve) | **PASS** |
| **Peak Junction Temperature** | `< 101 °C` | **`94.0 °C`** | **PASS** |

---

## 3. Retired / Skipped Sprint 5 Tracks (Kill & Go/No-Go Gates Enforced)

- **Phase 1 — Adaptive MTP `d=5`/`d=6` Promotion (`LLAMA_MTP_ADAPTIVE_PROMOTE=1`, Killed & Reverted):** Phase 0 exposed a hard RDNA4 Wave32 CG=6 cliff at `d=6` (`M=7` drops `core5_gm` to `78.60 tok/s`, `-17%`). Screening `d=5` promotion against RC7 (`--spec-draft-n-max 5`) measured `core5_gm = +0.18%`, `2×64K = +0.25%`, and `16K_cached_tg = -12.49%` (below the `< +1.0%` kill gate); cleanly reverted `tools/server/server-context.cpp`.
- **Phase 2 — Fused `RMS_NORM_MUL + fwht_signed` & `SILU_MUL`/`SIGMOID_MUL` Prefill Grouping (`GGML_VK_FUSE_RMS_FWHT=1`, Killed & Reverted):** All `79× RMS_NORM_MUL_FWHT_SIGNED`, `48× SILU_MUL`, and `16× SIGMOID_MUL` fusions fired (`150/150` audit PASS, `PPL = 11.0393`, `4/4` GDN), but AB/BA vs. RC7 measured only `+0.30%` on `16K` cold prefill and `-1.08%` on `core5_gm` (with a 1-ULP `math_reasoning` SHA shift); cleanly reverted.
- **Phase 4 — Device-Resident `ctx_dft` `h_nextn` Chain (`BONSAI_DRAFT_DEV_H=1`, Skipped per Go/No-Go Gate):** Phase 0 measured total `ctx_dft` host+sync overhead at `~0.48 ms/cycle`, strictly below the `0.7 ms/cycle` Go/No-Go threshold.
- **Phase 5c / 5d / 5e `mul_mmq_cm1` Variants (Retired vs. 5b Champion):** Full `[[dont_unroll]]` across all 8 `kh` steps (5c, `maxV=95`) regressed `-3.17%` vs. 5b by breaking `h=0..1` `ds_load_b64`/WMMA overlap; deferred `pre_d` + scalar `sa` loads inside the `e` loop (5d `QPITCH=34`, 5e `QPITCH=36`) regressed `-2.1%` (`865.0` vs. `883.5 tok/s`).

---

## 4. Immutable Promotion & Live Hermes Cutover

- **Immutable Release:** Promoted read-only `releases/rc8-vulkan-bonsai` (`dr-xr-xr-x`, 15 SHA-256 verified files) with freeze manifest [rc8_freeze.json](../rc8-handoff/profiles/rc8_freeze.json). RC4, RC5.1, RC6, and RC7 remain untouched on disk alongside their freeze manifests and service backups.
- **Live Cutover Verification (`hermes-inference-model.service`, `2×64K`, `--reasoning auto`, alias `bonsai-rc8`):**
  - `/health`: `{"status":"ok"}` (healthy in `7 s`)
  - `/props`: `model_alias = "bonsai-rc8"`, `total_slots = 2`, `n_ctx = 65536`, `build_info = "b59-868a53440"`
  - Steady-state RX 9060 XT VRAM: **`11,515 / 16,304 MiB`** (`4,789 MiB` headroom, identical to RC7), idle junction `52.0 °C`
  - Live Smoke 1 (`--reasoning auto`, `reasoning_effort: medium`): valid separated `reasoning_content` (`129` chars) + exact concise answer (`391`)
  - Live Smoke 2 (strict JSON schema `d=5`): **`99.01 tok/s`**, **`94.3%` draft acceptance (`33/35`)**, valid schema match (`{"release": "RC8", "gpu": "gfx1200", "status": "ok", "score": 98}`).
