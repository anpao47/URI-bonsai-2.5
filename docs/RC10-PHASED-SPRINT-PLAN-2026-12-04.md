# Sprint 7 (RC10) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC9 (`ced1860b5663dacf8cc9a1d52fea92f5255ff158`, tree `c24decc6d6b42c78b231ab1e2488fa99ad69a6fd`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-04
- **Immutable References (Never Modify):**
  - **RC9:** `releases/rc9-vulkan-bonsai` (`ced1860b5`, `config/rc9_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, `reasoning_effort: medium`, alias `bonsai-rc9`, render-node boot guard active, steady-state VRAM `11,515 / 16,304 MiB`)
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC9 Hardware Profiler Baseline (Why RC10a Skinny WMMA + RC10b Fused `gate+up` & `FLASH_ATTN_EXT`)

All RC10 targets come directly from measured RC9 `GGML_VK_PERF_LOGGER` and `llama-bench` profiles on URI (`RX 9060 XT 16 GiB`, `32 CUs`, `320 GB/s` GDDR6 peak / `~285 GB/s` practical, `32 MB` MALL/L3, `4 MB` L2, `~100+ TOPS` INT8 WMMA, `4,789 MiB` free VRAM headroom at `2×64K`):

### A. Decode & Speculative Verify (`M = 1..8` MMVQ Scaling — `97.15 tok/s` `core5_gm`, `103.13 tok/s` `2×64K`)

The entire model holds `5.79 GiB` (`6.22 GB`) of `PTQ1_0` ternary weights, setting a pure GDDR6 weight-read floor of `~22–25 ms` per pass regardless of `M <= 16`. Yet measured RC9 wall times still climb linearly with `M`:

| Batch `M` | RC9 Wall (ms) | Delta vs. `M=1` | Active Kernel & ACO ISA (`mul_mat_vecq_ptq1_0` `Q8_128`) | RC10a Opportunity |
|---|---:|---:|---|---|
| `M=1` | `31.1 ms` | `0.0 ms` | BW-bound (~80% GDDR6 BW), `6` independent `int32` accs | Keep on `Q8_128` MMVQ |
| `M=2` | `34.3 ms` | `+3.2 ms` | Near BW-bound | Keep on `Q8_128` MMVQ |
| `M=4` | `41.2 ms` | `+10.1 ms` | `544` scalar `v_dot4`, `120` VGPRs, `3,971` insns (`~5.3 TOPS`) | Skinny WMMA crossover test (`MIN_N=4` vs. `5`) |
| **`M=6` (`d=5`)** | **`49.9 ms`** | **`+18.8 ms`** | **`816` scalar `v_dot4`, `168` VGPRs, `5,270` insns (`~6.5 TOPS`)** | **RC10a Phase 1 (`BN=16` INT8 WMMA): target `~33–36 ms` (`-28% to -33%`)** |
| **`M=7` (`d=6`)** | **`55.4 ms`** | **`+24.3 ms`** | **`952` scalar `v_dot4`, `168` VGPRs, `5,925` insns** | **RC10a Phases 1 & 2: unlocks `d=6..7` & width-2 MTP branching** |
| **`M=8` (`2×64K d=3`)** | **`60.1 ms`** | **`+29.0 ms`** | **`1,088` scalar `v_dot4`, `192` VGPRs, `6,580` insns** | **RC10a Phases 1 & 2: target `~35–38 ms` (`-35% to -40%`), unlocks `2×64K d=4`** |

### B. 512-Token Prefill Chunk (`474.4 ms` / `1,071.75 tok/s` `pp512`; `958.6 tok/s` `16K`, `756.7 tok/s` / `79.84 s` `61K`)

| Operator Group | Dispatches | RC9 Time (`M=512`) | Share (`M=512` → `61K`) | Measured Throughput & RC10b Opportunity |
|---|---:|---:|---:|---|
| **`MUL_MAT ptq1_0 m=17408, k=5120` (FFN `gate` + `up`)** | **126** | **181.35 ms** | **38.2%** | **Anomaly: only `63.4 TFLOPS` vs. `76–77 TFLOPS` on every other big shape!** Each `17408 × 512` F32 output is `35.65 MB` (`> 32 MB` MALL), spilling `71.3 MB/layer` (`4.56 GB/chunk`) to GDDR6 and reloading `B` twice — **RC10b Phase 3 primary target** |
| **`GLU_MUL_RESHAPE_MUL_MAT` (`fwht_signed_swiglu → Q8_128`)** | **64** | **16.13 ms** | **3.4%** | DRAM-bound reading `4.56 GB/chunk` of `gate` + `up` F32 outputs — **eliminated/halved by RC10b Phase 3 fused `gate+up+SwiGLU`** |
| **Other `MUL_MAT ptq1_0` (`CM1 V3 + CM1_ADD`)** | 274 | **180.05 ms** | 38.0% | Already `69.5–77.0 TFLOPS` (`m=6144`: `77.0`, `m=12288`: `77.0`, `m=5120 k=17408`: `76.1`, `m=10240`: `73.4`) |
| **`FLASH_ATTN_EXT` (`D=256`, GQA `6:1`, `q8_0` KV)** | **16** | **3.64 ms → ~23.4 s (`61K`)** | **0.8% → ~29.3%** | Only **`28.3 TFLOPS`** at `M=512`; drives `~23.4 s` of `61K` TTFT AND the `97.1 → 64.3 tok/s` decode slowdown at `61K` — **RC10b Phase 4 target** + **Phase 0 `-ub 1024` test** |
| **`GATED_DELTA_NET`** | 48 | 23.20 ms | `4.9% → 3.15%` | Already uses chunkwise coopmat `gated_delta_net_cm.comp` (`C=16, V=64`, `96` WGs); low remaining headroom |
| **`RMS_NORM_MUL` + `RMS_NORM` + `MUL_RESHAPE_MUL_MAT` + `SILU_MUL` + `SCALE`** | 636 | 28.80 ms | `6.1%` | Bandwidth-bound elementwise ops (mostly fused already) |
| **`MUL_MAT f32 m=48, n=512, k=5120` (GDN `alpha`/`beta`)** | **96** | **6.60 ms** | **1.4%** | **Only `3.66 TFLOPS`!** Tiny-M (`48` rows) under-fills standard F32 MM tile; fusing `alpha`+`beta` (`m=96`) or adding small-M F32 tile is a clean **RC10b Phase 3b** side win |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build happens strictly inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, new branch `exp/v7-rc10` branched cleanly from immutable RC9 `ced1860b5`). Every CMake configure MUST explicitly pass `-DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc` (never distro `/bin/glslc`) and verify zero shader warnings. Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v7-rc10-clean`, `-DGGML_CCACHE=OFF`) transferred via `scp` with SHA-256 verification.
2. **GPU Maintenance Windows on URI:** Before any URI GPU benchmark or op-audit:
   - Stop `hermes-inference-model.service`, wait 2 s, confirm `card1` VRAM `< 500 MiB`.
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service` and verifies `http://127.0.0.1:18180/health` returns `{"status":"ok"}`.
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `tools_audit/test_ptq1_op_audit`.
3. **Thermal & Memory Ceiling:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB` (`>= 3.5 GiB` reserve on 16 GiB card).
4. **One Clean Variable Per Screening Step:** Screen each phase independently behind an explicit default-ON environment toggle against immutable RC9 (`releases/rc9-vulkan-bonsai`) or the prior passing phase using counterbalanced AB/BA pairs. Enforce kill gates immediately — never stack unverified changes.
5. **No Quality Regression (Strict 10/10 Parity Standard):**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (`3× = 450/450` for final qualification).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC9 baseline `11.0366 ± 0.4723`; target `<= 11.05`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on `color_word`, `digit_pick`, `fruit_pick`; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN 4-turn rollback parity, `3/3` bit-exact `grammar_d5`, `4/4` exact greedy SHA-256 pairs vs. RC9/golden RC4 (all 8 single + 2-slot cases; if an FP32 reduction order shift changes a 1-ULP tie-break on `math_reasoning`, require `PPL <= 11.04`, `TV=0/JSD=0`, `4/4` GDN, and exact `61K` `needle = True`), and `61K` near-capacity needle `True` (target exact SHA-256 `b4e3662fae33e853`).
   - Non-regression budget on orthogonal metrics: `<= 0.5%` decode dip on prefill-only phases, `<= 0.5%` prefill dip on decode-only phases.
6. **Immutable Releases & GitHub Sanitization:** Never modify `releases/rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, or `rc9`. Never commit model weights, compiled binaries, private logs, credentials, local home-directory paths, Tailscale URLs, or live Hermes configs.

---

## 3. Phased Execution Roadmap — RC10a (Phases 0–2) + RC10b (Phases 3–5) + Qualification (Phase 6)

### Phase 0 — Pre-Sprint Hygiene, Zero-Code `-ub 1024` Screen, & Targeted RC10 Micro-Profiling
- **Objective:** Branch `exp/v7-rc10` cleanly from RC9 (`ced1860b5`) and measure the four exact baselines needed to size Phases 1–5 without guesswork.
- **Tasks:**
  1. In `neon-bonsai-lab`, create branch `exp/v7-rc10` at `ced1860b5` (`git checkout -b exp/v7-rc10 ced1860b5`).
  2. **Zero-code `-ub 1024` vs. `-ub 512` screen on URI (immutable RC9):** Run 1 AB/BA pair comparing `-b 2048 -ub 1024` vs. `-b 2048 -ub 512` on `16K` cold, `61K` near-capacity, `core5_gm`, `2×64K`, and peak VRAM/junction. Record exact prefill delta and VRAM delta (remember `2×64K` currently has `4,789 MiB` free VRAM).
  3. **Decode `M = 1, 2, 4, 5, 6, 7, 8, 10, 12, 16` profile on URI (RC9):** Measure wall ms and per-shape `PTQ1_0` timings across `M=1..8` (`mul_mat_vecq_ptq1_0` `Q8_128`) and `M=9..16` (current `mul_mmq_cm1` fallback), establishing the exact crossover point where WMMA beats scalar `v_dot4`.
  4. **Prefill `m=17408` (`gate`/`up`) & `m=48` (`alpha`/`beta`) diagnosis:** Verify `GGML_VK_PERF_LOGGER=1` counters on `m=17408` (`gate` vs. `up` vs. `GLU_MUL_RESHAPE_MUL_MAT`) and `m=48` F32 pipeline name + occupancy.
  5. **`FLASH_ATTN_EXT` (`D=256`, GQA `6:1`, `q8_0` KV) ACO ISA & tile profile on URI (RC9):** Capture `RADV_DEBUG=shaders` + `GGML_VK_PERF_LOGGER=1` for `FLASH_ATTN_EXT` during both prefill (`M=512`, `61K`) and long-context decode (`kv=16K`, `kv=61K`), recording active path (`FA_COOPMAT1` vs. `FA_SCALAR` / `flash_attn_decode_phase_1`), `Br`/`Bc`, VGPR count, scratch spills, and wave occupancy.
- **Exit Gate:** `exp/v7-rc10` clean; `campaign_v7/phase0_profile/phase0_report.json` saved with all 4 baselines.

---

### Phase 1 (RC10a Track 1 — Primary Decode Breakthrough): Skinny-Batch RDNA4 INT8 WMMA (`BN=16`) `mul_mmq_cm1` for `M = 4..16`
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` (add `#ifdef PTQ1_SKINNY_N` / `BN=16` specialization)
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
  - `ggml/src/ggml-vulkan/ggml-vulkan-types.h` (skinny pipeline handles: regular + `MATMUL_ADD`)
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (route `PTQ1_0` `ne11 >= MIN_N && ne11 <= 16` away from `mul_mat_vecq_ptq1_0` to skinny `mul_mmq_cm1` `Q8_128` with padded `N=16` in `ctx->prealloc_y`)
- **Env Toggles:**
  - `GGML_VK_PTQ1_CM1_SKINNY=1` (default ON; `=0` falls back to exact RC9 `Q8_128` MMVQ)
  - `GGML_VK_PTQ1_CM1_SKINNY_MIN_N` (default tuned from Phase 0/1a sweep, expected `4` or `5`)
- **Mechanism:**
  - **Sub-step 1a (Dedicated `BN=16` skinny `mul_mmq_cm1` kernel):**
    - Uses `BN=16, WN=16` (1 N-tile of `16` columns matching RDNA4's `16×16×16` `v_wmma_i32_16x16x16_iu8`), `BM=64` (or `BM=128`), `BS=128` or `256` (`4–8` Wave32 warps/WG).
    - Because `BN=16` is `8×` narrower than prefill's `BN=128`, LDS usage for `buf_b_qs` drops `8×` (`< 2 KB`), keeping total LDS small (`~10–14 KB/WG`, unlocking high CU occupancy and 0 VGPR spills!).
    - Each `PTQ1_0` ternary weight block is loaded and unpacked **once** into LDS/VGPRs and multiplied against all `<= 16` columns (with zero-padded columns `n >= ne11` via `padded_n = 16` in `quantize_q8_128_x4` / `fwht_q8_128`, or bounds-predicated B loads — ensuring zero NaN/garbage bleed into active columns and exact `int32` WMMA accumulation!).
    - Supports both standalone `MUL_MAT` and fused `MUL_MAT_ADD` (`CM1_ADD`) so all `63×` residual projections (`m=5120, k=17408` and `m=5120, k=6144`) stay fused!
    - Screen `BM=64, BS=128` vs. `BM=64, BS=256` vs. `BM=128, BS=256` and `split_k` (for small `m=5120`/`6144` if needed to saturate all 32 CUs) on `M=4, 5, 6, 7, 8, 10, 12, 16`.
  - **Sub-step 1b (Verify `M=1..3` untouched + `quantize_q8_128_x4` / `fwht_q8_128` zero-padding safety):**
    - Keep `M=1..3` on RC9's `Q8_128` MMVQ (so `M=1` / `M=2` cannot regress).
    - Verify `tools_audit/test_ptq1_op_audit` (`GGML_VK_VISIBLE_DEVICES=1`) covers `n=4, 5, 6, 7, 8, 10, 12, 16` with `max_diff` identical to `Q8_128` CM1 (`5x_rep_diff == 0.000000`).
- **Expected Gain:** **`M=6` `49.9 → ~33–36 ms`**, **`M=8` `60.1 → ~35–38 ms`** → **`+10% to +20%` `core5_gm` decode (`97.15 → ~107–116 tok/s`)** and **`+18% to +30%` `2×64K` concurrent decode (`103.13 → ~122–134 tok/s`)**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.5%` counterbalanced AB/BA win on `core5_gm` OR `>= +6.0%` on `2×64K` (with `<= 0.5%` prefill delta), `150/150` GFX1200 op-audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `TV=0.0/JSD=0.0` (`30/30`), `20/20` grammar, `4/4` GDN rollback, `61K` `needle = True`, VRAM `<= 12,800 MiB`, junction `< 101 °C`.
  - **Kill:** `< +3.0%` on both `core5_gm` and `2×64K`, or `PPL > 11.05`, or any audit/GDN/stochastic failure → revert cleanly.

---

### Phase 2 (RC10a Track 2 — Conditional Speculative Policy Unlock): Deeper Adaptive MTP (`2×64K d=4`, `1×64K d=6..7`) & Optional Width-2 Branching
- **Go / No-Go Check:** Run ONLY if Phase 1 flattens the `M=6..12` verify curve (`M=8 <= 42 ms` and `M=10 <= 46 ms`).
- **Target Files:** `tools/server/server-context.cpp`, `common/speculative.cpp`
- **Env Toggles:**
  - `LLAMA_MTP_CONC2_CAP` (test raising default `3 → 4` for `2×64K`: `2 × (4+1) = M=10` in a single `BN=16` WMMA pass!)
  - `LLAMA_MTP_PROMOTE_D6=1` (test promoting ultra-high-acceptance `1×64K` prompts from `d=5 → d=6/7`, `M=7..8` in a single `BN=16` WMMA pass!)
  - `LLAMA_MTP_BRANCH2=1` (optional Sub-step 2b: single-level top-2 branching at the first low-confidence step `p_top1 < 0.70`, verifying both branches in the same `BN=16` WMMA pass via causal tree mask — strictly lossless greedy & `TV=0/JSD=0` stochastic; keep disabled if GDN rollback state complexity outweighs gain!).
- **Expected Gain:** **`+3% to +8%` on `2×64K`** and **`+2% to +5%` on high-acceptance `1×64K`** (plus `+2% to +5%` on `math_reasoning` if Sub-step 2b branching clears GDN rollback cleanly).
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.5%` AB/BA win on `core5_gm` OR `>= +2.5%` on `2×64K` (with `<= 0.5%` dip on any single prompt), `100%` SHA-256 parity vs. Phase 1, `TV=0.0/JSD=0.0` (`30/30`), `4/4` GDN rollback.
  - **Kill:** `< +1.2%` `core5_gm` AND `< +2.0%` `2×64K`, or any GDN/SHA/TV regression → revert cleanly.

---

### Phase 3 (RC10b Track 3 — Primary Prefill Breakthrough): Fused `gate + up + SwiGLU` `PTQ1_0` (`m=17408`) + Small-M F32 GDN `alpha`/`beta` Fix
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` (add `#ifdef PTQ1_GATE_UP_SWIGLU` fused dual-weight epilogue)
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
  - `ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (graph fusion pattern matching `GLU(SWIGLU, MUL_MAT(W_gate, X), MUL_MAT(W_up, X))` and dispatching single `mul_mmq_cm1_gate_up_swiglu` + preserving downstream `fwht_signed -> Q8_128` direct output!)
  - `src/models/qwen35.cpp` or `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (Sub-step 3b: small-M F32 fix for `m=48` GDN `alpha`/`beta`)
- **Env Toggles:**
  - `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU=1` (default ON; `=0` reverts cleanly to separate `gate`, `up`, and `fwht_signed_swiglu`)
  - `GGML_VK_FUSE_ALPHA_BETA=1` (Sub-step 3b toggle)
- **Mechanism:**
  - **Sub-step 3a (`mul_mmq_cm1` fused `gate + up + SwiGLU` for `m=17408, k=5120`):**
    - Targets the **`197.5 ms` (`41.6%` of `M=512` prefill)** spent in `126× m=17408` `gate`/`up` (`63.4 TFLOPS` MALL spill) + `64× GLU_MUL_RESHAPE_MUL_MAT` (`16.1 ms`).
    - Each workgroup owns a `(BM, BN)` output tile (e.g., `BM=64, BN=128` or `BM=128, BN=64`, tuned to keep dual accumulators `acc_gate` + `acc_up` below `<= 128` VGPRs with `0` spills and `>= 2` waves/SIMD!).
    - Inside the K-loop, loads `B` (`X` `Q8_128`) into `buf_b_qs` **once**, then streams `W_gate` tile → `acc_gate` and `W_up` tile → `acc_up` against the **same** LDS `buf_b_qs` (halving `B` bandwidth and `B` LDS loads!).
    - At the epilogue (using RC9's zero-extra-LDS per-warp LDS transpose!), computes `d = silu(gate) * up` in FP32 registers and writes **one** `17408 × N` tensor (saving `~4.56 GB/chunk` of F32 write+read VRAM traffic, keeping output below MALL thrash, and letting downstream `fwht_signed -> Q8_128` read `1` tensor instead of `2`!).
    - **Check:** Verify `ggml_vk_fwht_q8_128_target` still fuses the immediately following `MUL_RESHAPE_MUL_MAT` (`fwht_signed -> Q8_128`) directly into `ffn_down`'s `ctx->prealloc_y`!
  - **Sub-step 3b (Small-M F32 GDN `alpha`/`beta`, `m=48, n=512, k=5120`, `6.60 ms` at `3.66 TFLOPS`):**
    - Check why `m=48` hits `3.66 TFLOPS` in Phase 0: either pack/batch `ssm_beta` + `ssm_alpha` or add a tuned `BM=32/64` F32 coopmat1/small-M pipeline for `ne01 <= 64 && ne11 >= 256` (recovering `~4–5 ms/chunk` = `+1.0%` free prefill).
- **Expected Gain:** **`+6% to +11%` `16K` cold prefill** (`958.6 → ~1,015–1,065+ tok/s`, **breaking `1,000 tok/s`!**), **`+4% to +7%` `61K` prefill** (`79.8 s → ~74.5–76.5 s`), bit-exact / `PPL <= 11.04`.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.5%` AB/BA `16K` cold prefill win over Phase 1/2, `<= 0.5%` decode regression, `150/150` GFX1200 op-audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `4/4` GDN rollback, `61K` `needle = True`.
  - **Kill:** `< +2.0%` `16K` cold prefill gain, any audit failure, or `PPL > 11.05` → revert cleanly.

---

### Phase 4 (RC10b Track 4 — Long-Context `61K` Prefill & Cached Decode): RDNA4 `FLASH_ATTN_EXT` (`D=256`, `GQA=6:1`, `q8_0` KV) Tuning
- **Go / No-Go Check:** Grounded directly in Phase 0's `FLASH_ATTN_EXT` ACO ISA audit (`~23.4 s` / `29.3%` of `61K` TTFT, `28.3 TFLOPS` at `M=512`, and `~33 tok/s` decode drop at `61K`). Run ONLY if Phase 0 identifies concrete RDNA4 occupancy/spill/tile or split-K headroom.
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp`, `flash_attn_cm1_flip.comp`, `flash_attn_dequant.glsl`, and/or `flash_attn_decode_phase_1.comp`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`FA_COOPMAT1` `Br`/`Bc`/subgroup-size selection and decode split-K heuristic for `D=256`, `q8_0` KV on RDNA4)
- **Env Toggle:** `GGML_VK_FA_RDNA4_D256=1` (default ON; `=0` reverts cleanly to RC9 FA selection)
- **Mechanism:**
  - **Sub-step 4a (Prefill `D=256, q8_0` KV):** Audit `FA_COOPMAT1` (`flash_attn_cm1.comp` / `flip`) `Br`/`Bc` and `subgroup_size` (Wave32 vs. Wave64) on `gfx1200`. Eliminate VGPR spills / improve wave occupancy and vectorize `q8_0` K/V dequant loads into LDS so `FLASH_ATTN_EXT` prefill climbs from `28.3 TFLOPS` toward `40–50+ TFLOPS`.
  - **Sub-step 4b (Decode `D=256, q8_0` KV at `16K–61K`):** Audit `flash_attn_decode_phase_1.comp` split-K grid size for `24Q / 4KV` (`GQA=6:1`) across 32 CUs: ensure `kv >= 4K` launches enough split-K workgroups to saturate RX 9060 XT's `320 GB/s` DRAM bandwidth with coalesced `q8_0` KV reads.
- **Expected Gain:** **`-4 to -9 s` on `61K` TTFT** (`79.8 s → ~68–73 s` combined with Phase 3) and **`+5% to +12%` on `16K` / `61K` cached decode**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.0%` on `61K` TTFT OR `>= +2.0%` on `16K/61K` cached decode (with `<= 0.5%` short-context regression), `150/150` GFX1200 audit PASS, `PPL <= 11.05`, `61K` `needle = True` (target exact SHA `b4e3662fae33e853`), `4/4` GDN rollback.
  - **Kill:** `< +1.5%` on both `61K` TTFT and long-context cached decode, or any needle/PPL/audit failure → revert cleanly.

---

### Phase 5 (Conditional Serving Profile Tune): `-ub 1024` Validation on RC10
- **Go / No-Go Check:** Run ONLY if Phase 0's `-ub 1024` screen showed a clear net win (`>= +2%` on `16K`/`61K` prefill with `2×64K` peak VRAM `<= 12,800 MiB` and zero cached-TTFT regression).
- **Tasks:** Counterbalanced 2-pair AB/BA on the final RC10 binary comparing `-ub 1024` vs. `-ub 512` across `16K` cold, `61K`, `16K` cached TTFT, `core5_gm`, `2×64K`, and steady-state `2×64K` VRAM before deciding whether live Hermes adopts `-ub 1024` or stays on `-ub 512`.

---

### Phase 6 — Final Clean Build, Full RC10 Qualification, Immutable Promotion, Live Cutover, & SSH GitHub Publish
1. **Clean Commit & Build (`neon-bonsai-lab`):**
   - Commit clean RC10 state on `exp/v7-rc10` (`-c user.name="Bonsai Lab" -c user.email="neonlab@bonsai.local"`).
   - Export incremental patch `07-rc9-to-rc10-<short>.patch` (`ced1860b5..HEAD`) and cumulative patch `rc4-to-rc10-<short>.patch` (`086933edd..HEAD`).
   - Run a **fresh, cache-disabled Ninja build** in `~/workspace/bonsai-optimization/build/v7-rc10-clean` (`-DGGML_CCACHE=OFF -DGGML_VULKAN=ON -DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc`), verifying zero shader warnings.
   - Package & transfer via `scp` with SHA-256 verification to URI `campaign_v7/staging/v7-rc10-final-<short>`.
2. **Full Qualification Suite on URI (`campaign_v7/qualify_rc10.py`, inside `trap restore_hermes EXIT`):**
   - **3× back-to-back `tools_audit/test_ptq1_op_audit`** (`GGML_VK_VISIBLE_DEVICES=1`): `450/450 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000`.
   - **4 counterbalanced AB/BA pairs vs. Immutable RC9 (`ced1860b5`)** + **2 counterbalanced AB/BA pairs vs. Immutable Frozen RC4 (`086933edd`)**.
   - **`61K` near-capacity (`60,387` tok)** vs. RC9 (`needle = True`, target SHA-256 `b4e3662fae33e853`).
   - **`T=0.8` stochastic parity** (`TV = 0.0 / JSD = 0.0`, `30/30` exact seeds on `color_word`, `digit_pick`, `fruit_pick`; `20/20` valid JSON on `grammar_T08`).
   - **`grammar_d5` bit-exact check** (`3/3` valid JSON, bit-exact vs. `d=4`) & **stateful GDN 4-turn rollback parity** (`4/4` exact).
   - **Frozen perplexity (`c=512`, 20 chunks, `q8_0` KV):** `<= 11.067`.
   - **Telemetry:** `2×64K` peak VRAM `<= 12,800 MiB`, peak junction `< 101 °C`.
3. **Immutable Promotion on URI:**
   - Promote read-only `releases/rc10-vulkan-bonsai` (`chmod -R a-w`) + `config/rc10_freeze.json` (`0444`).
   - Confirm `releases/rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, and `rc9` remain untouched.
4. **Live Hermes Cutover (`bonsai-rc10`):**
   - Back up `~/.local/share/hermes-inference-ui/run-model` → `run-model.rc9.bak` and `~/.local/share/hermes-inference-ui/profile/config.yaml` → `config.yaml.rc9.bak`.
   - Update URI case in `run-model` to `releases/rc10-vulkan-bonsai`, `bonsai-rc10`, `config/rc10_freeze.json`, `<short_commit>` (preserving render-node boot guard, `Restart=on-failure`, `--reasoning auto`, `reasoning_effort: medium`, and all RC9 flags, plus `-ub 1024` only if Phase 5 cleared).
   - Update `profile/config.yaml` `default: bonsai-rc9` → `default: bonsai-rc10`.
   - Restart `hermes-inference-model.service`, confirm `/health`, `/props`, VRAM (`<= 12,800 MiB`), `--reasoning auto`, `enable_thinking: false`, and strict JSON schema smoke tests.
5. **Sanitized GitHub Release (`anpao47/URI-bonsai-2.5` `main` via direct SSH):**
   - Add `rc10-handoff/` (`README.md`, `patches/07-rc9-to-rc10-<short>.patch`, `patches/rc4-to-rc10-<short>.patch`, `profiles/rc10_profiles.env`, `profiles/rc10_freeze.json`, `MANIFEST.sha256`), `docs/RC10-QUALIFICATION-2026-12-XX.md`, and update `README.md` & `docs/HANDOFF.md`.
   - Run mandatory sanitization scan (zero local home paths, zero Tailscale/private IPs, zero credentials/hashes, zero binaries) and push via `git push origin main`.

---

## 4. Target Milestone Summary (If RC10a + RC10b Clear)

| Metric | Frozen RC4 | RC8 | **RC9 (`ced1860b5`)** | **RC10 Target** |
|---|---:|---:|---:|---:|
| `core5_gm` decode (tok/s) | 87.1 | 94.6 | **97.15** | **`~108–120 tok/s`** |
| `2×64K` concurrent decode (tok/s) | 81.8 | 96.3 | **103.13** | **`~122–140 tok/s`** |
| `agent_16k_cold` prefill (tok/s / TTFT) | 558.7 (`28.4 s`) | 883.0 (`18.0 s`) | **958.6 (`16.59 s`)** | **`~1,020–1,080 tok/s` (`~14.8–15.6 s`)** |
| `61K` near-capacity prefill (tok/s / TTFT) | 465.1 (`129.9 s`) | 710.4 (`85.1 s`) | **756.7 (`79.84 s`)** | **`~820–880 tok/s` (`~68–74 s`)** |
| `16K` cached decode (`tg`) | 70.2 | 89.0 | **91.91** | **`~100–110 tok/s`** |
| `2×64K` steady-state VRAM | 11.40 GiB | 11.51 GiB | **11.52 GiB** | **`<= 12.0 GiB`** (`<= 12,800 MiB` ceiling) |
| Perplexity (`c=512`, 20 chunks) | 11.0670 | 11.0366 | **11.0366** | **`<= 11.05` (target `11.0366`)** |
