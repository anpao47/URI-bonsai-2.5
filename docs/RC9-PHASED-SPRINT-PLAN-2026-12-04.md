# Sprint 6 (RC9) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC8 (`868a53440559967a1f550b416ed8403be6de7018`, tree `6d5763b388def912c3f1b2cc3559fd88c25f98c8`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-04
- **Immutable References (Never Modify):**
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, `reasoning_effort: medium`, alias `bonsai-rc8`, render-node boot guard active, steady-state VRAM `11,515 / 16,304 MiB`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC8 Hardware Profiler Baseline (Why RC9a Decode + RC9b Prefill)

All RC9 targets come directly from measured RC8 `GGML_VK_PERF_LOGGER` profiles on URI (`RX 9060 XT 16 GiB`, `~293.6 GB/s` sustained DRAM BW, `~200 TOPS` INT8 WMMA peak, `4,789 MiB` free VRAM headroom at `2×64K`):

### A. 512-Token Prefill Chunk (`655.80 ms` perf-instrumented / `~579 ms` wall; `882.9 tok/s` `16K`, `707.7 tok/s` / `85.37 s` `61K`)

| Operator Group | Dispatches | Measured Time | Share (short) | Hardware Regime & RC9 Opportunity |
|---|---:|---:|---:|---|
| **`MUL_MAT ptq1_0` (`Q8_128 V2 + CM1_ADD`)** | 400 | **535.02 ms** | **81.6%** | `40.6–48.2 TFLOPS` (`m=5120, k=6144` lags at `40.6 TFLOPS` vs. `48.2 TFLOPS` on `m=17408`; includes `quantize_q8_128_x4` overhead + base-3 unpack VALU + 2 barriers/K-iter — **RC9b Phases 3 & 4**) |
| **`GATED_DELTA_NET`** | 48 | **30.54 ms** | **4.7%** | Sequential 512-token loop (`~3.7 s` at `61K`) — **RC9b Phase 5 target** (WY chunkwise parallel) |
| **`GLU_MUL_RESHAPE_MUL_MAT` + `MUL_RESHAPE_MUL_MAT`** | 64 + 192 | **20.85 + 6.60 ms** | **4.2%** | Writes F32 rotated `N=128` blocks (`512 B/block`) immediately re-read by `quantize_q8_128_x4` — **RC9b Phase 3 target** (direct `FWHT → Q8_128`, `132 B/block`) |
| **`RMS_NORM_MUL` + `RMS_NORM`** | 209 + 96 | **17.21 ms** | `2.6%` | Bandwidth-bound (`RMS_NORM_MUL + fwht_signed` fusion retired in Sprint 5 Phase 2) |
| **`CONCAT_TRANSPOSE_CONT_SSM_CONV_SILU`** | 48 | **7.16 ms** | `1.1%` | Already fused in RC8 Phase 3 (down from `~27.6 ms`) |
| **`CONT` (remaining)** | 64 | **6.74 ms** | `1.0%` | Non-GDN-conv contiguous copies |
| **`FLASH_ATTN_EXT` (`D=256`, `kvsep`, `q8_0`)** | 16 | **6.03 ms → ~18–22 s (61K)** | `0.9% → ~25%` | Quadratic at `61K`; profile in Phase 0 |
| **`MUL_MAT f32 m=48 n=512 k=5120`** | 96 | **5.81 ms** | `0.9%` | Tiny-M GDN `alpha`/`beta` (`4.16 TFLOPS`) |

### B. Target Speculative Verify (`M=6` ~`42–45 ms` GPU) + Draft Loop (`~94.4 tok/s` `core5_gm`, `96.4 tok/s` `2×64K`)

| Component | Current RC8 Behavior | Hardware Regime & RC9 Opportunity |
|---|---|---|
| **`mul_mat_vecq_ptq1_0.comp` (`M=2..8`)** | Still uses 4-subblock **`block_q8_1_x4`** (`36` dwords/block, `dsraw[jj]` = 24 VGPRs, 3 separate FP32 scale-fold branches per block, dual `accA`/`accB`), capped at **`CG=6`** (`M <= 6` single-pass). `M=1` is ~BW-bound (`~22 ms`), but `M=6` becomes **ALU/VGPR-bound (`~38–40 ms` vs. `~20 ms` GDDR6 BW floor)** and `M=7` (`d=6`) cliffs `-17%`. | **RC9a Phase 1:** Migrate decode MMVQ to **`Q8_128`** (`33` dwords, 1 `f16x2` `ds`/col, single `acc[jj][n]`, single FP32 fold at `t=4` → **3–4× less scaling ALU, 30+ VGPRs freed**) and test **`CG=8`** single-pass (`M <= 8`), unlocking **`2×64K` `d=3` per slot** (`2×(3+1)=8`) and **`1×64K` `d=6`** without the CG=6 cliff! |
| **`ctx_dft` Adaptive MTP controller** | `LLAMA_MTP_ADAPTIVE=1` adjusts `d` only *between* verify cycles via historical EMA; wastes draft steps and verify columns on low-confidence tokens (`math_reasoning`, hard `code_python`). | **RC9a Phase 2 (Zero Kernel Risk):** Mid-cycle probability-gated early-exit (`LLAMA_MTP_CONF_EXIT=1`) using already-computed `ctx_dft` top-k probabilities (`p_top1 < tau`). 100% bit-exact greedy & `TV=0 / JSD=0` stochastic. |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build happens strictly inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, new branch `exp/v6-rc9` branched cleanly from RC8 `868a53440`). Every CMake configure MUST explicitly pass `-DVulkan_GLSLC_EXECUTABLE=/home/neonlab/workspace/bonsai-optimization/tools/vulkan-sdk/x86_64/bin/glslc` (never distro `/bin/glslc`) and verify zero extension warnings. Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v6-rc9-clean`, `-DGGML_CCACHE=OFF`) transferred via `scp` with SHA-256 verification.
2. **GPU Maintenance Windows on URI:** Before any URI GPU benchmark or op-audit:
   - Stop `hermes-inference-model.service`, wait 2 s, confirm `card1` VRAM `< 500 MiB`.
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service` and verifies `http://127.0.0.1:18180/health` returns `{"status":"ok"}`.
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `test_ptq1_op_audit`.
3. **Thermal & Memory Ceiling:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB` (`>= 3.5 GiB` reserve on 16 GiB card).
4. **One Clean Variable Per Screening Step:** Screen each phase independently behind an explicit default-ON environment toggle against immutable RC8 (`releases/rc8-vulkan-bonsai`) or the prior passing phase using counterbalanced AB/BA pairs. Enforce kill gates immediately.
5. **No Quality Regression:**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (`3× = 450/450` for final qual).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC8 baseline `11.0366 ± 0.4723`; target `<= 11.05`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on unconstrained prompts; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN multi-turn rollback parity, `3/3` bit-exact `grammar_d5`, `4/4` exact SHA-256 pairs vs. RC8 (or explicit PPL/needle check where quantization changes from `Q8_1_x4` → `Q8_128` on decode, matching the RC6 `Q8_128` prefill standard), and `61K` near-capacity needle `True` (target exact SHA-256 `b4e3662fae33e853`).
   - Decode non-regression budget on prefill-only phases: `<= 1.0%` on `core5_gm`/`all6_gm`.
6. **GitHub Sanitization:** Never commit model weights, compiled binaries, private logs, credentials, local home-directory paths, Tailscale URLs, or live Hermes configs.

---

## 3. Phased Execution Roadmap — RC9a (Phases 0–2) + RC9b (Phases 3–5) + Qualification (Phase 6)

### Phase 0 — Pre-Sprint Hygiene & Targeted Micro-Profiling
- **Objective:** Branch `exp/v6-rc9` cleanly from RC8 (`868a53440`) and collect the four exact baselines needed to size Phases 1–5 without guesswork.
- **Tasks:**
  1. In `neon-bonsai-lab`, create branch `exp/v6-rc9` at `868a53440` (`git checkout -b exp/v6-rc9 868a53440`).
  2. **Decode `M=1..8` profile on URI (RC8):** Run `GGML_VK_PERF_LOGGER=1` + `RADV_DEBUG=shaders` on `mul_mat_vecq_ptq1_0` for `M=1, 2, 4, 6, 7, 8` (`n=1..8`), recording VGPRs, SGPRs, wave occupancy, and per-shape GPU ms (especially verifying exact `M=6` vs. `M=7` vs. `M=8` scaling).
  3. **`quantize_q8_128_x4` & `mul_mmq_cm1` V2 profile on URI (RC8):** Measure total ms spent in `quantize_q8_128_x4` per 512-token chunk (and count redundant re-quantizations of shared `src1` tensors like `gate`/`up` and `Q`/`K`/`V`), plus capture `RADV_DEBUG=shaders` ACO disassembly of `matmul_ptq1_0_q8_128_v2_cm1` (`maxV=114`) and `61K` `FLASH_ATTN_EXT` share.
  4. **`ctx_dft` confidence histogram on URI (RC8):** Log per-draft-step `p_top1` vs. acceptance outcome across `core5` (`math_reasoning`, `code_python`, `hindsight_json_free`, `agent_summary`, `creative_story`) to pick exact Phase 2 early-exit thresholds `tau`.
- **Exit Gate:** `exp/v6-rc9` clean; `campaign_v6/phase0_profile/phase0_report.json` recorded with all 4 baselines.

---

### Phase 1 (RC9a Track 1 — Primary Decode Breakthrough): `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` Single-Pass `M=6..8`
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_ptq1_0.comp` (or `Q8_128` specialization via `#ifdef PTQ1_Q8_128`)
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (pipeline selection, `quantize_q8_128_x4` for `mul_mat_vecq_ptq1_0`, RDNA4 `CG=8` tuning)
  - `tools/server/server-context.cpp` (`adaptive_mtp_conc2_cap()` `2 → 3` when `CG=8` active; optional high-acceptance `d=6` promotion if `M=7` cliff is gone)
- **Env Toggles:**
  - `GGML_VK_PTQ1_MMVQ_Q8_128=1` (default ON; `=0` falls back to exact RC8 `Q8_1_x4` MMVQ)
  - `GGML_VK_PTQ1_MMVQ_CG` (optional override; default `8` on RDNA4 when `Q8_128` active, `6` fallback)
- **Mechanism:**
  - **Sub-step 1a (`Q8_128` MMVQ kernel):** Replace 4-subblock `block_q8_1_x4` (`36` dwords, `dsraw[jj]` `uvec4` = 24 VGPRs, 3 FP32 scale-fold blocks at `t=1,3,4`, dual `accA`/`accB`) with `block_q8_128` (`33` dwords, 1 `uint32` `f16x2(d, s)` per col = 6 VGPRs, single `int32` `acc[jj][n]`, single FP32 fold at `t=4`). Cuts scale-fold ALU by **3–4×**, shrinks B traffic `-8.3%`, and frees **30+ VGPRs**. Also verify `M=1` single-column path stays fast (or keeps `Q8_128` with zero regression).
  - **Sub-step 1b (RDNA4 `CG=8` + `2×64K d=3`):** With `30+` VGPRs freed, verify RADV VGPR count & occupancy at `CG=8` (`M <= 8` single-pass). If `M=6..8` stays flat without spilling:
    1. Raise `adaptive_mtp_conc2_cap()` from `2 → 3` (`2 slots × (3+1) = M=8` single-pass on `2×64K`!).
    2. Re-screen `d=6` (`M=7`) promotion for high-acceptance `1×64K` prompts (previously killed in Sprint 5 solely because `M=7` exceeded `CG=6`).
  - **Sub-step 1c (Fallback / Alternative if `CG=8` still ALU-bound):** Evaluate a minimal `16×16×16` INT8 WMMA small-M (`M=5..8`) dispatch using `Q8_128` if `CG=8` DP4A hits VGPR spill.
- **Expected Gain:** **`+5% to +12%` `core5_gm` decode** (`94.4 → ~99–105+ tok/s`) and **`+8% to +16%` `2×64K` concurrent decode** (`96.4 → ~104–112 tok/s`), `PPL <= 11.05`, `TV=0.0/JSD=0.0`.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.5%` counterbalanced AB/BA win on `core5_gm` OR `>= +4.0%` on `2×64K` (with `<= 0.5%` prefill delta), `150/150` GFX1200 op-audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05` (NOTE: switching decode B from `Q8_1_x4` to `Q8_128` may shift 1-ULP greedy SHAs just as RC6 did on `math_reasoning`; verify `PPL <= 11.05`, `TV=0.0/JSD=0.0` (`30/30` seeds vs. `d=0`), `20/20` grammar, `4/4` GDN rollback, and `61K` `needle = True`), VRAM `<= 12,800 MiB`, junction `< 101 °C`.
  - **Kill:** `< +2.0%` on both `core5_gm` and `2×64K`, or `PPL > 11.05`, or any audit / GDN / stochastic failure → revert cleanly.

---

### Phase 2 (RC9a Track 2 — Zero Kernel Risk Decode): Confidence-Gated Mid-Cycle Draft Early-Exit
- **Target Files:** `common/speculative.cpp`, `tools/server/server-context.cpp`
- **Env Toggle:** `LLAMA_MTP_CONF_EXIT=1` (default ON; `LLAMA_MTP_CONF_TAU` float threshold from Phase 0, e.g., `0.45–0.55`)
- **Mechanism:**
  - During the `ctx_dft` loop (`i = 0 .. n_draft - 1`), `ctx_dft` already samples top-k logits on GPU (`TOP_K K=10`). Compute/read the sampled draft token's probability `p_top1` (from the tiny 10-element top-k result already transferred to host — zero extra PCIe traffic!).
  - After step `i >= 1` (ensuring `>= n_draft_min`), if `p_top1 < tau` (or cumulative acceptance probability `prod(p_k) < tau_cum`), immediately terminate the draft loop for this cycle and send only the `i + 1` confident tokens to `ctx_tgt` verify.
  - Strictly bypass on grammar-constrained requests (where grammar masking boosts true acceptance above raw `p_top1`).
- **Expected Gain:** **`+2% to +5%` on `math_reasoning` & `code_python`** (`+1.5% to +3%` `core5_gm`), **100% bit-exact** greedy & **`TV=0.0/JSD=0.0`** stochastic.
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.2%` AB/BA `core5_gm` win OR `>= +2.5%` `math_reasoning` win (with `<= 0.5%` dip on JSON/code and `2×64K`), `100%` SHA-256 parity vs. prior passing phase, `TV=0.0/JSD=0.0` (`30/30`), `4/4` GDN rollback.
  - **Kill:** `< +1.0%` `core5_gm` AND `< +2.0%` `math_reasoning`, or `> 0.5%` regression on structured JSON/code, or any fidelity shift → revert cleanly.

---

### Phase 3 (RC9b Track 3 — High-Confidence Prefill Bandwidth): Shared-`src1` `Q8_128` Cache + Fused `fwht_signed[_swiglu] → Q8_128` Direct Output
- **Target Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_mul_mat_q_f16`, `ggml_vk_fwht`, `ggml_vk_graph_optimize`)
  - `ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp` (add `#ifdef FWHT_Q8_128` epilogue)
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan-push-constants.h`
- **Env Toggle:** `GGML_VK_FUSE_FWHT_Q8_128=1` (default ON)
- **Mechanism:**
  - **Sub-step 3a (Shared-`src1` `Q8_128` caching):** Track the last quantized `(src1_buf, src1_offset, ne0, ne1, quant_pipeline)` within the command-buffer batch in `ggml_vk_mul_mat_q_f16`. When `up_proj` immediately follows `gate_proj` (`64×`), `K`/`V` follow `Q` (`32×`), or `z` follows `qkv_mixed` (`48×`), skip the redundant `quantize_q8_128_x4` dispatch and barrier (`~144` dispatches saved/chunk; also benefits Phase 1 decode!).
  - **Sub-step 3b (Direct `fwht_signed[_swiglu] → Q8_128` output):** `fwht.comp` uses `N = 128 == QK8_128` and `BLOCK_SIZE = 32` (`EL_W = 4` floats per thread in one Wave32 subgroup). At the end of the butterfly, every subgroup holds an entire 128-element `Q8_128` block in `reg[0..3]`. Quantize in registers via `subgroupMax` + `subgroupAdd` and write `132 B/block` (`block_q8_128`) directly to the preallocated `Q8_128` buffer whenever all consumers of the FWHT node are `PTQ1_0` `Q8_128` matmuls (`256` sites/pass: `64× fwht_signed_swiglu` + `192× fwht_signed`), eliminating `~5.1 GB/chunk` of F32 VRAM write+read traffic and all `256` standalone quantize dispatches.
- **Expected Gain:** **`+3.0% to +5.5%` prefill** (`16K` and `61K`), plus `+0.5% to +1.0%` decode if Phase 1 `Q8_128` MMVQ is active; **bit-exact** (identical `Q8_128` rounding).
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.0%` AB/BA `16K` cold prefill win over Phase 2/RC8, `<= 0.5%` decode regression, `150/150` GFX1200 audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `4/4` GDN rollback.
  - **Kill:** `< +1.5%` prefill gain, any audit failure, or `PPL > 11.05` → revert cleanly.

---

### Phase 4 (RC9b Track 4 — High-Upside Prefill Compute): `mul_mmq_cm1` V3 (Small-M Tile + LDS Unpack LUT / Double-Buffered LDS)
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp`
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (tile dispatch selection)
- **Env Toggle:** `GGML_VK_PTQ1_CM1_V3=1` (default ON; `=0` falls back to exact RC8 V2)
- **Mechanism:** Targets the **`535.0 ms` (`81.6%`)** still in `MUL_MAT ptq1_0` (screen one clean sub-variant at a time against Phase 3/RC8):
  - **Sub-step 4a (`BM=64, BN=128` or split-K dispatch for `m <= 10240`):** `m=5120, k=6144` (`50.7 ms`, `40.6 TFLOPS`) and `m=10240` (`59.3 ms`, `43.5 TFLOPS`) under-fill 32 CUs at `BM=128, BN=128` (`40 × 4 = 160` tiles = 5 waves/CU tail imbalance). Add a `BM=64, BN=128, BS=256, WM=32, WN=32` (8 waves/WG → `80 × 4 = 320` tiles = 10 waves/CU, 2× better CU load balance!) pipeline selected specifically for `m <= 10240` (keeping `BM=128, BN=128` for `m=17408`).
  - **Sub-step 4b (`243`-entry LDS unpack LUT):** A `243 × 4 B = 972 B` (or `243 × 2 B`) static LDS lookup table initialized once at kernel entry turns the multi-instruction base-3 `MUL3` shift-mask unpack chain into direct LDS table reads (`ds_load_b32`). Screen strictly against V2 ALU unpack via `RADV_DEBUG=shaders` + AB/BA (verify no LDS bank-conflict or bandwidth bottleneck).
  - **Sub-step 4c (Double-buffered LDS / barrier reduction):** Test double-buffered `buf_a[2]` / `buf_b[2]` (if `<= 32 KB` LDS/WG allows >= 2 WGs/WGP) to cut `2 barriers/K-iter → 1 barrier/K-iter` and overlap unpack LDS stores with WMMAs.
- **Expected Gain:** **`+6% to +14%` prefill** (`48 → 54–60+ TFLOPS`, targeting **`16K` cold `~950–1,020+ tok/s`** and **`61K` `< 75–80 s`**).
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` AB/BA `16K` cold prefill win over Phase 3/RC8, `<= 0.5%` decode regression, `150/150` GFX1200 audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `61K` needle `True`, VRAM `<= 12,800 MiB`, junction `< 101 °C`.
  - **Kill:** `< +2.5%` prefill gain, any audit failure, or `PPL > 11.05` → revert cleanly.

---

### Phase 5 (RC9b Track 5 — Conditional Non-GEMM Prefill): Chunkwise Parallel WY-Form `GATED_DELTA_NET`
- **Go / No-Go Check:** Run ONLY if Phase 0/4 confirms `GATED_DELTA_NET` remains `>= 25 ms/chunk` (`>= 4.5%` of prefill).
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp` (or dedicated `gated_delta_net_chunked.comp`)
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`
- **Env Toggle:** `GGML_VK_GDN_CHUNKED=1` (default ON for non-replay prefill `n_tokens >= 64`; decode `n_tokens <= 8` and `n_pend > 0` replay path stay 100% on the exact sequential kernel)
- **Mechanism:**
  - Currently `gated_delta_net.comp` runs a sequential 512-step recurrence loop (`30.54 ms/chunk`, `~3.7 s` at `61K`).
  - Implement a chunk-32 (or chunk-64) WY-representation parallel prefill kernel (intra-chunk lower-triangular solve + chunked state update in LDS/registers), reducing sequential dependency depth by `32×–64×` while preserving exact mathematical equivalence in FP32.
- **Expected Gain:** **`-18 to -22 ms/chunk`** → **`+3.0% to +4.5%` prefill** (`-2.2 to -2.8 s` on `61K`).
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.0%` AB/BA `16K` cold prefill win, `4/4` GDN stateful 4-turn rollback exact, `150/150` audit PASS (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `61K` `needle = True`.
  - **Kill:** Any GDN rollback mismatch, `PPL > 11.05`, `61K` needle failure, or `< +1.5%` prefill gain → revert cleanly.

---

### Phase 6 — Final Clean Build, Full RC9 Qualification, Immutable Promotion, Live Cutover, & SSH GitHub Publish
1. **Clean Commit & Build (`neon-bonsai-lab`):**
   - Commit only surviving, passing tracks on `exp/v6-rc9`.
   - Export incremental patch (`06-rc8-to-rc9-<sha>.patch`) and cumulative patch (`rc4-to-rc9-<sha>.patch`) to `~/workspace/bonsai-optimization/patches_v6/`.
   - Fresh, cache-disabled Ninja build: `~/workspace/bonsai-optimization/build/v6-rc9-clean` (`-DGGML_CCACHE=OFF`, `-DVulkan_GLSLC_EXECUTABLE=/home/neonlab/workspace/bonsai-optimization/tools/vulkan-sdk/x86_64/bin/glslc`, targets `llama-server llama-perplexity llama-bench llama-cli`, zero warnings).
   - Transfer tarball + patches via `scp` with SHA-256 verification to `campaign_v6/staging/v6-rc9-final-<sha>`.
2. **Full Qualification Suite on URI (`campaign_v6/rc9_final_qual/` via `campaign_v6/qualify_rc9.py`):**
   - `GGML_VK_VISIBLE_DEVICES=1` `test_ptq1_op_audit`: 3× back-to-back (`450/450 PASSED`, `5x_rep_diff = 0.000000`).
   - 4 counterbalanced AB/BA pairs vs. immutable **RC8 (`868a53440`)** (`1×64K` + `16K` cold/cached + `2×64K`).
   - 2 counterbalanced AB/BA pairs vs. immutable **Frozen RC4 (`086933edd`)**.
   - `61K` near-capacity comparison (RC8 vs. RC9, `needle = True`, verify SHA-256).
   - `T=0.8` stochastic parity (`30/30` seeds, `TV = 0.0, JSD = 0.0` vs. `d=0`), `20/20` valid JSON `grammar_T08`, `d=5` (and `d=6` if enabled) grammar bit-exact check, `4/4` stateful GDN rollback parity, and `c=512` 20-chunk perplexity (`<= 11.067`).
3. **Immutable Promotion & Live Hermes Cutover (Only If All Gates Pass):**
   - Promote read-only `releases/rc9-vulkan-bonsai` (`dr-xr-xr-x`) + `config/rc9_freeze.json` (preserving RC4, RC5.1, RC6, RC7, RC8 completely untouched).
   - Back up live Hermes `run-model` (`run-model.rc8.bak`) and `profile/config.yaml` (`config.yaml.rc8.bak`), update URI case to `bonsai-rc9`, restart `hermes-inference-model.service`, and verify `/health`, `/props`, VRAM (`<= 12,800 MiB`), `--reasoning auto` (`reasoning_effort: medium`), and strict JSON schema smoke tests.
4. **Direct SSH GitHub Publish:**
   - Add sanitized `docs/RC9-QUALIFICATION-<date>.md`, `rc9-handoff/` (`README.md`, patches, `rc9_profiles.env`, `rc9_freeze.json`, `MANIFEST.sha256`), and updated `README.md` + `docs/HANDOFF.md` in `repo/`.
   - Run mandatory sanitization grep (zero local home paths, zero Tailscale/private IPs, zero credentials/hashes, zero binaries), commit cleanly, and push directly via SSH deploy key to `git@github.com:anpao47/URI-bonsai-2.5.git` (`main`).

---

## 4. Target Milestone Summary (RC8 → RC9 Cumulative Potential)

| Phase | Sub-Track | Primary Target | Expected Gain vs. RC8 | Risk |
|---:|---|---|---|---|
| **0** | Branch + micro-profiling (`exp/v6-rc9`) | `M=1..8` MMVQ, `Q8_128` quant, CM1 ISA, `p_top1` | Baseline | Zero |
| **1** | **RC9a:** `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` | Decode (`core5`, `2×64K d=3`, `1×64K d=6`) | **`+5% to +12%` `core5`, `+8% to +16%` `2×64K`** | Medium |
| **2** | **RC9a:** Confidence-gated mid-cycle draft early-exit | Decode (`math_reasoning`, `code_python`) | **`+1.5% to +3%` `core5`** (bit-exact) | Low |
| **3** | **RC9b:** Shared-`src1` `Q8_128` cache + fused `FWHT → Q8_128` | Prefill (`16K`, `61K`) + minor decode | **`+3.0% to +5.5%` prefill** (bit-exact) | Low-Med |
| **4** | **RC9b:** `mul_mmq_cm1` V3 (`BM=64` small-M + LDS LUT / dbl-buf) | Prefill (`16K`, `61K`) | **`+6% to +14%` prefill** (`16K > 1,000 tok/s`) | Med-High |
| **5** | **RC9b:** Chunkwise parallel WY-form `GATED_DELTA_NET` *(cond.)* | Prefill (`16K`, `61K`) | **`+3.0% to +4.5%` prefill** (`-2.5 s` on `61K`) | Med-High |
| **6** | Clean qual + immutable cutover + SSH push | Production release | Verified immutable **RC9** | Low |

### Explicitly Retired / Do Not Re-Attempt
- `-ub 1024` (regressed `16K` cold pp `-2.31%`, `+342 MiB` VRAM).
- `PTQ1_0` `M=1` MMVQ `VECB`, `NUM_ROWS=2`, 16-lane sub-warp (all regressed on `M=1` BW-bound path).
- Adaptive MTP `d=6` promotion **under `CG=6`** (hits Wave32 CG=6 cliff `-17%`; only re-test in Phase 1 if `Q8_128` unlocks `CG=8`!).
- Fused `RMS_NORM_MUL + fwht_signed` + `SILU_MUL`/`SIGMOID_MUL` grouping (`+0.30%` pp, `-1.08%` decode, 1-ULP `math_reasoning` SHA shift — killed in Sprint 5 Phase 2).
- Device-resident `ctx_dft` `h_nextn` (`~0.48 ms/cycle < 0.7 ms/cycle` threshold — skipped in Sprint 5 Phase 4).
- `mul_mmq_cm1` `WM=64` / `32×64` / `64×32` / `64×64` tiles, Phase 5c full `[[dont_unroll]]` across all 8 `kh` steps (`-3.17%`), and Phase 5d/5e deferred `pre_d` + scalar `sa` (`-2.1%`).
- Graph-level GDN `spk/spv/spgb` `gathered=false` (48 WAR barriers, `-0.36%`) and `61K` `FLASH_ATTN_EXT` incremental FP16 KV dequant (`+4.0 GiB` VRAM breaches ceiling).
- Lossy `< q8_0` KV cache (`q4_0`) or lossy speculative rejection.
