# Sprint 5 (RC8) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC7 (`78a6566ba0bd1f673e83c831fb9621fc99cfc31d`, tree `0ce84705ec683c28e3500de6f4de3201e2e9e30f`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-03
- **Immutable References (Never Modify):**
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, alias `bonsai-rc7`, `reasoning_effort: medium`, render-node boot guard active)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC7 Hardware Profiler Baseline (Why RC8a + RC8b)

All RC8 targets come directly from measured post-RC7 `GGML_VK_PERF_LOGGER` profiles on URI (`RX 9060 XT 16 GiB`, `~293.6 GB/s` sustained DRAM BW, `~102 TOPS` INT8 WMMA peak):

### A. 512-Token Prefill Chunk (`598.68 ms` short ctx → `~820 ms` at `61K`)

| Operator Group | Dispatches | Measured Time | Share (short) | Hardware Regime & RC8 Opportunity |
|---|---:|---:|---:|---|
| **`MUL_MAT ptq1_0` (`Q8_128 + CM1_ADD`)** | 400 | **470.00 ms** | **78.5%** | `45.1–54.8 TFLOPS` (~50% of 102 TOPS peak; ternary unpack ALU + LDS staging — **RC8b Phase 5 target**) |
| **`GLU_MUL_RESHAPE_MUL_MAT`** | 64 | **22.73 ms** | `3.8%` | Already fused in RC7 (`fwht_signed_swiglu`) |
| **`GATED_DELTA_NET`** | 48 | **22.60 ms** | `3.8%` | 512-token WY/chunked recurrence |
| **`CONCAT` (GDN conv history) + `CONT` (transpose)** | 48 + 48 | **14.13 ms + ~3.8 ms** | **3.0%** | Pure VRAM BW before `SSM_CONV_SILU` (**RC8a Phase 3 target**) |
| **`RMS_NORM_MUL` (`5120`) + `MUL_RESHAPE_MUL_MAT`** | 127 + 193 | **6.62 ms + 6.94 ms** | **2.3%** | Back-to-back F32 round-trip (**RC8a Phase 2 target**) |
| **`SSM_CONV_SILU`** | 48 | **9.63 ms** | `1.6%` | Follows `CONCAT + CONT` (**RC8a Phase 3 target**) |
| **`SILU` (48) + unfused `MUL` (65)** | 113 | **3.87 ms + 5.66 ms** | **1.6%** | Unfused `SILU+MUL` (`48×`) & `SIGMOID+MUL` (`16×`) split by graph optimizer (**RC8a Phase 2 target**) |
| **`FLASH_ATTN_EXT` (`D=256`, `kvsep`)** | 16 | **3.45 ms → ~380 ms (61K)** | `0.6% → ~38%` | `~30 TFLOPS` FP16 WMMA at 61K |

### B. Target Speculative Verify (`43.05 ms` GPU) + Draft Loop (`4 × 1.28 ms = 5.12 ms` GPU)

| Operator Group | Dispatches | Measured Time | Share (verify GPU) | Hardware Regime & RC8 Opportunity |
|---|---:|---:|---:|---|
| **`PTQ1_0` MMVQ (target)** | 401 | **32.23 ms** | **74.9%** | `~93%` of `293.6 GB/s` DRAM roofline — **physically saturated** |
| **`ctx_dft` MTP (`4` steps × `1.28 ms`)** | `4×` | **5.12 ms GPU + host sync** | *(~11% wall)* | `86%` Q4_0/PTQ1_0 MMVQ (BW-bound); `4 × 20 KB` `h_nextn` host round-trips (**RC8a Phase 4**) + adaptive `d=5`/`6` on high-acceptance code/JSON (**RC8a Phase 1**) |
| **`RMS_NORM_MUL` (`5120`) + `MUL_RESHAPE_MUL_MAT`** | 129 + 193 | **1.13 ms + 0.78 ms** | **4.4%** | Fused `RMS_NORM_MUL + fwht_signed` (**RC8a Phase 2 target**) |
| **`CPY` (288) + `GET_ROWS` (193) + `CONT` (112)** | 593 | **2.96 ms** | `6.9%` | Retired in Sprint 4 (WAR barrier / `< +1%` kill gate) |
| **`GATED_DELTA_NET`** | 48 | **1.15 ms** | `2.7%` | 48 layers × `24 µs` |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build happens strictly inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, new branch `exp/v5-rc8` branched cleanly from `78a6566ba`). Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v5-rc8-clean`, `-DGGML_CCACHE=OFF`) using Vulkan SDK `glslc` and be transferred via `scp` with SHA-256 verification.
2. **GPU Maintenance Windows on URI:** Before any URI GPU benchmark or audit:
   - Stop `hermes-inference-model.service`, wait 2 s, confirm `card1` VRAM `< 500 MiB`.
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service` and verifies `http://127.0.0.1:18180/health` returns `{"status":"ok"}`.
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `test_ptq1_op_audit`.
3. **Thermal & Memory Ceiling:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB` (`>= 3.5 GiB` reserve on 16 GiB card).
4. **One Clean Variable Per Screening Step:** Screen each phase independently behind an explicit default-ON/OFF environment toggle against immutable RC7 (`releases/rc7-vulkan-bonsai`) or the prior passing phase using counterbalanced AB/BA pairs. Enforce kill gates immediately.
5. **No Quality Regression:**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (`3× = 450/450` for final qual).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC7 baseline `11.0366 ± 0.4723`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on unconstrained prompts; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN multi-turn rollback parity, `4/4` exact SHA-256 pairs vs. RC7 (for bit-exact tracks), and `61K` near-capacity needle `True` (exact SHA-256 `b4e3662fae33e853`).
6. **GitHub Sanitization:** Never commit model weights, compiled binaries, private logs, credentials, or live Hermes configs.

---

## 3. Phased Execution Roadmap — RC8a (Phases 0–4) + RC8b (Phase 5) + Qualification (Phase 6)

### Phase 0 — Pre-Sprint Hygiene & Baseline Profiling
- **Objective:** Branch `exp/v5-rc8` cleanly from RC7 (`78a6566ba`) and collect the exact micro-profiles needed before coding Phases 1–5.
- **Tasks:**
  1. Create branch `exp/v5-rc8` at `78a6566ba` in `neon-bonsai-lab` (`git checkout -b exp/v5-rc8 78a6566ba`).
  2. Measure per-case rolling draft acceptance histograms on RC7 (`core5` + `2×64K`) to pick exact promotion/demotion thresholds for Phase 1.
  3. Capture `ctx_dft` wall-time vs. GPU-time breakdown (host `h_nextn` round-trip + queue sync) for Phase 4.
  4. Inspect `mul_mmq_cm1.comp` + `mul_mmq_cm1_funcs.glsl` RDNA4 ISA/register usage (or `glslc` SPIR-V stats) for Phase 5.
- **Exit Gate:** `exp/v5-rc8` clean; Phase 1 thresholds and Phase 4/5 baseline telemetry recorded.

---

### Phase 1 (RC8a Track 1 — Zero Kernel Risk): Adaptive MTP `d=5`/`d=6` High-Acceptance Promotion
- **Target Files:** `tools/server/server-context.cpp` (Adaptive MTP v4 state machine)
- **Env Toggle:** `LLAMA_MTP_ADAPTIVE_PROMOTE=1` (default ON)
- **Mechanism:**
  - Today Adaptive MTP v4 caps unconstrained prompts at `d=4` (`--spec-draft-n-max 4` or `5` for grammar only), even when structured code/JSON prompts sustain `85%–100%` draft acceptance (live RC7 JSON `d=5` hit `100%` acceptance and `100.92 tok/s`).
  - When `--spec-draft-n-max >= 5` (already set on live Hermes!), allow Adaptive MTP to promote unconstrained decode from `d=4 → 5` (and optionally test `d=6`) once rolling EMA acceptance exceeds `>= 0.85` for `>= 3` consecutive cycles, with fast demotion back to `d=4` (`< 0.72`) and existing fast-demote to `d=2`/`3` on math/reasoning (`< 0.55`).
  - Keep `2×64K` asymmetric slot budgeting intact so concurrent latency never degrades.
- **Expected Gain:** **`+2% to +5%` on code/JSON/tool-call decode** (`core5_gm` `94.9 → ~96.5–98.0 tok/s`), **100% bit-exact** greedy & **`TV=0.0/JSD=0.0`** stochastic.
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.5%` counterbalanced AB/BA `core5_gm` or `2×64K` win (with `<= 0.5%` dip on `math_reasoning`), `100%` SHA-256 parity vs. RC7, `TV=0.0/JSD=0.0` (`30/30` seeds at `T=0.8`), `4/4` GDN rollback.
  - **Kill:** `< +1.0%` decode gain, `math_reasoning` regression `> 1.5%`, or any fidelity shift → revert cleanly.

---

### Phase 2 (RC8a Track 2 — Bit-Exact Prefill + Decode Fusion): Fused `RMS_NORM_MUL + fwht_signed` & `SILU_MUL`/`SIGMOID_MUL` Prefill Grouping
- **Target Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_graph_optimize`, `ggml_vk_can_fuse_fwht_signed`, fused `RMS_NORM_MUL + fwht_signed` dispatch)
  - `ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp` (or dedicated `rms_norm_fwht_signed.comp`)
  - `ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `ggml-vulkan-push-constants.h`, `vulkan-shaders-gen.cpp`
- **Env Toggle:** `GGML_VK_FUSE_RMS_FWHT=1` (default ON)
- **Mechanism:**
  - **Sub-step 2a (`SILU_MUL` + `SIGMOID_MUL` prefill grouping):** In `ggml_vk_graph_optimize`, stop pulling `UNARY(SILU/SIGMOID)` into an earlier wave ahead of `RMS_NORM_MUL` when its consuming `MUL` is waiting on `RMS_NORM_MUL`, recovering all `48× SILU_MUL` + `16× SIGMOID_MUL` fusions in prefill (`~5–7 ms/chunk` saved, zero new shaders).
  - **Sub-step 2b (Fused `RMS_NORM + MUL(weight) + MUL(signs) + RESHAPE + MUL_MAT(hadamard)`):** `127×/pass` (`attn_norm` and `attn_post_norm` at `n_embd = 5120 = 5 × 1024`) execute `RMS_NORM_MUL` immediately followed by `MUL_RESHAPE_MUL_MAT`. Note: `attn_norm` in GDN layers is also consumed by `ssm_beta`/`ssm_alpha`, so check single-consumer (`ggml_can_fuse_subgraph` guarantees safety!) — `attn_post_norm` (`64×`) and full-attention `attn_norm` (`16×`) + `output_norm` (`1×`) = **`81+` clean single-consumer sites**, or write both outputs if multi-consumer. Eliminates `~6–8 ms/chunk` prefill and `~0.6–1.0 ms/step` decode.
- **Expected Gain:** **`+2.0% to +3.0%` prefill** + **`+1.0% to +1.5%` decode**, **bit-exact** (within FP32 rounding; `PPL <= 11.05`).
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.5%` AB/BA `16K` cold prefill OR `>= +1.0%` decode win, `150/150` GFX1200 audit PASS, `PPL <= 11.05`, exact SHA-256 parity.
  - **Kill:** `< +1.0%` on both prefill and decode or any regression → revert cleanly.

---

### Phase 3 (RC8a Track 3 — Bit-Exact Prefill Bandwidth): Eliminate GDN `CONCAT + CONT(transpose)` Before `SSM_CONV_SILU`
- **Target Files:**
  - `src/models/delta-net-base.cpp` (`build_conv_state_replay` / `build_conv_state`)
  - `ggml/src/ggml-vulkan/vulkan-shaders/ssm_conv.comp` (or fused two-source conv-input read)
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- **Env Toggle:** `GGML_VK_FUSE_GDN_CONV=1` (default ON)
- **Mechanism:**
  - Every GDN layer (`48×`) executes `CONCAT(conv_state[channels, 3], qkv_mixed[channels, 512])` (`14.13 ms/chunk`!) followed by `CONT(transpose(cols))` (`~3.8 ms/chunk`) just to feed `SSM_CONV_SILU` (`9.63 ms/chunk`).
  - Fuse `CONCAT + TRANSPOSE/CONT + SSM_CONV_SILU` (or add a channels-first `ssm_conv` path reading `conv_state` for `t < 3` and `qkv_mixed` for `t >= 3` directly in the shader) so neither the concatenated nor transposed `10240 × 515` F32 buffer is materialized.
- **Expected Gain:** **`-14 to -18 ms/chunk`** → **`+2.5% to +3.2%` prefill** (`16K` and `61K`), **100% bit-exact**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.0%` AB/BA `16K` cold prefill win, `<= 0.5%` decode delta, `4/4` GDN stateful rollback parity, `150/150` audit PASS, `PPL <= 11.05`, exact SHA-256 parity.
  - **Kill:** Any GDN rollback mismatch (immediate stop) or `< +1.5%` prefill gain → revert cleanly.

---

### Phase 4 (RC8a Track 4 — Conditional Decode Sync): Device-Resident `ctx_dft` `h_nextn` Chain
- **Go / No-Go Check:** Run ONLY if Phase 0 telemetry shows `ctx_dft` host `h_nextn` download + re-upload + queue sync exceeds `>= 0.7 ms/cycle`.
- **Target Files:** `common/speculative.cpp`, `src/llama-context.cpp`
- **Env Toggle:** `BONSAI_DRAFT_DEV_H=1` (default ON)
- **Mechanism:** Keep `ctx_dft`'s `h_nextn` hidden-state row on device between draft steps `0..d-1` (analogous to `dev_rows` already implemented for `ctx_tgt -> ctx_dft`), avoiding `d × 20 KB` host round-trips and redundant host sync barriers.
- **Expected Gain:** **`+1.0% to +2.0%` decode**.
- **Pass / Kill Gate:** `>= +1.0%` AB/BA decode win, `TV=0.0/JSD=0.0`, `4/4` GDN rollback; else revert cleanly.

---

### Phase 5 (RC8b Track 5 — High-Upside Prefill Compute): Deep RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` Kernel Optimization
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp`
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1_funcs.glsl`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (dispatch/pipeline selection)
- **Env Toggle:** `GGML_VK_PTQ1_CM1_V2=1` (default ON)
- **Mechanism:**
  - **`470.0 ms` (`78.5%` of total 512-token prefill!)** sits inside `matmul_ptq1_0_q8_128[_add]_cm1`, currently achieving `48–55 TFLOPS` (~50–54% of RX 9060 XT's 102 TOPS INT8 WMMA peak).
  - Profile and iterate systematically (one clean variable per screen, avoiding already-retired `WM=64`/`32×64`/`64×32`/`64×64` tile shapes!):
    1. **Ternary bit-unpack ALU reduction:** Minimize shift/mask/lut instructions per 128-element `PTQ1_0` block when unpacking 1.75 bpw ternary weights into `int8` WMMA `A` fragments (e.g., vectorized 32-bit SWAR unpack or tighter `i8vec4` packing without branch/LUT overhead).
    2. **LDS staging & bank-conflict elimination:** Audit `buf_a` / `buf_b` padding and stride in `mul_mmq_cm1.comp` (`BS=512`, `32×32`, `h`-outer) to eliminate bank conflicts on `coopMatLoad` and `shmem` writes.
    3. **Double-buffered / overlapped `BK_STEP` prefetch:** Prefetch next `PTQ1_0` weight block into registers while executing the 8 `coopMatMulAdd` instructions on the current `BK_STEP=4` tile (strictly monitoring VGPR spill / wave occupancy on RDNA4).
- **Expected Gain:** **`+10% to +18%` prefill** (`48–55 TFLOPS → 60–68 TFLOPS`, pushing `16K` cold prefill toward **`~830–880 tok/s`** and `61K` cold prefill under **`~85–90 s`**).
- **Pass / Kill Gate:**
  - **Pass:** `>= +5.0%` counterbalanced AB/BA `16K` cold prefill win over RC8a/RC7, `150/150` GFX1200 audit PASS (`5x_rep_diff == 0.000000`), `PPL <= 11.05`, `61K` exact SHA-256 `b4e3662fae33e853`, `2×64K` VRAM `<= 12,800 MiB`, junction `< 101 °C`.
  - **Kill:** `< +3.0%` prefill gain, any op-audit failure, or `PPL > 11.05` → revert cleanly (and still promote RC8a if RC8a passed!).

---

### Phase 6 — Final Clean Build, Full RC8 Qualification, Immutable Promotion, Live Cutover, & SSH GitHub Publish
1. **Clean Commit & Build (`neon-bonsai-lab`):**
   - Commit only surviving, passing tracks on `exp/v5-rc8`.
   - Export incremental patch (`05-rc7-to-rc8-<sha>.patch`) and cumulative patch (`rc4-to-rc8-<sha>.patch`).
   - Fresh, cache-disabled Ninja build: `~/workspace/bonsai-optimization/build/v5-rc8-clean` (`-DGGML_CCACHE=OFF`, Vulkan SDK `glslc`, zero warnings).
   - Transfer tarball + patches via `scp` with SHA-256 verification to `campaign_v5/staging/v5-rc8-final-<sha>`.
2. **Full Qualification Suite on URI (`campaign_v5/rc8_final_qual/` via `campaign_v5/qualify_rc8.py`):**
   - `GGML_VK_VISIBLE_DEVICES=1` `test_ptq1_op_audit`: 3× back-to-back (`450/450 PASSED`, `5x_rep_diff = 0.000000`).
   - 4 counterbalanced AB/BA pairs vs. immutable **RC7 (`78a6566ba`)** (`1×64K` + `16K` cold/cached + `2×64K`).
   - 2 counterbalanced AB/BA pairs vs. immutable **Frozen RC4 (`086933edd`)**.
   - `61K` near-capacity comparison (RC7 vs. RC8, `needle=True`, exact SHA-256 `b4e3662fae33e853`).
   - `T=0.8` stochastic parity (`30/30` seeds, `TV=0.0, JSD=0.0`), `20/20` valid JSON `grammar_T08`, `d=5` grammar bit-exact check, `4/4` stateful GDN rollback parity, and `c=512` 20-chunk perplexity (`<= 11.067`).
3. **Immutable Promotion & Live Hermes Cutover (Only If All Gates Pass):**
   - Promote read-only `releases/rc8-vulkan-bonsai` (`dr-xr-xr-x`) + `config/rc8_freeze.json` (preserving RC4, RC5.1, RC6, RC7 untouched).
   - Back up live Hermes `run-model` (`run-model.rc7.bak`) and `profile/config.yaml` (`config.yaml.rc7.bak`), update to `bonsai-rc8`, restart `hermes-inference-model.service`, and verify `/health`, `/props`, VRAM, `reasoning_effort: medium`, and strict JSON `d=5`.
4. **Direct SSH GitHub Publish:**
   - Add sanitized `docs/RC8-QUALIFICATION-<date>.md`, `rc8-handoff/` (`README.md`, patches, `rc8_profiles.env`, `rc8_freeze.json`, `MANIFEST.sha256`), and updated `README.md` + `docs/HANDOFF.md` in `repo/`.
   - Run sanitization grep (zero secrets, zero private paths, zero binaries), commit cleanly, and push directly via SSH deploy key to `git@github.com:anpao47/URI-bonsai-2.5.git` (`main`).

---

## 4. Target Milestone Summary (RC7 → RC8 Cumulative Potential)

| Phase | Sub-Track | Primary Target | Expected Gain vs. RC7 | Risk |
|---:|---|---|---|---|
| **0** | Branch + profiling (`exp/v5-rc8`) | Telemetry & thresholds | Baseline | Zero |
| **1** | **RC8a:** Adaptive MTP `d=5`/`6` promotion | Decode (`code`, `JSON`, `core5`, `2×64K`) | **`+2% to +5%` decode** (bit-exact) | Low |
| **2** | **RC8a:** `RMS_NORM_MUL + fwht_signed` + `SILU_MUL`/`SIGMOID_MUL` | Prefill + Decode | **`+2–3%` prefill, `+1–1.5%` decode** | Low-Med |
| **3** | **RC8a:** Eliminate GDN `CONCAT + CONT` before `SSM_CONV_SILU` | Prefill (`16K`, `61K`) | **`+2.5% to +3.2%` prefill** (bit-exact) | Medium |
| **4** | **RC8a:** Device-resident `ctx_dft` `h_nextn` *(cond.)* | Decode (`core5`, `2×64K`) | **`+1% to +2%` decode** | Medium |
| **5** | **RC8b:** RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` unpack/LDS opt | Prefill (`16K`, `61K`) | **`+10% to +18%` prefill** | Med-High |
| **6** | Clean qual + immutable cutover + SSH push | Production release | Verified immutable **RC8** | Low |

### Explicitly Retired / Do Not Re-Attempt
- `-ub 1024` (regressed `16K` cold pp `-2.31%`, `+342 MiB` VRAM).
- `PTQ1_0` decode MMVQ (`~93%` DRAM BW saturated; `VECB`, `NUM_ROWS=2`, 16-lane sub-warp all regressed).
- `1024×1024` Hadamard FP16 WMMA (`85–140 TFLOPS`, saturated).
- `WM=64` / `32×64` / `64×32` / `64×64` `Q8_128` tile shapes (all lost to `32×32 BS=512` + `h`-outer).
- Graph-level GDN `spk/spv/spgb` `gathered=false` (added 48 WAR barriers, `-0.36%`) and narrow `GDN_STATE_CPY` matcher.
- `61K` `FLASH_ATTN_EXT` incremental KV dequant (`1.24 s` roofline ceiling `< +3%` kill gate; `+4.0 GiB` VRAM breaches ceiling).
- Lossy `< q8_0` KV cache (`q4_0`) or lossy speculative rejection.
