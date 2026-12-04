# Sprint 8 (RC11) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC10 (`dcc1bfd7c26a55526ee280f3d33648ddd92f624a`, tree `720f001821f0f66142db11f3274e1494bdf6c301`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-04
- **Immutable References (Never Modify):**
  - **RC10:** `releases/rc10-vulkan-bonsai` (`dcc1bfd7c`, `config/rc10_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, `reasoning_effort: medium`, alias `bonsai-rc10`, render-node boot guard active, steady-state VRAM `11,481 / 16,304 MiB`)
  - **RC9:** `releases/rc9-vulkan-bonsai` (`ced1860b5`, `config/rc9_freeze.json`)
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC10 Dual-Suite Baseline (Legacy Qualification + Bench v2 Hermes Workloads)

RC10 already runs near hardware roofline on prefill INT8 WMMA (`80.7 TFLOPS` effective on fused `PTQ1_GATE_UP_SWIGLU`) and FP16 FlashAttention (`36.7 TFLOPS` on `D=256 q8_0`), delivering **`+83.5%` on `16K` cold prefill (`1,027.6 tok/s`)**, **`+80.7%` / `-58.0 s` on `61K` (`71.88 s`)**, and **`+49.6%` on short `2×64K` concurrent decode (`122.74 tok/s`)** vs. Frozen RC4.

However, the new **Bench v2** Hermes-realistic suite (`2×64K`, `--reasoning auto`, `--cache-ram 8192`, `--slot-prompt-similarity 0.2`, sustained `256`-token decode at `16K`/`48K`, multi-turn tool loop, concurrent `2×16K`, and mixed `16K` decode ∥ `12K` prefill) exposed **five concrete, high-value bottlenecks** that Sprint 8 (RC11) directly targets:

### A. Legacy RC10 Baseline vs. Bench v2 RC10 Baseline

| Suite & Workload | RC10 (`dcc1bfd7c`) Measured | MTP Cycle Telemetry / Root Cause | RC11 Target Track |
|---|---:|---|---|
| **Legacy `core5_gm` / `all6_gm` decode** | `97.84` / `93.52 tok/s` | `M=4..5` (`d=3..4`) still runs unfused `gate` + `up` (`15.2 ms`, ~38% of step) + `63× GLU` | **RC11a Phase 1** (Fused decode/skinny `gate+up+SwiGLU`) |
| **Bench v2 `17.7K` cached `256`-tok decode** | **`61.33 tok/s`** (`375.8 ms` TTFT) | `42.0 ms/cyc`, `acc=63.3%`, `len=2.51`, `2.59 tok/cyc` — per-cycle latency dominates sustained prose | **RC11a Phases 1 & 2** |
| **Bench v2 `52.8K` cached `256`-tok decode** | **`46.90 tok/s`** (`456.3 ms` TTFT) | `49.0 ms/cyc`, `acc=56.9%`, `len=2.30`, `2.31 tok/cyc` | **RC11a Phases 1 & 2** |
| **Bench v2 `2×64K` long-context (`2× 17.7K` cached)** | **`74.45 tok/s` agg** (`46.9` + `43.1`) | **`58.1–59.8 ms/cyc`** (`+42%` cycle cost vs. solo `42.0 ms/cyc`) due to **serial 2-slot MTP drafting** + unfused skinny `gate+up` | **RC11a Phases 1 & 2** (Batched `M=2` MTP draft + fused skinny `gate+up`) |
| **Bench v2 Mixed Contention (`17.7K` dec ∥ `13.1K` cold PP)** | Dec **`15.03 tok/s`** (`17.55 s` wall) / PP `975.2 tok/s` | **`176.8 ms/cyc` (`4.2×` stall!)** because `-ub 512` prefill chunks (`~480 ms`) starve active decode | **RC11c Phase 5** (Decode-aware prefill sub-chunking) |
| **Bench v2 Hermes 3-Turn `--reasoning auto` Loop** | `17.81 s` wall (`T1 81.3`, `T2 83.1`, `T3 74.5 tok/s`) | Turn 2 (`7,626` tok vs. `744`-tok Turn 1 = `9.7% < 20%`) missed cache (`cache_n = 0`) due to `--slot-prompt-similarity 0.2` | **Phase 0 & RC11c Phase 5** (`--slot-prompt-similarity` tune) |
| **Legacy `61K` & Bench v2 `48K` (`52.8K`) cold prefill** | `840.5 tok/s` (`71.88 s`) / `864.6 tok/s` (`61.77 s`) | `FLASH_ATTN_EXT` (`~19–20 s`, ~27% of `61K`, `36.7 TFLOPS` FP16) + non-FFN `PTQ1_0` `Q/K/V/QKVZ` (`~21 s`, ~29%) | **RC11b Phases 3 & 4** (`FA` V2 pipelined/INT8 `Q×K^T` + fused `QKV`) |
| **Telemetry (`2×64K` Bench v2 / Legacy)** | Peak VRAM `11,754.8` / `11,477.7 MiB`, Junction `92–94 °C` | `> 4.5 GiB` VRAM headroom under `12,800 MiB` ceiling | Maintained throughout RC11 |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build happens strictly inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, new branch `exp/v8-rc11` branched cleanly from immutable RC10 `dcc1bfd7c`). Every CMake configure MUST explicitly pass `-DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc` (never distro `/bin/glslc`) and verify zero shader warnings. Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v8-rc11-clean`, `-DGGML_CCACHE=OFF`) transferred via `scp` with SHA-256 verification.
2. **GPU Maintenance Windows on URI:** Before any URI GPU benchmark or op-audit:
   - Stop `hermes-inference-model.service`, wait 2 s, confirm `card1` VRAM `< 500 MiB`.
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service` and verifies `http://127.0.0.1:18180/health` returns `{"status":"ok"}`.
   - **Never** use `pkill -f` with a substring that appears in the wrapper script's own command line (use `pkill -x llama-server` or saved child PIDs only).
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `tools_audit/test_ptq1_op_audit`.
3. **Thermal & Memory Ceiling:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB` (`>= 3.5 GiB` reserve on 16 GiB card).
4. **Dual-Suite Screening (One Clean Variable Per Step):** Screen each phase behind an explicit default-ON environment toggle against immutable RC10 (`releases/rc10-vulkan-bonsai`) or the prior passing phase using counterbalanced AB/BA pairs on both the legacy suite (`core5_gm`, `2×64K`, `16K`, `61K`) and **Bench v2** (`bench_v2.py --mode ab`). Enforce kill gates immediately — never stack unverified changes.
5. **No Quality Regression (Strict 10/10 Parity Standard):**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (`3× = 450/450` for final qualification).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC10 baseline `11.0366 ± 0.4723`; target `<= 11.05`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on `color_word`, `digit_pick`, `fruit_pick`; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN 4-turn rollback parity, `3/3` bit-exact `grammar_d5`, `4/4` exact golden RC4 SHA-256 pairs (all 8 single + 2-slot cases), and `100%` needle recall (`61K` exact SHA `b4e3662fae33e853` + Bench v2 `16K`/`12K`/`48K` needles + `100%` Hermes tool-call validity).
   - Non-regression budget on orthogonal metrics: `<= 0.5%` decode dip on prefill-only phases, `<= 0.5%` prefill dip on decode-only phases.
6. **Immutable Releases & GitHub Sanitization:** Never modify `releases/rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, `rc9`, or `rc10`. Never commit model weights, compiled binaries, private logs, credentials, local home-directory paths, Tailscale URLs, or live Hermes configs.

---

## 3. Phased Execution Roadmap — RC11a (Phases 0–2) + RC11b (Phases 3–4) + RC11c (Phase 5) + Qualification (Phase 6)

### Phase 0 — Pre-Sprint Hygiene, Zero-Code Serving Screens, & RC11 Micro-Profiling
- **Objective:** Branch `exp/v8-rc11` cleanly from RC10 (`dcc1bfd7c`) and measure the four exact profiles needed to size Phases 1–5 without guesswork.
- **Tasks:**
  1. In `neon-bonsai-lab`, create branch `exp/v8-rc11` at `dcc1bfd7c` (`git checkout -b exp/v8-rc11 dcc1bfd7c`).
  2. **Zero-code Bench v2 `--slot-prompt-similarity` screen on immutable RC10:** Compare `--slot-prompt-similarity 0.05` (and `0.02`) vs. `0.2` on `bench_v2.py` to test whether Turn 1 → Turn 2 recovers the prefix cache hit on large tool logs without harming `conc_2x64k_16k` dual-slot isolation (`slots = [0, 1]`, both `>= 14K` cached).
  3. **MTP draft-vs-verify cycle breakdown on URI (RC10):** Profile `ctx_dft` time per draft token (MTP `fc` + `RMS_NORM` + `PTQ1_0` block + `128K` vs `64K` nested LM-head + GPU sync/readback) vs. target verify time at `1×` (`0K`/`16K`/`48K`) and `2×` (`0K`/`16K`), quantifying exact savings potential for Phase 2 batched `M=2` drafting.
  4. **Decode `M=1, 4, 5, 6, 8` `PTQ1_0` FFN (`m=17408` `gate`+`up` + `GLU`) profile on URI (RC10):** Confirm exact ms and bandwidth/occupancy headroom for Phase 1 fused decode/skinny `PTQ1_GATE_UP_SWIGLU` and whether `MIN_N=4..5` becomes profitable once fused.
  5. **RC10 `FLASH_ATTN_EXT` (`flash_attn_cm1_flip` Wave32 `Br=128`) & `QKV`/`QKVZ` prefill profile:** Capture `RADV_DEBUG=shaders` ACO ISA + `GGML_VK_PERF_LOGGER=1` on `61K` and `M=512` to identify whether `flash_attn_cm1_flip` (`36.7 TFLOPS`) is bound by `q8_0` dequant ALU, LDS/VRAM latency, or FP16 WMMA throughput, and quantify `QKV`/`QKVZ` reload cost.
- **Exit Gate:** `exp/v8-rc11` clean; `campaign_v8/phase0_profile/phase0_report.json` saved with all 4 profiles.

---

### Phase 1 (RC11a Track 1 — Primary All-Workload Decode Win): Fused Decode/Skinny `PTQ1_GATE_UP_SWIGLU` (`M = 1..16`)
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_ptq1_0.comp` (add `#ifdef PTQ1_GATE_UP_SWIGLU` fused dual-weight `M=1..5` MMVQ kernel)
  - `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` (enable `PTQ1_GATE_UP_SWIGLU` in the skinny `BN=16` `M=6..16` path, testing `MIN_N=4..5` crossover when fused)
  - `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp` (extend `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU` dispatch below `N=64` down to `N=1..16`, preserving downstream `fwht_signed -> Q8_128` fusion!)
- **Env Toggle:** `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU_DECODE=1` (default ON; `=0` reverts decode `N < 64` cleanly to RC10 while keeping prefill `N >= 64` fused)
- **Mechanism:**
  - **Sub-step 1a (Skinny WMMA `BN=16` fused `gate+up+SwiGLU` for `M = 6..16`):** Reuses RC10 Phase 3's exact base-3 SWAR dual-weight `W_gate`/`W_up` K-loop against the skinny `BN=16` `buf_b_qs` (`< 2 KB` LDS!), keeping VGPRs spill-free and writing one SwiGLU output tensor across all 63 FFN layers. Cuts activation loads, removes `63` `GLU` dispatches/verify step, and tests lowering `GGML_VK_PTQ1_CM1_SKINNY_MIN_N` from `6` to `4` or `5` on the fused shape.
  - **Sub-step 1b (MMVQ `Q8_128` fused `gate+up+SwiGLU` for `M = 1..5`):** Loads each `Q8_128` input vector once into VGPRs/registers and accumulates paired `W_gate` + `W_up` rows (watch VGPR pressure closely on RDNA4 — keep `0` spills across `M=1..5`; if `M=4..5` spills, restrict MMVQ fusion to `M=1..3` and let fused skinny `BN=16` cover `M=4..16`!).
- **Expected Gain:** **`+3% to +7%` on `core5_gm`**, **`+4% to +8%` on Bench v2 `17.7K`/`52.8K` cached `256`-tok decode**, and **`+4% to +9%` on `2×64K` (short & `2×17.7K`)**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.5%` AB/BA win on `core5_gm` OR `>= +3.0%` on Bench v2 `ctx16k_cached_256` / `conc_2x64k_16k` (`<= 0.5%` prefill dip), `150/150` GFX1200 audit (`5x_rep_diff = 0.000000`), `PPL <= 11.05`, `TV=0.0/JSD=0.0` (`30/30`), `20/20` grammar, `4/4` GDN rollback, `61K` `needle = True`.
  - **Kill:** `< +2.0%` on all decode targets, any VGPR spill regression on `M=1`, or any audit/PPL/GDN failure → revert cleanly.

---

### Phase 2 (RC11a Track 2 — Concurrent & Multi-Turn MTP Breakthrough): Batched Multi-Slot & Lower-Latency MTP Drafting (`ctx_dft`)
- **Go / No-Go Check:** Grounded in Phase 0's `ctx_dft` draft-vs-verify breakdown (run if serial drafting accounts for `>= 15%` of `2×17.7K` `59.8 ms/cyc` or `>= 10%` of `1×` cycle time).
- **Target Files:** `tools/server/server-context.cpp`, `common/speculative.cpp`, `common/speculative.h` (and `ggml-vulkan` if MTP head ops are fused)
- **Env Toggle:** `LLAMA_MTP_BATCH_DRAFT=1` (default ON; `=0` reverts cleanly to RC10 per-slot serial drafting)
- **Mechanism:**
  - **Sub-step 2a (MTP draft-step latency reduction):** Eliminate unnecessary CPU-GPU syncs / redundant staging copies in the MTP draft loop, fuse small MTP head ops (`fc` + `RMS_NORM` + `fwht_signed`) if Phase 0 confirms measurable dispatch overhead, and screen `64K` vs `128K` nested draft vocab slice for `ctx_dft` LM-head speed vs. acceptance rate.
  - **Sub-step 2b (Batched 2-slot MTP drafting `M=2`):** When both slots in `2×64K` are drafting simultaneously, batch their `ctx_dft` forward passes (`M=2` instead of two serial `M=1` passes), reading MTP layer + nested LM-head weights **once** per draft step instead of twice.
  - **Sub-step 2c (Conditional `2×64K d=4` re-screen):** Only if Sub-step 2b cuts 2-slot draft time by `>= 30%`, re-test `LLAMA_MTP_CONC2_CAP=4` (`M=10` verify on RC10's flat `BN=16` skinny WMMA curve) against the strict `<= 0.5%` single-prompt dip gate!
- **Expected Gain:** **`+6% to +15%` on Bench v2 `conc_2x64k_16k` (`74.5 → ~79–86 tok/s`)** and legacy `2×64K` (`122.7 → ~130–140 tok/s`), plus **`+2% to +5%` on `core5_gm` and `ctx16k_cached_256`**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` AB/BA win on `2×64K` or Bench v2 `conc_2x64k_16k` OR `>= +2.0%` on `core5_gm` / `ctx16k_cached_256` (`<= 0.5%` dip on any single prompt), `100%` SHA-256 parity vs. Phase 1, `TV=0.0/JSD=0.0` (`30/30`), `4/4` GDN rollback.
  - **Kill:** `< +2.0%` across decode/concurrent targets or any GDN/SHA/TV shift → revert cleanly.

---

### Phase 3 (RC11b Track 3 — Long-Context `48K`/`61K` Prefill Breakthrough): RDNA4 `FLASH_ATTN_EXT` `D=256 q8_0` V2 (Pipelined LDS / INT8 `Q×K^T`)
- **Go / No-Go Check:** Grounded in Phase 0's `flash_attn_cm1_flip` Wave32 `Br=128` ACO ISA audit (`~19–20 s` / `27%` of `61K`, `36.7 TFLOPS` FP16 vs. `80.7 TFLOPS` INT8 WMMA).
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1_flip.comp`
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- **Env Toggle:** `GGML_VK_FA_RDNA4_D256_V2=1` (default ON; `=0` reverts cleanly to RC10 `GGML_VK_FA_RDNA4_D256=1`)
- **Mechanism:**
  - **Sub-step 3a (Pipelined K/V prefetch & vectorized `q8_0` dequant):** Overlap next-block `q8_0` K/V global loads with current-block WMMA compute and remove redundant unpack/scale ALU inside `flash_attn_cm1_flip.comp` while maintaining `0` VGPR spills.
  - **Sub-step 3b (Conditional INT8 `Q×K^T` WMMA for `q8_0` K):** If Phase 0 ISA confirms `Q×K^T` is FP16-WMMA bound, quantize `Q` tiles once per `Br` block to `int8` (per-row scale) and score `Q×K^T` using RDNA4's `2×`-throughput `v_wmma_i32_16x16x16_iu8` directly on `q8_0` K bytes (avoiding FP16 dequant on K completely!), gated strictly to `n_rows >= 256 && n_kv >= 1024` so short-context golden SHA and `PPL = 11.0366` remain untouched!
- **Expected Gain:** **`-3 to -7 s` on `61K` TTFT (`71.9 s → ~65–69 s`)** and **`-2 to -5 s` on Bench v2 `48K` (`61.8 s → ~57–59.5 s`)**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.5%` (`>= -1.8 s`) on `61K` TTFT AND `>= +2.0%` on Bench v2 `ctx48k_cold` (`<= 0.5%` decode regression), `150/150` audit PASS, `PPL <= 11.05`, `61K` & `48K` `needle = True`, `4/4` GDN rollback.
  - **Kill:** `< +2.0%` on `61K` TTFT or any needle/PPL/audit failure → revert cleanly.

---

### Phase 4 (RC11b Track 4 — Conditional Prefill Fusion): Fused Multi-Weight `QKV` / `QKVZ` `PTQ1_0` Projections
- **Go / No-Go Check:** Run ONLY if Phase 0 shows `Q/K/V` (16 attention layers) + `QKV/Z` (48 GDN layers) have `>= 10 ms/chunk` (`>= 2.0%`) savings from sharing `B` (`Q8_128`) in LDS across sibling weights.
- **Target Files:** `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp`, `ggml-vulkan.cpp`
- **Env Toggle:** `GGML_VK_FUSE_PTQ1_QKV=1` (default ON)
- **Expected Gain:** **`+2% to +4%` on `16K` cold prefill** (`1,028 → ~1,050–1,070 tok/s`).
- **Pass / Kill Gate:** `>= +2.0%` AB/BA win on `16K` cold prefill (`<= 0.5%` decode dip), `150/150` audit, `PPL <= 11.05`, `4/4` GDN rollback; else revert cleanly.

---

### Phase 5 (RC11c Track 5 — Hermes Real-World UX & Multi-Turn Cache): Decode-Aware Prefill Sub-Chunking & `--slot-prompt-similarity` Tuning
- **Objective:** Eliminate the two largest live Hermes UX bottlenecks discovered by Bench v2:
  1. **Mixed prefill+decode contention (`61.3 → 15.03 tok/s`, `4.2×` stall during concurrent `13K` prefill):**
     - Target File: `tools/server/server-context.cpp` (toggle `LLAMA_SERVER_DECODE_PRIO_UBATCH=128` or `256`, default tuned from sweep; `=0` disables).
     - Mechanism: When `llama-server` builds a batch and **at least one other slot is actively decoding (`n_past > 0`, generating)** while another slot is prefilling a large prompt, cap the prefill slot's chunk size for that step to `128` or `256` tokens (instead of `512`) so the decoding slot gets serviced every `~110–220 ms` instead of stalling for `~480 ms` per chunk — while **solo prefill stays at full `-ub 512` (`0%` solo prefill regression!)**.
  2. **Multi-turn tool-loop prefix-cache retention (`--slot-prompt-similarity`):**
     - Validate Phase 0's winning `--slot-prompt-similarity` (`0.05` vs `0.2`) on Bench v2 Block 1 (`hermes_3turn_reasoning` Turn 2 cache hit) AND Block 3 (`conc_2x64k_16k` dual-slot isolation) before deciding whether live Hermes `run-model` updates `--slot-prompt-similarity`.
- **Expected Gain:** Bench v2 `mixed_dec_tg_tok_s` **`15.0 → ~25–35+ tok/s` (`+65% to +130%`)** with `<= 1.0%` solo `16K`/`61K` prefill delta and `<= 5%` mixed prefill wall-time overhead, plus Turn 2 cache-hit recovery on large Hermes tool outputs.
- **Pass / Kill Gate:** `>= +40%` on `mixed_dec_tg_tok_s` with `<= 0.5%` solo prefill/decode regression and `100%` `conc_2x64k_16k` dual-slot cache preservation; else keep RC10 defaults.

---

### Phase 6 — Final Clean Build, Dual-Suite RC11 Qualification, Immutable Promotion, Live Cutover, & SSH GitHub Publish
1. **Clean Commit & Build (`neon-bonsai-lab`):**
   - Commit clean RC11 state on `exp/v8-rc11` (`-c user.name="Bonsai Lab" -c user.email="neonlab@bonsai.local"`).
   - Export incremental patch `08-rc10-to-rc11-<short>.patch` (`dcc1bfd7c..HEAD`) and cumulative patch `rc4-to-rc11-<short>.patch` (`086933edd..HEAD`).
   - Run a **fresh, cache-disabled Ninja build** in `~/workspace/bonsai-optimization/build/v8-rc11-clean` (`-DGGML_CCACHE=OFF -DGGML_VULKAN=ON -DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc`, `ninja -j4` to avoid host RAM OOM on shader C++ units), verifying zero shader warnings.
   - Transfer via `scp` with SHA-256 verification to URI `campaign_v8/staging/v8-rc11-final-<short>`.
2. **Full Dual-Suite Qualification on URI (inside `trap restore_hermes EXIT`):**
   - **Legacy Qualification (`campaign_v8/qualify_rc11.py`):**
     - `3×` back-to-back `tools_audit/test_ptq1_op_audit` (`GGML_VK_VISIBLE_DEVICES=1`): `450/450 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000`.
     - `4` counterbalanced AB/BA pairs vs. Immutable RC10 (`dcc1bfd7c`) + `2` pairs vs. Immutable Frozen RC4 (`086933edd`).
     - `61K` near-capacity (`60,387` tok) vs. RC10 (`needle = True`, target SHA-256 `b4e3662fae33e853`).
     - `T=0.8` stochastic parity (`TV = 0.0 / JSD = 0.0`, `30/30` exact seeds), `20/20` `grammar_T08`, `3/3` bit-exact `grammar_d5`, `4/4` GDN 4-turn rollback, `PPL <= 11.067`.
   - **Bench v2 Qualification (`bench_v2/bench_v2.py --mode ab --pairs 2` vs. Immutable RC10):**
     - Verifies `hermes_3turn_reasoning`, `ctx16k_cached_256`, `conc_2x64k_16k`, `conc_mixed_16k_dec_12k_pp`, and `ctx48k_cold` / `ctx48k_cached_256` with `100%` needle/tool validity, `2×64K` peak VRAM `<= 12,800 MiB`, peak junction `< 101 °C`.
3. **Immutable Promotion on URI:**
   - Promote read-only `releases/rc11-vulkan-bonsai` (`chmod -R a-w`) + `config/rc11_freeze.json` (`0444`).
   - Confirm `releases/rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, `rc9`, and `rc10` remain untouched.
4. **Live Hermes Cutover (`bonsai-rc11`):**
   - Back up `~/.local/share/hermes-inference-ui/run-model` → `run-model.rc10.bak` and `~/.local/share/hermes-inference-ui/profile/config.yaml` → `config.yaml.rc10.bak`.
   - Update URI case in `run-model` to `releases/rc11-vulkan-bonsai`, `bonsai-rc11`, `config/rc11_freeze.json`, `<short_commit>` (plus `--slot-prompt-similarity` only if Phase 5 cleared).
   - Update `profile/config.yaml` `default: bonsai-rc10` → `default: bonsai-rc11`.
   - Restart `hermes-inference-model.service`, verify `/health`, `/props`, VRAM (`<= 12,800 MiB`), `--reasoning auto`, `enable_thinking: false`, strict JSON schema, and all three Hermes user services `active`.
5. **Sanitized GitHub Release (`anpao47/URI-bonsai-2.5` `main` via direct SSH):**
   - Add `rc11-handoff/` (`README.md`, `patches/08-rc10-to-rc11-<short>.patch`, `patches/rc4-to-rc11-<short>.patch`, `profiles/rc11_profiles.env`, `profiles/rc11_freeze.json`, `MANIFEST.sha256`), `docs/RC11-QUALIFICATION-2026-12-XX.md`, and update `README.md` & `docs/HANDOFF.md`.
   - Run mandatory sanitization scan (zero local home paths, zero usernames, zero Tailscale/private IPs, zero credentials/hashes, zero binaries) and push via `git push origin main`.

---

## 4. Target Milestone Summary (If RC11a + RC11b + RC11c Clear)

| Metric | Frozen RC4 | RC9 (`ced1860b5`) | **RC10 (`dcc1bfd7c`)** | **RC11 Target** |
|---|---:|---:|---:|---:|
| Legacy `core5_gm` decode (tok/s) | 87.1 | 96.83 | **97.84** | **`~103–108 tok/s`** |
| Legacy `2×64K` concurrent decode (tok/s) | 81.9 | 103.33 | **122.74** | **`~132–145 tok/s`** |
| Legacy `16K` cold prefill (tok/s / TTFT) | 559.2 (`28.4 s`) | 959.3 (`16.58 s`) | **1,027.6 (`15.48 s`)** | **`~1,050–1,085 tok/s` (`~14.7–15.1 s`)** |
| Legacy `61K` prefill (tok/s / TTFT) | 465.1 (`129.9 s`) | 756.9 (`79.82 s`) | **840.5 (`71.88 s`)** | **`~880–930 tok/s` (`~65–69 s`)** |
| Bench v2 `17.7K` cached `256`-tok decode | — | — | **61.33 tok/s** (`42.0 ms/cyc`) | **`~66–72 tok/s`** |
| Bench v2 `52.8K` cached `256`-tok decode | — | — | **46.90 tok/s** (`49.0 ms/cyc`) | **`~51–56 tok/s`** |
| Bench v2 `2×64K` long-context (`2× 17.7K`) | — | — | **74.45 tok/s agg** (`59.8 ms/cyc`) | **`~83–92 tok/s agg`** |
| Bench v2 Mixed Contention (`17.7K` dec ∥ `13.1K` PP) | — | — | **15.03 tok/s** (`176.8 ms/cyc`) | **`~25–35+ tok/s`** (`<= 1%` solo PP impact) |
| Peak `2×64K` VRAM (Legacy / Bench v2) | 11.40 GiB | 11.52 GiB | **11.48 / 11.75 GiB** | **`<= 12.0 GiB`** (`<= 12,800 MiB` ceiling) |
| Perplexity (`c=512`, 20 chunks) | 11.0670 | 11.0366 | **11.0366** | **`<= 11.05` (target `11.0366`)** |
