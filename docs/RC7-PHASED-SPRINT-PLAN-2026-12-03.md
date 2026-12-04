# Sprint 4 (RC7) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC6 (`570f2387f688543ef109104893a62a28b3475568`, tree `e35e8b8bede172bf863c4814cb5530b8888ff8aa`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-03
- **Immutable References (Never Modify):**
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, alias `bonsai-rc6`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC6 Hardware Profiler Baseline (Why These Tracks)

All RC7 targets are grounded directly in post-RC6 `GGML_VK_PERF_LOGGER` measurements on URI (`RX 9060 XT 16 GiB`, `~293.6 GB/s` sustained VRAM BW, `~102 TOPS` INT8 WMMA peak):

### A. 512-Token Prefill Chunk (`655.4 ms` short ctx → `~835 ms` at `27K` → `~920 ms` at `61K`)

| Operator Group | Dispatches | Measured Time | Share (short / 61K) | Hardware Regime & RC7 Opportunity |
|---|---:|---:|---:|---|
| **`MUL_MAT ptq1_0` (`Q8_128 + CM1_ADD`)** | 400 | **485.7 ms** | `74.1%` / `~51%` | `46.9–53.4 TFLOPS` (~50% of 102 TOPS peak; ternary unpack ALU + LDS staging) |
| **`FLASH_ATTN_EXT` (`D=256`, `kvsep`)** | 16 | **10.1 ms → ~380 ms** | `1.5%` / **`~38%`** | `~30 TFLOPS`; re-dequants entire `Q8_0` KV prefix per chunk (**Phase 4 target**) |
| **`MUL` (Hadamard sign-flip / gating)** | 159 | **24.90 ms** | `3.8%` | Pure VRAM BW; immediately follows `GLU` (**Phase 1 target**) |
| **`GLU` (`ffn_gate * silu(ffn_up)`)** | 64 | **22.36 ms** | `3.4%` | Pure VRAM BW (`17408 × 512` F32); immediately precedes `MUL` (**Phase 1 target**) |
| **`GATED_DELTA_NET`** | 48 | **22.43 ms** | `3.4%` | 512-token recurrence/WY chunking |
| **`CONT` (112) + `SSM_CONV_SILU` (48)** | 160 | **20.80 ms** | `3.2%` | GDN layout & replay bookkeeping (**Phase 2 target**) |
| **`MUL_MAT f32` (Hadamard 1024×1024)** | 255 | **~21.3 ms** | `3.2%` | Already `85–140 TFLOPS` — **saturated** |
| **`RMS_NORM_MUL` + `MUL_RESHAPE_MUL_MAT` + misc** | ~900 | **~37.8 ms** | `5.8%` | Small-op BW & dispatch |

### B. Target Speculative Verify Decode (`N=4`, `39.78 ms` GPU + `~6.6 ms` Draft Loop = `~46.4 ms`)

| Operator Group | Dispatches | Measured Time | Share (verify GPU) | Hardware Regime & RC7 Opportunity |
|---|---:|---:|---:|---|
| **`PTQ1_0` MMVQ (`mul_mat_vecq_ptq1_0`)** | 401 | **28.78 ms** | **72.3%** | **`~93%` of `293.6 GB/s` DRAM roofline** — **physically saturated** |
| **`CPY` (288) + `GET_ROWS` (193) + `CONT` (112)** | 593 | **2.36 ms** | **5.9%** | GDN speculative replay bookkeeping (**Phase 2 target**) |
| **`ctx_dft` host/Vulkan sync & logit download** | `d=4..5` | **~2.2–2.7 ms/cycle** | *(~4.5–5.5% wall)* | `256 KB–1 MB` F32 logit download + CPU argmax per draft token (**Phase 3 target**) |
| **`FLASH_ATTN_EXT` (`N=4`)** | 16 | **0.5 → 6.66 ms** | `1.3% → 14.8%` | Linear in `n_kv` |
| **`GATED_DELTA_NET`** | 48 | **0.89 ms** | `2.2%` | 48 layers × `18.5 µs` |
| **`RMS_NORM_MUL` + `MUL_MAT_VEC f32` + `MUL`** | 384 | **1.99 ms** | `5.0%` | Small dispatch/BW ops |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build happens strictly inside `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, new branch `exp/v4-rc7` branched cleanly from `570f2387f`). Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v4-rc7-clean`) using Vulkan SDK `glslc` and be transferred via `scp` with SHA-256 verification.
2. **GPU Maintenance Windows on URI:** Before any URI GPU benchmark or audit:
   - Stop `hermes-inference-model.service`, wait 2 s, confirm `card1` VRAM `< 500 MiB` (normally `~57 MiB`).
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service` and verifies `http://127.0.0.1:18180/health` returns `{"status":"ok"}`.
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `test_ptq1_op_audit` (otherwise `ggml_backend_vk_init(0)` targets the Ryzen 9 7900X iGPU `RAPHAEL_MENDOCINO`, not the RX 9060 XT).
3. **Thermal & Memory Ceiling:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB` (`>= 3.5 GiB` reserve on 16 GiB card).
4. **One Clean Variable Per Screening Step:** Screen each phase independently behind an explicit default-ON/OFF environment toggle against immutable RC6 (`releases/rc6-vulkan-bonsai`) using counterbalanced AB/BA pairs before stacking into the next phase. Retire immediately if a track fails its kill criterion.
5. **No Quality Regression:**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (3× back-to-back for final qual).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC6 baseline `11.0366 ± 0.4723`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on unconstrained prompts; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN multi-turn rollback parity and `61K` near-capacity needle `True` (target exact SHA-256 `b4e3662fae33e853`).
6. **GitHub Sanitization:** Never commit model weights, compiled binaries, private logs, credentials, or live Hermes configs (`config.yaml`, `run-model`, tokens, hashes).

---

## 3. Phased Execution Roadmap

### Phase 0 — Pre-Sprint Hygiene, Zero-Code `-ub 1024` Screen, & Live Hermes Audit
- **Objective:** Establish a clean `exp/v4-rc7` branch from `570f2387f`, verify zero-code operating-point wins, and measure real Hermes agentic latency before writing a single line of C++/GLSL.
- **Tasks:**
  1. Create branch `exp/v4-rc7` at `570f2387f` in `neon-bonsai-lab` (`git checkout -b exp/v4-rc7 570f2387f`).
  2. **Live Hermes non-destructive trace audit (zero downtime):** Inspect real Hermes/Librarian turn timings against `http://127.0.0.1:18180` (`reasoning_effort: ultra` vs. `medium`/`high` under `--reasoning auto`), prompt prefix-cache hit rate (`prompt_cache_routes` / `cache_n / prompt_n`), and compaction headroom below `65,536`. Document recommended Hermes config adjustments separately (no live config committed to GitHub).
  3. **Zero-code `-ub 1024` vs. `-ub 512` AB/BA screen on RC6 (short maintenance window):** Compare `-b 2048 -ub 1024` vs. `-b 2048 -ub 512` on `16K` cold, `61K` cold, and `2×64K` VRAM/throughput.
- **Exit Gate:** Branch `exp/v4-rc7` clean; `-ub` recommendation recorded (`keep 512` unless `-ub 1024` gains `>= +2%` prefill with `<= +256 MiB` VRAM); Hermes trace findings logged.

---

### Phase 1 (Track A — Prefill Bandwidth Fusion, Bit-Exact): Fused `GLU + MUL` (Hadamard Sign-Flip)
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/glu_swiglu.comp` (or `glu_*.comp` used by Bonsai FFN)
  - `ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp` (optional companion: fused sign-flip load into `quantize_q8_128_x4`)
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_can_fuse`, `ggml_vk_glu`, pipeline creation)
  - `ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `vulkan-shaders-gen.cpp`
- **Mechanism:**
  - Inspect exact op sequence in `qwen35.cpp` around `ffn_gate` / `ffn_up` / `prism.hadamard.1024` sign-flip `MUL` (`64` `GLU` dispatches = `22.36 ms`, `159` `MUL` dispatches = `24.90 ms` per 512-token chunk).
  - Add fused `GLU + MUL` (`GGML_VK_FUSE_GLU_MUL=1`, default ON) when `MUL` multiplies the `GLU` output elementwise by a 1D broadcast/matching sign-flip vector (zero intermediate `17408 × 512` F32 VRAM round-trip; saves `~4.6 GB` VRAM traffic/chunk).
  - If remaining `MUL` dispatches (`~95` non-GLU sign-flips before `PTQ1_0` projections) still exceed `10 ms/chunk`, evaluate fusing elementwise `MUL` directly into `quantize_q8_128_x4` (`GGML_VK_FUSE_MUL_Q8_128=1`).
- **Expected Gain:** **`-25 to -35 ms/chunk`** → **`+4% to +6%` prefill** (`16K` cold `715.9 → ~745–760 tok/s`, `61K` cold `101.4 s → ~96–98 s`), **bit-exact** (within FP32 rounding).
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` counterbalanced AB/BA `16K` cold prefill win over RC6, `<= 0.5%` decode delta, `150/150` GFX1200 audit PASS, `PPL <= 11.05`, bit-exact (`FUSE_GLU_MUL=1` vs. `0`).
  - **Kill:** Prefill gain `< +2.0%` or any decode/VRAM regression → revert cleanly.

---

### Phase 2 (Track B — Decode Overhead Reduction, Bit-Exact): Graph-Level GDN Replay Cleanup (`qwen35.cpp`)
- **Target Files:**
  - `src/models/qwen35.cpp` (GDN speculative replay graph construction)
  - `src/llama-memory-recurrent.cpp` / `src/llama-graph.cpp` (if replay metadata flags are needed)
- **Mechanism:**
  - Sprint 3's kernel-only `GDN_STATE_CPY` matcher failed (`0` hits) because `qwen35.cpp` emits multi-op `CPY` (`288 × 4.2 µs = 1.21 ms`), `GET_ROWS` (`193 × 3.5 µs = 0.67 ms`), and `CONT` (`112 × 4.3 µs = 0.48 ms`) subgraphs around `gated_delta_net` (`2.36 ms/step` total).
  - **Sub-step 2a (Chunked prefill skip):** When `n_tokens > 8` (chunked prefill, no speculative rollback possible), skip writing per-token speculative replay buffers (`store_inputs(k, v, g, b)`), eliminating `192` `CPY` + `192` `GET_ROWS` per prefill chunk.
  - **Sub-step 2b (Decode copy reduction):** Audit why `288` `CPY`s and `112` `CONT`s fire on `N=1..5` decode in `qwen35.cpp` (e.g., redundant `ggml_cont` on already-contiguous views, `new_state -> state_dst` in-place write when `state_dst` is dedicated, or packing `k/v/g/b` replay saves cleanly) behind `BONSAI_GDN_REPLAY_OPT=1` (default ON).
- **Expected Gain:** **`-1.0 to -1.5 ms/step`** → **`+2.0% to +3.5%` decode** (`core5_gm` `90.9 → ~93–94 tok/s`, `2×64K` `92.1 → ~94.5–95.5 tok/s`) + **`+1.5%` prefill**, **100% bit-exact**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.5%` counterbalanced AB/BA `core5_gm` or `2×64K` decode win over Phase 1 / RC6, `100%` golden SHA-256 parity vs. RC6, **`4/4` stateful GDN rollback parity**, `T=0.8` `TV=0.0 / JSD=0.0`.
  - **Kill:** Any rollback mismatch (immediate stop) or decode gain `< +1.0%` → revert cleanly.

---

### Phase 3 (Track C — Draft Loop Latency): GPU-Side `ARGMAX` (`backend_sampling`) & `ctx_dft` Sync Reduction
- **Target Files:**
  - `common/speculative.cpp`
  - `src/llama-context.cpp`
  - `tools/server/server-context.cpp`
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (verify `GGML_OP_ARGMAX` / command-buffer submission path)
- **Mechanism:**
  - Each `d=4..5` verify cycle runs `ctx_dft` sequentially `d` times (`~1.66 ms/step`), spending **`~0.55 ms/step` (`~2.2–2.7 ms/cycle`)** on host/Vulkan synchronization, downloading `256 KB` (`64K`)–`1 MB` (`248K`) of F32 logits to host memory, and scanning them on CPU.
  - **Sub-step 3a:** Profile exact per-step `ctx_dft` wall time vs. GPU kernel time (`llama_decode` vs. `llama_get_logits` vs. `common_sampler_sample`) to separate PCIe download, CPU argmax, and Vulkan fence stalls.
  - **Sub-step 3b:** For grammar-free greedy / low-`T` draft steps (or `argmax` proposal when target still performs exact Leviathan verification against target logits), dispatch Vulkan `GGML_OP_ARGMAX` inside the `ctx_dft` graph so only a 4-byte `int32` token ID crosses PCIe instead of `256 KB–1 MB` of F32 logits (`BONSAI_DRAFT_GPU_ARGMAX=1`, default ON).
  - **Important correctness invariant:** Target verification (`llama_decode` on `ctx_tgt`) continues to run exact Leviathan acceptance/rejection against the unmodified target distribution — stochastic `T=0.8` parity (`TV=0.0 / JSD=0.0`) and grammar masking (`20/20` valid JSON) MUST remain 100% intact.
- **Expected Gain:** **`-0.8 to -1.8 ms/cycle`** → **`+2.0% to +4.0%` decode** (strongest on grammar-free `d=4`, `248K` multilingual fallback, and `2×64K`).
- **Pass / Kill Gate:**
  - **Pass:** `>= +1.5%` counterbalanced AB/BA decode win, `TV = 0.000000 / JSD = 0.000000` (`30/30` seeds at `T=0.8`), `20/20` valid JSON on `grammar_T08`, `4/4` GDN rollback parity.
  - **Kill:** Any stochastic distribution shift (`TV > 0` or `JSD > 0` on unconstrained `T=0.8`) or decode gain `< +1.0%` → revert cleanly.

---

### Phase 4 (Track D — Conditional Long-Context `61K` Boost): `FLASH_ATTN_EXT` Incremental KV Dequant (`D=256`)
- **Go / No-Go Check:** Run ONLY if Phases 1–3 are clean and `61K` cold prefill is still `> 95 s` (and `2×64K` VRAM has `>= 4.0 GiB` headroom).
- **Target Files:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_flash_attn_ext`, `use_dequant_kv`), `flash_attn_cm1.comp`
- **Mechanism:** Eliminate `O(N^2)` repeated full-prefix `Q8_0 → FP16` KV scratch dequantization across 512-token chunks (`118` chunks at `61K`) via either incremental slice updates in a bounded persistent scratch buffer or direct `Q8_0` coopmat loading for `D=256`.
- **Expected Gain:** **`+5% to +12%` at `32K–61K` cold prefill** (`-5 to -12 s` on `61K`, pushing `61K` toward `~88–92 s`).
- **Pass / Kill Gate:**
  - **Pass:** `>= +4%` on `61K` cold prefill, `2×64K` steady-state VRAM `<= 12,500 MiB`, `61K` needle `True` + exact SHA-256, zero `PPL` regression.
  - **Kill:** Exceeds VRAM ceiling or `< +3%` `61K` gain → retire cleanly.

---

### Phase 5 — Final Clean Build, Full RC7 Qualification, Immutable Promotion, Live Cutover, & GitHub Publish
1. **Clean Commit & Build (`neon-bonsai-lab`):**
   - Commit only surviving, passing tracks on `exp/v4-rc7`.
   - Export incremental patch (`04-rc6-to-rc7-<sha>.patch`) and cumulative patch (`rc4-to-rc7-<sha>.patch`).
   - Fresh, cache-disabled Ninja build: `~/workspace/bonsai-optimization/build/v4-rc7-clean` (Vulkan SDK `glslc`, zero warnings).
   - Transfer tarball via `scp` with SHA-256 verification to `campaign_v4/staging/v4-rc7-final-<ts>`.
2. **Full Qualification Suite on URI (`campaign_v4/rc7_final_qual/`):**
   - `GGML_VK_VISIBLE_DEVICES=1` `test_ptq1_op_audit`: 3× back-to-back RC7 (`450/450 PASSED`, `5x_rep_diff = 0.000000`).
   - 4 counterbalanced AB/BA pairs vs. immutable **RC6 (`570f2387f`)** (`1×64K` + `16K` cold/cached + `2×64K`).
   - 2 counterbalanced AB/BA pairs vs. immutable **Frozen RC4 (`086933edd`)**.
   - `61K` near-capacity comparison (RC6 vs. RC7, `needle=True`, exact SHA-256, VRAM/junction telemetry).
   - `T=0.8` stochastic parity (`30/30` seeds, `TV=0.0, JSD=0.0`), `20/20` valid JSON `grammar_T08`, `d=5` grammar bit-exact check, `4/4` stateful GDN rollback parity, and `c=512` 20-chunk perplexity (`<= 11.067`).
3. **Immutable Promotion & Live Hermes Cutover (Only If All Gates Pass):**
   - Promote read-only `releases/rc7-vulkan-bonsai` (`dr-xr-xr-x`) + `config/rc7_freeze.json` (preserving RC4, RC5.1, and RC6 untouched).
   - Back up live Hermes `run-model` (`run-model.rc6.bak`) and `profile/config.yaml` (`config.yaml.rc6.bak`), update to `bonsai-rc7`, restart `hermes-inference-model.service`, and verify `/health`, `/props`, VRAM, reasoning `auto`, and strict JSON `d=5`.
4. **Direct SSH GitHub Publish:**
   - Add sanitized `docs/RC7-QUALIFICATION-<date>.md`, `rc7-handoff/` (README, patches, portable profiles, freeze manifest, `MANIFEST.sha256`), and updated `README.md` + `docs/HANDOFF.md` in local clone `repo/`.
   - Run sanitization grep (zero secrets, zero private paths, zero binaries), commit cleanly, and push directly via SSH deploy key to `git@github.com:anpao47/URI-bonsai-2.5.git` (`main`).

---

## 4. Target Milestone Summary (RC6 → RC7 Cumulative Potential)

| Phase | Track | Primary Target | Expected Gain vs. RC6 | Risk |
|---:|---|---|---|---|
| **0** | Hermes trace + `-ub 1024` screen | Real UX + cold prefill | `20–40%` real task wall (UX) + `0–3%` prefill | Zero |
| **1** | Fused `GLU + MUL` (sign-flip) | Prefill (`16K`, `61K`) | **`+4% to +6%` prefill** (bit-exact) | Low |
| **2** | Graph-level GDN replay cleanup | Decode (`1×64K`, `2×64K`) | **`+2% to +3.5%` decode** (bit-exact) | Medium |
| **3** | Draft-loop GPU `ARGMAX` + sync | Decode (`core5`, `d=5`, `248K`) | **`+2% to +4%` decode** | Medium |
| **4** | `FLASH_ATTN_EXT` incremental KV *(cond.)* | `32K–61K` cold prefill | **`+5% to +12%` at `61K`** (`-5 to -12 s`) | Medium-High |
| **5** | Clean qual + immutable cutover + SSH push | Production release | Verified immutable **RC7** | Low |

### Explicitly Retired / Do Not Re-Attempt
- `PTQ1_0` decode MMVQ (`~93%` DRAM BW saturated; `VECB`, `NUM_ROWS=2`, 16-lane sub-warp all regressed).
- `1024×1024` Hadamard FP16 WMMA (`85–140 TFLOPS`, saturated).
- `WM=64` / `32×64` / `64×32` / `64×64` `Q8_128` tile shapes (all lost to `32×32 BS=512` + `h`-outer).
- Narrow kernel-only `GDN_STATE_CPY` 12-binding matcher (`0` hits + `-0.85%` `2×64K` dip).
- Lossy `< q8_0` KV cache (`q4_0`) or lossy speculative rejection.
