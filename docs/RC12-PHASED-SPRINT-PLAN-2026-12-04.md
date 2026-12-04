# Sprint 9 (RC12) Phased Optimization Plan & Handoff — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC11 (`bfcac5ab519ab7e7ef89ed7c0d4befeb75e1e7ee`, tree `3ab07158d7c3991a3e594fceecf8da480377769f`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-04
- **Immutable References (Never Modify):**
  - **RC11:** `releases/rc11-vulkan-bonsai` (`bfcac5ab5`, `config/rc11_freeze.json`) — current live Hermes baseline (`2×64K`, `--reasoning auto`, `--slot-prompt-similarity 0.05`, alias `bonsai-rc11`, steady-state VRAM `11,481 / 16,304 MiB`)
  - **RC10:** `releases/rc10-vulkan-bonsai` (`dcc1bfd7c`, `config/rc10_freeze.json`)
  - **RC9:** `releases/rc9-vulkan-bonsai` (`ced1860b5`, `config/rc9_freeze.json`)
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Model Checkpoint:** `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab (`DVM2` nested):** `config/draft_vocab/draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Post-RC11 Dual-Suite Baseline & Remaining Roofline Headroom

Across Sprints 1–8 (`RC4 → RC11`), we drove `16K` cold prefill **`+85.6%`** (`559.9 → 1,039.7 tok/s`), `61K` near-capacity prefill **`+89.8%` / `-61.4 s`** (`129.86 → 68.44 s`), `2×64K` concurrent decode **`+49.4%`** (`82.0 → 122.4 tok/s`), `16K` cached decode **`+30.5%`** (`70.4 → 91.7 tok/s`), and `core5_gm` **`+13.0%`** (`87.1 → 97.6 tok/s`) with `450/450` op-audit, `PPL = 11.0366`, and `TV = 0 / JSD = 0`.

Raw matmul kernels are now close to the RX 9060 XT (`gfx1200`) hardware roofline (`MUL_MAT_ptq1_0` prefill at `72–81 TFLOPS` of `102.6 TOPS`; `M=1` decode matvec at `~228 GB/s` of `~280 GB/s` DRAM BW). Sprint 8 also definitively retired three saturated ideas (decode `gate+up+SwiGLU` fusion, naive `ctx_dft` vocab/conf-stop tweaks, and mixed-contention prompt sub-chunking).

**Sprint 9 (RC12)** targets the **four genuinely unexploited bottlenecks** exposed by RC11's dual-suite qualification and Bench v2 telemetry:

| Suite & Workload | RC11 (`bfcac5ab5`) Measured | Measured Bottleneck / Root Cause | RC12 Target Track |
|---|---:|---|---|
| **Legacy `2×64K` / Bench v2 `2×16K` conc** | `122.42` / `72.84 tok/s` (`59.9 ms/cyc`) | `ggml_vk_flash_attn` hard-gates `gqa_q_batch` at `N <= 8`, causing `2×64K d=4/5` (`M=10..12`) to drop `129.2 → 105.4 tok/s` | **RC12a Phase 1** (`gqa_q_batch` for `N <= 16` + `conc2 d=4` re-screen) |
| **Bench v2 `16K` / `48K` cached 256-tok & `core5`** | `61.09` (`42.1 ms/cyc`) / `50.75` (`49.7 ms/cyc`) / `97.56 tok/s` | `~10–14 ms/cyc` (`25–30%` of decode!) spent outside target verify in per-cycle 48-layer GDN `ckpt.update_tgt`/`load_tgt` copies + `ctx_dft` draft re-eval (`TAG_SPEC_AVOID_DRAFT_REEVAL`) | **RC12a Phase 2** (Zero-copy/fast GDN speculative rollback & skip redundant `ctx_dft` re-eval) |
| **Bench v2 `48K` cached decode (`52.8K` KV)** | `50.75 tok/s` (`49.7 ms/cyc`, `+7.6 ms` vs `16K`) | `16` attention layers read `~1.83 GB` of `q8_0` KV per verify step (100% KV DRAM-BW bound); decode FA unaligned 34B `block_q8_0` loads + optional `-ctv q4_0` headroom | **RC12b Phase 3** (Vectorized RDNA4 decode FA + conditional `-ctk q8_0 -ctv q4_0` screen) |
| **Legacy `61K` / Bench v2 `48K` / `16K` prefill** | `68.44 s` (`882.8`) / `59.89 s` (`892.2`) / `15.30 s` (`1,039.7`) | `GATED_DELTA_NET` (`48` layers, `~23 ms/chunk` = `~5.1%` of every 512-tok chunk) + `fl_store_v()` bit-transpose in `flash_attn_cm1_flip_q8k.comp` (`44.6` vs `68.4 TFLOPS` mixed roofline) | **RC12b Phase 4** (Chunked `coopmat1` GDN prefill & pre-transposed FP16 `V` for FA V2) |
| **Cached-turn TTFT (`16K` / `48K`)** | `377.6 ms` / `463.4 ms` | Checkpoint restore (`load_tgt` across 48 GDN layers) + `~86` new tokens | **Phase 0 & RC12a Phase 2** |
| **Telemetry (`2×64K` Legacy / Bench v2)** | Peak VRAM `11,477.7` / `11,753.8 MiB`, Junction `94.0 °C` | `> 4.5 GiB` VRAM headroom under `12,800 MiB` ceiling | Maintained throughout RC12 |

---

## 2. Hard Invariants & Operating Rules (All Phases)

1. **Build Hygiene:** Every source edit and build runs strictly inside `neon-bonsai-lab` (`worktrees/v2-opt`, new branch `exp/v9-rc12` branched cleanly from immutable RC11 `bfcac5ab5`). Every CMake configure MUST explicitly pass `-DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc` (never distro `/bin/glslc`) and verify zero shader warnings. Final qualification artifacts MUST come from a fresh, cache-disabled Ninja directory (`build/v9-rc12-clean`, `-DGGML_CCACHE=OFF`, `ninja -j4`) transferred via `tar`/SSH with full SHA-256 verification.
2. **GPU Maintenance Windows on URI (With Runtime-PM Guard):** Before any URI GPU benchmark or op-audit:
   - Open a hold fd on the render node (`exec 7</dev/dri/renderD128`) **before** stopping Hermes and keep it open until **after** Hermes restarts healthy, preventing `amdgpu` headless PCIe runtime-PM suspend/resume PSP timeouts (`-62`).
   - Stop `hermes-inference-model.service`, `pkill -x llama-server` (never `pkill -f` matching wrapper args), wait 2 s, confirm `card1` idle VRAM `< 500 MiB` and `runtime_status=active`.
   - Install a shell `trap ... EXIT` that **always** restarts `hermes-inference-model.service`, polls `http://127.0.0.1:18180/health` for `{"status":"ok"}`, and closes fd `7`.
   - Always pass **`GGML_VK_VISIBLE_DEVICES=1`** when running `tools_audit/test_ptq1_op_audit`.
3. **Thermal & Memory Ceilings:** Abort immediately if `junction >= 101 °C` or `2×64K` peak VRAM exceeds `12,800 MiB`.
4. **Dual-Suite Screening (One Clean Variable Per Step):** Screen each phase behind an explicit default-ON environment toggle against immutable RC11 (`releases/rc11-vulkan-bonsai`) or the prior passing phase using counterbalanced AB/BA pairs on both the legacy suite (`core5_gm`, `2×64K`, `16K`, `61K`) and **Bench v2** (`bench_v2.py --mode ab --base-sim 0.05 --cand-sim 0.05`). Enforce kill gates immediately — never stack unverified changes.
5. **No Quality Regression (Strict 10/10 Parity Standard):**
   - Op-level audit (`GGML_VK_VISIBLE_DEVICES=1`): `150/150 PASSED (0 FAILED)`, `5x_rep_diff = 0.000000` (`3× = 450/450` for final qualification).
   - Perplexity (`c=512`, 20 chunks, `q8_0` KV): `<= 11.067` (RC11 baseline `11.0366 ± 0.4723`; target `<= 11.05`).
   - `T=0.8` stochastic parity vs. `d=0`: `TV = 0.000000, JSD = 0.000000` (`30/30` exact seeds on `color_word`, `digit_pick`, `fruit_pick`; `20/20` valid JSON on `grammar_T08`).
   - `4/4` stateful GDN 4-turn rollback parity, `3/3` bit-exact `grammar_d5`, `4/4` exact golden RC4 SHA-256 pairs (all 8 single + 2-slot cases), and `100%` needle recall (`61K` exact SHA `b4e3662fae33e853` + Bench v2 `16K`/`12K`/`48K` needles + `100%` Hermes tool-call validity).
   - Non-regression budget on orthogonal metrics: `<= 0.5%` decode dip on prefill-only phases, `<= 0.5%` prefill dip on decode-only phases.
6. **Immutable Releases & GitHub Sanitization:** Never modify `releases/rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, `rc9`, `rc10`, or `rc11`. Never commit model weights, compiled binaries, private logs, credentials, local home-directory paths, usernames, Tailscale/private IPs, or live Hermes configs.

---

## 3. Phased Execution Roadmap — RC12a (Phases 0–2) + RC12b (Phases 3–4) + Conditional Phase 5 + Release (Phase 6)

### Phase 0 — Pre-Sprint Hygiene & Four Targeted RC12 Micro-Profiles
- **Objective:** Branch `exp/v9-rc12` cleanly from RC11 (`bfcac5ab5`) and measure exact ms/bandwidth breakdowns for Phases 1–4 before writing kernel or server code.
- **Tasks:**
  1. In `neon-bonsai-lab`, create branch `exp/v9-rc12` at `bfcac5ab5` (`git checkout -b exp/v9-rc12 bfcac5ab5`).
  2. **Profile 1 — MTP `~13.7 ms/cycle` & Cached-Turn TTFT (`378–463 ms`) Breakdown on RC11:** Instrument/profile wall-clock breakdown inside `server-context.cpp` (`common_speculative_draft`, `ckpt.update_tgt`, `ckpt.load_tgt`, `ckpt.load_dft`, `ctx_dft` re-eval, `llama_decode` target verify, host sync) on `1×` (`0K`/`16K`/`48K`) and `2×16K` cached decode, plus Turn 2/3 cached TTFT (`16K` `378 ms`, `48K` `463 ms`).
  3. **Profile 2 — `FLASH_ATTN_EXT` `N = 6, 8, 10, 12, 16` `gqa_q_batch` Cliff on RC11:** Run `llama-bench` with `GGML_VK_PERF_LOGGER=1` at `d = 0, 16384, 49152` and `p = 6, 8, 10, 12, 16` (`n = 0`) to quantify the exact latency jump when `N` crosses `8`.
  4. **Profile 3 — Decode `FLASH_ATTN_EXT` (`M=1..8`, `KV=16K/48K`) Effective DRAM BW & Zero-Code `-ctk q8_0 -ctv q4_0` Screen:** Compute achieved GB/s for decode FA at `16K` and `48K` (`RADV_DEBUG=shaders` ACO ISA for `flash_attn_cm1` decode), and run a zero-code screen of `-ctk q8_0 -ctv q4_0` on RC11 (`PPL c=512` & `c=2048`, `61K` & `48K` needle/SHA, `48K` cached decode tok/s, and VRAM).
  5. **Profile 4 — `GATED_DELTA_NET` (`M=512`, 48 layers) & `dequant_q8_0_transpose` (V) Prefill Profile:** Measure exact ms/chunk and ACO ISA for `GATED_DELTA_NET` (`ssm_scan` / `gated_delta_net.comp`) and `dequant_q8_0_transpose` + `fl_store_v` inside `flash_attn_cm1_flip_q8k.comp` at `M=512, KV=49664`.
- **Exit Gate:** `exp/v9-rc12` clean; `campaign_v9/phase0_profile/phase0_report.json` saved with all 4 profiles and explicit Go/No-Go numbers for Phases 1–4.

---

### Phase 1 (RC12a Track 1 — Concurrent `2×64K` Breakthrough): Extend `gqa_q_batch` to `N <= 16` & Re-Screen `2×64K d=4`
- **Go / No-Go Check:** Run if Phase 0 confirms `FLASH_ATTN_EXT` `N = 10..12` drops `>= 30%` vs `N = 8` due to the `N <= 8` `gqa_q_batch` gate.
- **Target Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (extend chunked `gqa_q_batch` path from `N <= 8` to `N <= 16` with proper `p.ne2` / chunk bounds for `D=256 q8_0`)
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp` (verify chunked `gqa_q_batch` indexing & bounds for `N = 9..16`)
  - `tools/server/server-context.cpp` (conditional `LLAMA_MTP_CONC2_CAP` re-screen `3 → 4` once `M=10` FA cliff is gone)
- **Env Toggle:** `GGML_VK_FA_GQA_N16=1` (default ON; `=0` reverts cleanly to RC11 `N <= 8`)
- **Expected Gain:** Eliminates the `M=10..12` FA verify cliff (**`-35% to -55%` on `N=10..12` FA at `16K`/`48K`**), unlocking **`+5% to +12%` on `2×64K` and Bench v2 `conc_2x64k_16k`** if `d=4` becomes net-positive.
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` AB/BA win on `2×64K` OR Bench v2 `conc_2x64k_16k` (`<= 0.5%` single-prompt dip), `150/150` audit, `100%` golden RC4 SHA parity, `TV=0/JSD=0` (`30/30`), `4/4` GDN rollback.
  - **Kill:** `< +2.0%` across concurrent targets or any SHA/GDN regression → revert cleanly.

---

### Phase 2 (RC12a Track 2 — Primary All-Workload Decode & Multi-Turn Latency Win): Fast GPU GDN Speculative Rollback & Avoid `ctx_dft` Draft Re-Eval
- **Go / No-Go Check:** Grounded in Phase 0 Profile 1 (run if `ckpt.update_tgt`/`load_tgt` + `ctx_dft` re-eval accounts for `>= 4.0 ms/cycle` on `16K`/`48K` decode or `>= 100 ms` on cached-turn TTFT).
- **Target Files:**
  - `tools/server/server-context.cpp`, `common/speculative.cpp`, `src/llama-memory-recurrent.cpp` / `src/llama-memory-hybrid.cpp`
- **Env Toggle:** `LLAMA_MTP_FAST_SPEC=1` (default ON; `=0` reverts cleanly to RC11 checkpointing & draft re-eval)
- **Mechanism:**
  - **Sub-step 2a (Eliminate CPU round-trips / full-buffer copies in GDN speculative rollback):** Replace per-cycle full host/device `ckpt.update_tgt` / `ckpt.load_tgt` state copies across 48 GDN layers with a lightweight **device-side ring/slot snapshot** (or copy only on rejection instead of every step; zero host sync when all or prefix draft tokens match).
  - **Sub-step 2b (Skip redundant `ctx_dft` draft re-evaluation — `TAG_SPEC_AVOID_DRAFT_REEVAL`):** Keep accepted prefix states in `ctx_dft` instead of unconditionally rolling back `ctx_dft` to `ckpt.pos_max` and re-decoding accepted tokens every cycle.
  - **Sub-step 2c (Cached-turn checkpoint restore audit):** If Phase 0 shows `load_tgt` dominates the `378–463 ms` cached-turn TTFT, avoid redundant staging copies during slot checkpoint restore.
- **Expected Gain:** **`+8% to +16%` across `core5_gm` (`97.6 → ~105–112 tok/s`), Bench v2 `16K` cached (`61.1 → ~67–72 tok/s`), `48K` cached (`50.8 → ~55–59 tok/s`), and `2×16K` (`72.8 → ~80–85 tok/s`)**, plus **`-30% to -50%` cached-turn TTFT** — **100% bit-exact!**
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` AB/BA win on `core5_gm` OR Bench v2 `ctx16k_cached_256` / `conc_2x64k_16k` (`<= 0.5%` prefill dip), `150/150` audit, `100%` golden RC4 SHA parity, `TV=0/JSD=0` (`30/30`), `20/20` grammar, `4/4` GDN rollback (plus an **extended 8-turn GDN rollback + partial-rejection stress test**!).
  - **Kill:** `< +2.0%` across decode targets OR any 1-token GDN state mismatch under rejection → revert cleanly.

---

### Phase 3 (RC12b Track 3 — Long-Context Decode KV Bandwidth): Vectorized RDNA4 Decode `FLASH_ATTN_EXT` + Conditional `-ctv q4_0` Profile
- **Go / No-Go Check:** Grounded in Phase 0 Profile 3 (run kernel optimization if decode FA at `48K` achieves `< 210 GB/s` effective DRAM BW; evaluate `-ctv q4_0` only if Phase 0 zero-code screen clears `PPL <= 11.067` AND `100%` `61K`/`48K` needle recall).
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp`, `flash_attn_dequant.glsl`, `ggml-vulkan.cpp`
- **Env Toggle:** `GGML_VK_FA_RDNA4_DEC_V2=1` (default ON; `=0` reverts cleanly to RC11 decode FA)
- **Mechanism:**
  - Optimize RDNA4 decode `FLASH_ATTN_EXT` (`M = 1..16`, `KV >= 8192`, `D=256 q8_0`) for coalesced global loads, optimal `split_k` (`sk_mult`) across 32 CUs on `RX 9060 XT`, and zero VGPR spills.
  - Separately document/gate `-ctk q8_0 -ctv q4_0` (as an optional high-capacity/long-context profile or default *only* if `PPL <= 11.05`, `100%` needle at `16K`/`48K`/`61K`, and `>= +5%` `48K` cached decode gain with zero quality degradation).
- **Expected Gain:** **`+6% to +14%` on Bench v2 `48K` cached decode (`50.8 → ~54–58+ tok/s`)** and **`+3% to +7%` on `16K` cached decode**.
- **Pass / Kill Gate:**
  - **Pass:** `>= +3.0%` AB/BA win on Bench v2 `ctx48k_cached_256` (`<= 0.5%` prefill/short-decode dip), `150/150` audit, `PPL <= 11.05`, `100%` `61K`/`48K`/`16K` needle recall, `4/4` GDN rollback.
  - **Kill:** `< +2.0%` on `48K` cached decode or any PPL/needle/audit regression → revert cleanly.

---

### Phase 4 (RC12b Track 4 — Conditional Prefill Speedup): Chunked `coopmat1` `GATED_DELTA_NET` Prefill & Pre-Transposed FP16 `V` for FA V2
- **Go / No-Go Check:** Run **only** if Phase 0 Profile 4 confirms `>= 12 ms/chunk` (`>= 2.5%` of `M=512` chunk) combined headroom across `GATED_DELTA_NET` (48 layers) + `fl_store_v()` bit-transpose in `flash_attn_cm1_flip_q8k.comp`.
- **Target Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp` (or chunked WY/GDN `coopmat1` prefill variant, `GGML_VK_GDN_CM1=1`)
  - `ggml/src/ggml-vulkan/vulkan-shaders/dequant_q8_0.comp` + `flash_attn_cm1_flip_q8k.comp` (pre-transposed `[256_d, 32_c]` FP16 V tiles eliminating 8-iteration bit-shift/pack `fl_store_v()`, `GGML_VK_FA_V_PRETRANS=1`)
- **Expected Gain:** **`+2% to +5%` across `16K`, `48K`, and `61K` prefill** (`61K` `68.4 s → ~64–66 s`, `16K` `1,040 → ~1,070+ tok/s`).
- **Pass / Kill Gate:**
  - **Pass:** `>= +2.0%` AB/BA win on `16K` cold prefill OR `>= +2.5%` on `61K` TTFT (`<= 0.5%` decode dip), `150/150` audit, `PPL <= 11.05`, `4/4` GDN rollback, `100%` needle.
  - **Kill:** `< +1.5%` prefill gain or any GDN/needle/PPL regression → revert cleanly.

---

### Phase 5 (Optional / Conditional — Only If Phases 1–2 Leave `tok_per_cycle < 3.0`): 2-Branch MTP Tree Speculation
- **Go / No-Go Check:** Only attempt if Phase 1 unlocked `N <= 16` GQA cleanly AND Phase 2 already delivered clean fast GDN rollback. Test a lightweight top-2 branch at step 0 (`M = 7..9` verify) with strict exact-rejection sampling (`TV = 0 / JSD = 0` at `T = 0.8`).
- **Pass / Kill Gate:** `>= +5.0%` on Bench v2 `16K`/`48K` sustained prose decode (`tok_per_cycle` `+15%`), `TV=0/JSD=0` (`30/30`), `4/4` GDN rollback; else revert cleanly.

---

### Phase 6 — Clean Ninja Build (`v9-rc12-clean`), Dual-Suite Qualification, Immutable Promotion, Live Cutover, & Sanitized SSH Publish
1. **Final Commit & Patches (`neon-bonsai-lab`):**
   - Commit clean RC12 state on `exp/v9-rc12`.
   - Export clean `git diff` patches (NO email headers): `patches_v9/09-rc11-to-rc12-<short>.patch` (`bfcac5ab5..HEAD`) and `patches_v9/rc4-to-rc12-<short>.patch` (`086933edd..HEAD`).
2. **Fresh Cache-Disabled Ninja Build (`neon-bonsai-lab`):**
   - Build `build/v9-rc12-clean` with `-DGGML_CCACHE=OFF -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DVulkan_GLSLC_EXECUTABLE=<vulkan-sdk>/x86_64/bin/glslc` and `ninja -j4 llama-server llama-bench llama-perplexity llama-cli`. Verify zero shader warnings.
   - Transfer all 15 artifacts + symlinks via `tar`/SSH to URI `campaign_v9/staging/v9-rc12-final-<short>` with full SHA-256 verification.
3. **Full Dual-Suite Qualification on URI (inside `exec 7</dev/dri/renderD128` + `trap restore_hermes EXIT`):**
   - **Legacy Suite (`campaign_v9/qualify_rc12.py`):** `3×` back-to-back `tools_audit/test_ptq1_op_audit` (`GGML_VK_VISIBLE_DEVICES=1`, `450/450 PASSED`, `5x_rep_diff == 0.000000`) + `4` counterbalanced AB/BA pairs vs. immutable **RC11** + `2` pairs vs. immutable **Frozen RC4** + `2` counterbalanced pairs `61K` near-capacity vs. **RC11** (`needle = True`, `SHA = b4e3662fae33e853`) + `T=0.8` `TV=0/JSD=0` (`30/30` seeds) + `20/20` `grammar_T08` + `3/3` bit-exact `grammar_d5` + `4/4` GDN 4-turn rollback + `PPL <= 11.067`.
   - **Bench v2 Suite (`bench_v2/bench_v2.py --mode ab --pairs 2`):** Full 48K block comparing immutable RC11 (`--base-sim 0.05`) vs. RC12 (`--cand-sim 0.05`), verifying `100%` needle/tool validity, peak VRAM `<= 12,800 MiB`, peak junction `< 101 °C`.
4. **Immutable Promotion on URI:**
   - Promote verified 15-file build to `releases/rc12-vulkan-bonsai` (`chmod -R a-w`), write `config/rc12_freeze.json` (`chmod 0444`). Verify `rc4..rc11` untouched.
5. **Live Hermes Cutover (`bonsai-rc12`):**
   - Back up `run-model` → `run-model.rc11.bak` and `profile/config.yaml` → `config.yaml.rc11.bak`.
   - Update URI case to `releases/rc12-vulkan-bonsai`, `bonsai-rc12`, `config/rc12_freeze.json`, `<short_commit>`.
   - Restart `hermes-inference-model.service` (holding render fd `7` across restart), verify `/health`, `/props`, live VRAM `<= 12,800 MiB`, `--reasoning auto`, `enable_thinking: false`, strict JSON schema, and all 3 Hermes user services `active`.
6. **Sanitized GitHub Release (`anpao47/URI-bonsai-2.5` `main` via direct SSH):**
   - Add `rc12-handoff/` (`README.md`, `patches/`, `profiles/rc12_profiles.env`, `profiles/rc12_freeze.json`, `MANIFEST.sha256`), `docs/RC12-QUALIFICATION-2026-12-04.md`, and update `README.md` & `docs/HANDOFF.md`.
   - Run strict sanitization scan (zero local home paths, zero usernames, zero IPs/credentials/binaries) and push via `git push origin main`.
