# Ternary Bonsai 2.5 27B — RC5.1 (`ab1b52a03`) Qualification Report

- **Date:** 2026-12-03
- **Inference Host:** `URI` (AMD Radeon RX 9060 XT 16 GiB `gfx1200`, Ryzen 9 7900X, Mesa RADV)
- **Build Host:** `neon-bonsai-lab` (clean worktree `~/workspace/bonsai-optimization/worktrees/v2-opt`, branch `exp/v2-opt`, fresh clean Ninja build `build/v2-rc51-clean` with Vulkan SDK `glslc`)
- **Upstream Base:** `llama.cpp` b12760 (`d9dae03443bd8cae19b2ecd75d5da316b0b238e7`)
- **Immutable Frozen RC4 Base:** `086933edd77aa4d1214d9fb3c499b4e3182abc5a` (tree `e351ae9ce84b343ba10a77047f46e7ee22c38f3b`)
- **Sprint 1 — RC5 Commit:** `76f7ba73fcb9b46aab99b4b8b3273a6ed146d04d` (tree `0b392439e7a16a3162974f0ec5b098ee4c318708`, `10 files changed, +228/-28` vs. RC4)
- **Sprint 2 — Final RC5.1 Commit:** `ab1b52a035d280565c27fda90f87068b198eca02` (tree `b1450bc6f033ff695f83a9390d792e458838be3b`, `5 files changed, +192/-18` vs. RC5; **`13 files changed, +420/-46`** cumulative vs. RC4)
- **Model:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)

---

## 1. Complete Optimization Stack (RC4 `086933edd` → RC5.1 `ab1b52a03`)

### Sprint 1 — RC5 (`76f7ba73f`)
1. **RDNA 4 Per-`N` Wave32 (`N >= 4`) + Single-Pass `CG <= 6` for `PTQ1_0`** (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `GGML_VK_PTQ1_W32_MIN_N=4`, `GGML_VK_PTQ1_CG_MAX=6`): uses Wave32 for speculative verify batches (`M = 4..6`) to avoid VGPR spilling and single-pass `CG <= 6` so `2×64K` `d2d2` (`M = 6`) runs without splitting, while retaining Wave64 for small `N = 1..3`.
2. **Multi-Column `MUL_MAT_ADD` Fusion** (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `GGML_VK_FUSE_MMV_ADD_MULTI=1`): eliminates 128 residual `ADD` dispatches per decode step across `M = 2..8`.
3. **K/V-Only Single-Layer Draft Catch-Up** (`src/models/qwen35.cpp`, `BONSAI_DRAFT_KV_ONLY=1`): skips redundant `blk.64` Q/O/FFN/LM-head compute on intermediate catch-up positions (`n_tokens > 1`), eliminating ~88–89% of MTP draft catch-up cost during prefill and multi-token verification.
4. **Unified Prefix-Nested `DVM2` Draft Vocabulary (`64K ⊂ 128K ⊂ 248K`) + Per-Slot O(1) Online Promotion** (`src/llama-model.cpp`, `src/llama-context.cpp`, `tools/server/server-context.cpp`, `common/sampling.cpp`): zero-copy `ggml_view_2d` 64K view inside the 128K table, instant per-slot promotion to `128K` on 2nd `>64K` token or `248K` on any `>128K` token, `>= 12K` context full-vocab rule, zero graph reallocation, and zero extra VRAM vs. 128K.
5. **Adaptive MTP v4** (`tools/server/server-context.cpp`): raises `2×64K` concurrent draft cap `1 → 2` (`M = 6` single-pass Wave32), auto-capping to `1` at `>= 32K` context.

### Sprint 2 — RC5.1 (`ab1b52a03`)
6. **RDNA 4 `PTQ1_0` INT8 WMMA Prefill (`matmul_ptq1_0_q8_1_cm1`)** (`mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl`, `vulkan-shaders-gen.cpp`, `ggml-vulkan.cpp`, `GGML_VK_PTQ1_CM1_INT=1`):
   - Exploits `BK * BK_STEP = 32 * 4 = 128 == QUANT_K_PTQ1_0` so every 128-element ternary block is loaded **once** across 4 cooperating lanes (`qs[0..5]`, `qh`, `d`) and unpacked directly into signed `int8` trits `{-1, 0, +1}` with borrow-free `((tu | 0x80808080) - 0x01010101) ^ 0x80808080`.
   - Hoists `scale_a` (constant across all 4 `ks` sub-blocks) out of the inner `ks` loop (`buf_a_d` shrunk 4×) and runs `ks`-outer / `r`-inner to halve `cache_b` and `scale_b` LDS reads.
   - Accumulates in `INT32` WMMA before `FP32` scaling, boosting `PTQ1_0` prefill throughput (`36.9–43.8 TFLOPS`) and **improving perplexity** (`11.0670 → 11.0330`).
7. **RDNA 4 Large Head-Dim FlashAttention LDS Staging (`kvsep`)** (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`): sets `flip_direct = false` on `AMD_RDNA4` when `hsk >= 256 || hsv >= 256`, cutting `FLASH_ATTN_EXT` prefill time by **-7.5%** (`27.2 → 29.7 TFLOPS`).
8. **Grammar-Only `d = 5` Adaptive MTP (`LLAMA_MTP_GRAMMAR_D5=1`)** (`tools/server/server-context.cpp`): when launched with `--spec-draft-n-max 5`, grammar-constrained JSON/tool prompts start at `d = 5` with adaptive `5 → 4` demotion below `ema < 0.78`, while non-grammar prompts stay capped at `<= 4`.

---

## 2. Final Qualification Results

### A. 6 Counterbalanced AB/BA Pairs vs. Immutable Frozen RC4 `64K` (`--spec-draft-n-max 4`)
All 6 pairs achieved **100% exact golden SHA-256 parity** across every single-slot and `2×64K` concurrent workload.

| Metric | Frozen RC4 `64K` | RC5.1 `ab1b52a03` | Median Δ | Min/Max Δ | W/L/T |
|---|---:|---:|---:|---:|---:|
| **`core5_gm` (tok/s)** | 85.89 | **89.50** | **+4.01%** | [+2.96%, +4.61%] | **6/0/0** |
| **`all6_gm` (tok/s)** | 81.27 | **85.81** | **+5.44%** | [+4.53%, +5.96%] | **6/0/0** |
| **`2×64K` concurrent (`slots=[0,1]`)** | 81.09 | **91.22** | **+12.54%** | [+10.42%, +12.83%] | **6/0/0** |
| `hermes_tool_call` (tg / pp / wall) | 87.83 / 338.3 / 2271 ms | **90.84 / 366.3 / 2151 ms** | **+3.98% tg / +8.3% pp** | [-1.89%, +6.85%] | 5/1/0 |
| `hindsight_json_free` (tg / pp / wall) | 97.14 / 343.2 / 3433 ms | **103.79 / 370.8 / 3217 ms** | **+6.77% tg / +8.0% pp** | [+5.66%, +7.20%] | **6/0/0** |
| `hindsight_json_schema` (tg / pp / wall) | 91.30 / 340.5 / 4010 ms | **96.34 / 367.2 / 3798 ms** | **+5.54% tg / +7.8% pp** | [+4.25%, +6.18%] | **6/0/0** |
| `code_python` (tg / pp / wall) | 85.16 / 199.0 / 3317 ms | **87.22 / 221.9 / 3219 ms** | **+2.43% tg / +11.5% pp** | [+0.75%, +2.50%] | **6/0/0** |
| `math_reasoning` (tg / pp / wall) | 70.56 / 207.6 / 4021 ms | **71.89 / 248.1 / 3897 ms** | **+1.91% tg / +19.6% pp** | [+0.91%, +2.11%] | **6/0/0** |
| `multilingual_cjk_eu` (tg / pp / wall) | 61.55 / 210.2 / 3330 ms | **69.44 / 249.7 / 2943 ms** | **+12.85% tg / +18.8% pp** | [+11.96%, +13.06%] | **6/0/0** |

### B. 2 Counterbalanced AB/BA Pairs vs. Frozen RC4 `248K` (including `16K` Agentic Cold & Cached)

| Metric | Frozen RC4 `248K` (P1 / P2) | RC5.1 `ab1b52a03` (P1 / P2) | Gain |
|---|---:|---:|---:|
| `core5_gm` (tok/s) | 83.26 / 83.95 | **89.59 / 89.77** | **+7.3%** |
| `all6_gm` (tok/s) | 81.39 / 81.99 | **85.84 / 86.02** | **+5.2%** |
| `2×64K` concurrent (tok/s) | 79.50 / 79.39 | **90.42 / 91.23** | **+14.3%** |
| **`agent_16k_cold` prefill** | 558.7 / 559.4 tok/s (`28.40 / 28.37 s`) | **633.3 / 633.9 tok/s (`25.07 / 25.04 s`)** | **+13.3% pp (-3.34 s)** |
| **`agent_16k_cached` TTFT / tg** | 422.1 / 422.8 ms (`81.83 / 82.08 tok/s`) | **398.9 / 399.6 ms (`85.07 / 84.49 tok/s`)** | **-5.5% TTFT / +3.4% tg** |

### C. `61K` Near-Capacity Cold Prefill & Needle Retrieval (`60,387` prompt tokens)

| Arm | `pp` (tok/s) | TTFT | Wall | `tg` (tok/s) | Needle | Output SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---|
| Frozen RC4 `64K` | 465.1 | 129.86 s | 130.52 s | 61.42 | `True` | `b4e3662fae33e853` |
| RC5 (`76f7ba73f`) | 478.8 | 126.10 s | 126.82 s | — | `True` | `b4e3662fae33e853` |
| **RC5.1 (`ab1b52a03`)** | **538.3 (+15.7%)** | **112.22 s (-17.64 s)** | **112.89 s (-17.63 s)** | 60.05 | **`True`** | **`b4e3662fae33e853`** |

### D. Grammar `d = 5` Counterbalanced AB/BA (`--spec-draft-n-max 5` vs. `4` on RC5.1)
- `hindsight_json_schema`: `96.72 / 94.82` (`d=4`) → **`97.38 / 97.67 tok/s`** (`d=5`, **+1.8%**, `2/0/0` wins, `100%` parity)
- `hermes_tool_call`: `92.10 / 91.15` (`2127 / 2141 ms`) → **`92.15 / 92.32 tok/s`** (`2050 / 2079 ms`, `2/0/0` wins, `100%` parity)
- `hindsight_json_free` (non-grammar control): `102.88 / 103.29` → `102.92 / 103.87` (zero regression)

### E. Numerical, Perplexity, Stochastic & Safety Gates
- **150-shape `test_ptq1_op_audit`:** **`150/150 PASSED (0 FAILED)`**, `5x_rep_diff = 0.000000`.
- **Perplexity (`c=512`, 20 chunks, `q8_0` KV):** Frozen RC4 `11.0670 ± 0.47430` → **RC5.1 `11.0330 ± 0.47198`** (improved `-0.034` from `INT32 → FP32` WMMA accumulation).
- **Stochastic fidelity (`T=0.8` vs. `d=0`):**
  - `color_word`, `digit_pick`, `fruit_pick` (`n=30` each): **`TV = 0.000000, JSD = 0.000000, seed_exact = 30/30`**.
  - Discrete strict JSON schema (`n=40`, `T=0.8`): **`40/40` valid, `TV = 0.0000, JSD = 0.000000`**.
- **Stop-sequence exact parity:** `True`.
- **4-turn GDN rollback multi-turn parity (`cache_prompt=True`):** `True`.
- **Peak GPU Telemetry & Cleanup (`card1`):**
  - `1×64K`: peak VRAM `9,041.4 MiB`, peak junction `92.0 °C` (`< 101 °C`).
  - `2×64K`: peak VRAM `11,466.6 MiB`, peak junction `85.0 °C` (`< 101 °C`).
  - Post-run idle: `57.12 MiB` VRAM, `14.78 MiB` GTT, zero lingering server processes.

---

## 3. Verified Artifact Digests

- **Cumulative source patch (`086933edd..ab1b52a03`):** `rc5.1-handoff/patches/rc4-to-rc5.1-ab1b52a03.patch` — SHA-256 `e3f46b08f3cb3229cfb69dac32685210cf3766285cfdbeb8617b3ee614b9b357` (`45,991` bytes)
- **Unified `DVM2` draft vocab map (`draft_vocab_nested_128k.bin`):** SHA-256 `85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6` (`524,304` bytes; excluded from git as binary artifact)
- **Freeze manifest:** [rc5.1_freeze.json](../rc5.1-handoff/profiles/rc5.1_freeze.json) (15 binary & library SHA-256 digests)

---

## 4. Retired / Abandoned Sprint 1 & Sprint 2 Experiments (Do Not Repeat)

### Sprint 1 Retired
- 16-lane sub-warp `PTQ1_0` MMVQ, AMD small-`M` F32 `DMMV_WG_SIZE_LARGE`, `NUM_ROWS=2` `PTQ1_0`, Wave32 `Q4_0` `blk.64`, Wave32 `CG=8` (`2×64K d3d3`), `CG5 dsj` VGPR recompute, asymmetric `2×64K`, n-gram speculation, lossy KV.

### Sprint 2 Retired
- **Vectorized B-loads (`GGML_VK_PTQ1_VECB=1`) in `mul_mat_vecq_ptq1_0.comp`:** `-0.4%` slower on `1×64K` (`87.60` vs. `87.92 tok/s`). Reverted.
- **INT8 WMMA `WM=64` tile (`BLOCK_SIZE=256`) on RDNA 4:** `-10.9%` slower on 27K prefill (`51.01 s` vs. `45.99 s`). Reverted.
- **Load-time GDN weight fusion (`ssm_beta_alpha_cat`, `wqkv_z`):** neutral to `-0.2%` on decode while consuming `94–974 MiB` extra VRAM. Reverted.
