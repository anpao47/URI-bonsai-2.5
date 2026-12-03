# RC6 Qualification & Live Hermes Cutover Report — December 3, 2026

## Executive Summary

**RC6 (`570f2387f688543ef109104893a62a28b3475568`, tree `e35e8b8bede172bf863c4814cb5530b8888ff8aa`)** delivers Sprint 3's two highest-value RDNA 4 (`gfx1200`) prefill optimizations on top of immutable **RC5.1 (`ab1b52a03`)** with **zero decode or GDN regressions** (`7 files changed, +206/-13` vs. RC5.1):

1. **Track 2 — `Q8_128` Hadamard-Matched INT8 WMMA Prefill (`GGML_VK_PTQ1_Q8_128=1`, default ON):**
   - `quantize_q8_128_x4[_subgroup]` (`quantize_q8_1.comp`): 32 lanes per 128-element activation block using `subgroupClusteredMax(thread_max, 32)` with zero sum reduction (reusing `block_q8_1_x4` storage layout, storing 1 `f16` scale in `ds[0].x`).
   - `matmul_ptq1_0_q8_128_cm1` (`mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl`): because `PTQ1_0` weights are Hadamard-rotated over 128-element blocks, accumulating all 8 consecutive `16×16×16` INT8 WMMAs (`BK_STEP=4`, `K_SUB=2`) into a single `int32` cooperative matrix requires only **1 FP32 rescale per 128 K-elements** (4× fewer rescales and 4× smaller `buf_b_d[BN]`), combined with **`h`-outer fragment streaming** that halves `cache_a`/`cache_b` VGPR pressure.
2. **Track 3a — Fused CM1 Residual `ADD` Epilogue (`GGML_VK_FUSE_CM1_ADD=1`, default ON):**
   - `matmul_ptq1_0_q8_128_add_cm1` (`#if !defined(MUL_MAT_ID) && defined(MATMUL_ADD)`, binding 3 `AddBuf`, epilogue `sums + data_add`), fused directly via `ggml_vk_can_fuse` for `PTQ1_0` prefill `MUL_MAT + ADD` pairs.
   - Eliminates **128/128** prefill residual `ADD` dispatches per 512-token chunk (`ADD` total dropped from `176 × 71.9 µs = 12.66 ms/chunk` to `48 × 4.8 µs = 0.23 ms/chunk`). Bit-exact verified (`CM1_ADD=1` vs. `CM1_ADD=0`).

### Retired Sprint 3 Tracks (Not Shipped)
- **Track 1 (`GDN_STATE_CPY` fusion):** Failed to fire (`0` hits) across incremental experiments and added an unused 12th descriptor binding to `gated_delta_net.comp` that coincided with a `-0.85%` `2×64K` decode dip. Fully reverted before committing RC6 so **zero decode or GDN lines differ from RC5.1**.
- **Track 2b (`Q8_128` tile-shape sweep):** `32×32 BS=512` (`812.95 tok/s` `llama-bench -p 512`) substantially outperformed `32×64 BS=256` (`753.44`), `64×32 BS=256` (`742.28`), and `64×64 BS=128` (`238.99`). Sweep knob removed; `32×32 BS=512` + `h`-outer retained.

---

## Build Provenance

- **Build environment:** `neon-bonsai-lab` (`~/workspace/bonsai-optimization/worktrees/v2-opt`, branch `exp/v3-sprint3`).
- **Commit:** `570f2387f688543ef109104893a62a28b3475568` (parent RC5.1 `ab1b52a035d280565c27fda90f87068b198eca02`).
- **Clean build:** Fresh, cache-disabled Ninja build (`build/v3-rc6-clean`, `[548/548]`, zero warnings, Vulkan SDK `glslc`), transferred via `scp` with SHA-256 verification to URI and promoted to immutable read-only `releases/rc6-vulkan-bonsai` (`dr-xr-xr-x`, 13 SHA-256 verified files recorded in `rc6_freeze.json`).

---

## Qualification Results on URI (RX 9060 XT 16 GiB, RADV `gfx1200`)

All GPU benchmarks ran with `hermes-inference-model.service` stopped (`57 MiB` idle `card1` VRAM) and `GGML_VK_VISIBLE_DEVICES=1`.

### 1. Op-Level Kernel Audit (`test_ptq1_op_audit`, 150 Shapes × 5 Runs = 750 Shapes)
- **RC6 `Q8_128=1` (3 back-to-back runs):** **`450/450 PASSED (0 FAILED)`**, `5x_rep_diff = 0.000000`, `rel_l2 = 0.00453–0.00460`, `cos = 0.999989–0.999990` against CPU 32-elem reference.
- **RC6 `Q8_128=0` (1 run) & RC5.1 (1 run):** **`300/300 PASSED (0 FAILED)`**, `5x_rep_diff = 0.000000`, `cos = 1.000000`.
- *Diagnostic note:* Always set `GGML_VK_VISIBLE_DEVICES=1` when invoking `test_ptq1_op_audit` on URI; `ggml_backend_vk_init(0)` otherwise targets device 0 (the Ryzen 9 7900X integrated GPU `RADV RAPHAEL_MENDOCINO` with `matrix cores: none`).

### 2. Counterbalanced AB/BA vs. Immutable RC5.1 (4 Pairs, `1×64K` + `16K` + `2×64K`)

| Metric | RC5.1 Median | **RC6 Median** | Median Δ | Range | W/L/T |
|---|---:|---:|---:|---:|---:|
| `agent_16k_cold` prefill (tok/s) | 635.46 | **715.87** | **+12.65%** | `[+12.31%, +12.72%]` | `4/0/0` |
| `agent_16k_cold` TTFT (ms) | 24,984.05 | **22,187.10** | **-11.19%** (`-2.80 s`) | `[-11.25%, -10.93%]` | `4/0/0` faster |
| `short6_pp_gm` prefill (tok/s) | 297.95 | **322.14** | **+8.22%** | `[+7.92%, +8.60%]` | `4/0/0` |
| `agent_16k_cached` TTFT (ms) | 398.90 | **384.50** | **-3.87%** | `[-4.35%, -3.03%]` | `4/0/0` faster |
| `agent_16k_cached` decode (tok/s) | 85.66 | **86.25** | **+0.81%** | `[+0.28%, +1.08%]` | `4/0/0` |
| `core5_gm` decode (tok/s) | 90.64 | **90.94** | **+0.21%** | `[-0.13%, +0.70%]` | `2/2/0` |
| `all6_gm` decode (tok/s) | 86.85 | **87.08** | **+0.24%** | `[-0.20%, +0.62%]` | `3/1/0` |
| `2×64K` concurrent (tok/s) | 92.68 | **92.06** | -0.68% (`+43 ms` on 6 s) | `[-0.73%, -0.15%]` | `0/4/0` |

- **Grading & parity:** `8/8` single-slot cases `ok=True` across all 4 pairs (`7/8` exact golden SHA-256 including `agent_16k_cold`, `agent_16k_cached`, `hermes_tool_call`, `hindsight_json_free`, `hindsight_json_schema`, `code_python`, `multilingual_cjk_eu`, plus `2×64K` `par=True`; `math_reasoning` `ok=True`).

### 3. Counterbalanced AB/BA vs. Immutable Frozen RC4 `64K` (2 Pairs)

| Metric | Frozen RC4 (`64K`) | **RC6 (`570f2387f`)** | Median Δ |
|---|---:|---:|---:|
| `agent_16k_cold` prefill (tok/s) | 559.82 | **714.39** | **+27.61%** |
| `agent_16k_cold` TTFT (ms) | 28,350.35 | **22,232.15** | **-21.58%** (**`-6.12 s`**) |
| `agent_16k_cached` decode (tok/s) | 70.39 | **86.53** | **+22.92%** |
| `agent_16k_cached` TTFT (ms) | 427.55 | **388.85** | **-9.05%** |
| `short6_pp_gm` prefill (tok/s) | 265.67 | **319.75** | **+20.35%** |
| `2×64K` concurrent (tok/s) | 81.96 | **91.94** | **+12.18%** |
| `all6_gm` decode (tok/s) | 82.36 | **86.96** | **+5.59%** |
| `core5_gm` decode (tok/s) | 87.09 | **90.78** | **+4.24%** |

### 4. `61K` Near-Capacity Cold Prefill & Needle (`60,387` Prompt Tokens)

| Release | Prefill (tok/s) | TTFT | Wall | Decode (tok/s) | Needle | SHA-256 | Peak VRAM / Junction |
|---|---:|---:|---:|---:|---|---|---|
| Frozen RC4 (`64K`) | 465.1 | 129.86 s | 130.5 s | 60.2 | `True` | `b4e3662fae33e853` | 9,181 MiB / 95 °C |
| RC5.1 (`ab1b52a03`) | 539.2 | 112.02 s | 112.68 s | 60.98 | `True` | `b4e3662fae33e853` | 9,181 MiB / 95 °C |
| **RC6 (`570f2387f`)** | **595.9** | **101.38 s** | **102.03 s** | **61.52** | **`True`** | **`b4e3662fae33e853`** | **9,181 MiB / 95 °C** |

- **TTFT reduction:** **`-10.64 s`** vs. RC5.1 (`+10.52%`) and **`-28.48 s`** vs. Frozen RC4 (`+28.12%`) with identical output hash and identical thermal/VRAM envelope (`161 W` peak).

### 5. Fidelity, Rollback, Grammar, and Perplexity Gates
- **Stochastic parity (`T = 0.8`, 30 seeds each vs. RC6 `d=0`):** `color_word`, `digit_pick`, `fruit_pick` all **`TV = 0.000000, JSD = 0.000000` (`30/30` exact seed matches)**.
- **Grammar-constrained `T = 0.8`:** **`20/20` valid JSON** (matching RC5.1's exact `7/20` multi-token RNG parity).
- **Grammar `d=5` vs. `d=4`:** `3/3` valid JSON, **100% bit-exact** (`f83357e26ea4a55e`).
- **4-turn stateful GDN rollback parity (`d=4` vs. `d=0`):** **`4/4` bit-exact**.
- **Perplexity (`c=512`, 20 chunks, `q8_0` KV):** **`11.0366 ± 0.47231`** — passes strict `<= 11.067` gate (`-0.0304` better than Frozen RC4 `11.0670`, within `+0.0036` of RC5.1 `11.0330`).

---

## Live Hermes Cutover Verification (URI)

- **Promoted immutable release:** `releases/rc6-vulkan-bonsai` (`dr-xr-xr-x`), manifest `config/rc6_freeze.json` (verified at every startup).
- **Live profile:** `2×64K` (`-np 2 -c 131072`), `--reasoning auto`, alias `bonsai-rc6`, `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1 --slot-prompt-similarity 0.2 --cache-ram 8192`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`.
- **Startup & smoke verification:**
  - `hermes-inference-model.service`: `active (running)`, `/health` OK in 7 s.
  - `/props`: `total_slots: 2`, `model_alias: bonsai-rc6`, `n_ctx_slot: 65536`.
  - Steady-state VRAM: `11,471 / 16,304 MiB` (`4,833 MiB` headroom).
  - Reasoning `auto` smoke test: `has_reasoning=True`, exact answer verified.
  - Strict JSON schema (`d=5`) smoke test: valid JSON verified.
- **Instant rollback hierarchy:**
  1. `GGML_VK_FUSE_CM1_ADD=0` (disables fused CM1 residual ADD; zero recompile)
  2. `GGML_VK_PTQ1_Q8_128=0` (reverts prefill to RC5.1 32-elem `Q8_1` INT8 WMMA; zero recompile)
  3. `GGML_VK_PTQ1_CM1_INT=0` (reverts prefill to FP16 `cm1`; zero recompile)
  4. Immutable **RC5.1 (`ab1b52a03`)** (`releases/rc5.1-vulkan-bonsai` + `run-model.rc5.1.bak`)
  5. Immutable **Frozen RC4 (`086933edd`)** (`releases/rc4-vulkan-bonsai` + `run-model.rc4.bak`)
