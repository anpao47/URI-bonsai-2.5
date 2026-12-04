# RC10 Qualification & Live Hermes Cutover Report — Ternary Bonsai 2.5 27B on RDNA 4

- **Release Tag:** **RC10 (`dcc1bfd7c26a55526ee280f3d33648ddd92f624a`, tree `720f001821f0f66142db11f3274e1494bdf6c301`)**
- **Qualification Date:** 2026-12-04
- **Hardware / Stack:** URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV), clean cache-disabled Ninja build (`build/v7-rc10-clean`, zero shader warnings, `GGML_CCACHE=OFF`, Vulkan SDK `glslc`)
- **Immutable References Preserved Untouched:**
  - **RC9:** `releases/rc9-vulkan-bonsai` (`ced1860b5`, `config/rc9_freeze.json`)
  - **RC8:** `releases/rc8-vulkan-bonsai` (`868a53440`, `config/rc8_freeze.json`)
  - **RC7:** `releases/rc7-vulkan-bonsai` (`78a6566ba`, `config/rc7_freeze.json`)
  - **RC6:** `releases/rc6-vulkan-bonsai` (`570f2387f`, `config/rc6_freeze.json`)
  - **RC5.1:** `releases/rc5.1-vulkan-bonsai` (`ab1b52a03`, `config/rc5.1_freeze.json`)
  - **Frozen RC4:** `releases/rc4-vulkan-bonsai` (`086933edd`, `config/rc4_freeze.json`)
  - **Checkpoint:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`SHA-256: e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`)
  - **Draft Vocab:** `draft_vocab_nested_128k.bin` (`SHA-256: 85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`)

---

## 1. Sprint 7 (RC10 — RC10a Skinny-Batch WMMA + RC10b Fused `gate+up+SwiGLU` & Long-Context `FLASH_ATTN_EXT`) Engineering Summary

RC10 builds directly on RC9 (`ced1860b5`) via three profiler-grounded tracks (`5 files changed, +728/-30`) that passed all 10/10 qualification gates, broke **`1,000 tok/s`** on `16K` cold prefill (`1,027.64 tok/s`), pushed `2×64K` concurrent decode up **`+18.75%`** (`122.74 tok/s`, **`+49.60%`** vs. Frozen RC4), and cut `61K` near-capacity TTFT by **`-7.94 s`** (`71.88 s`, **`-57.98 s`** vs. Frozen RC4) while reducing `2×64K` VRAM by **`~40 MiB`**:

1. **RC10a Phase 1 — Skinny-Batch RDNA4 INT8 WMMA (`BN=16`) `mul_mmq_cm1` (`d12298cad`, `GGML_VK_PTQ1_CM1_SKINNY=1` default, bit-exact):**
   - Introduces a `BM=64, BN=16, BS=128` (`4` Wave32, `72` VGPRs, `0` spills, `11 KB` LDS, `10` waves/SIMD, `disable_split_k=true`) skinny-batch tile inside `PTQ1_CM1_V3` `mul_mmq_cm1.comp` covering regular `MUL_MAT`, fused `MATMUL_ADD`, and direct `fwht_signed -> Q8_128` for decode/verify batch sizes `M = 6..16`.
   - Cuts `M=8` verify latency by `-18.7%` and eliminates the `M=10..16` two-pass MMVQ cliff (`2.04×` speedup), delivering **`+18.75%`** on `2×64K` concurrent decode (`103.33 → 122.74 tok/s`, `4/0/0`).

2. **RC10b Phase 3 — Fused Dual-Weight `PTQ1_GATE_UP_SWIGLU` `mul_mmq_cm1` (`51dd52337`, `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU=1` default, bit-exact):**
   - Fuses `ffn_gate(X)`, `ffn_up(X)`, and `SwiGLU` into a single `BM=64, BN=128, BS=256` (`8` Wave32, `0` VGPR spills, `27 KB` LDS, `8` waves/SIMD, `80.7 TFLOPS` effective) cooperative-matrix shader across all **63/63 FFN layers** (`N >= 64`), reading quantized `B` (`Q8_128`) once for both `W_gate` and `W_up` with exact base-3 SWAR `qh` unpack and coalesced V3 SwiGLU epilogue.
   - Adds `ptq1_gate_up_swiglu_pattern` (`{MUL_MAT, MUL_MAT, GLU}`) protection in `ggml_vk_graph_optimize` so intermediate `(view)` ops do not split GDN layers (`47/63` layers), and allows safe dead-`X` staging overlap since `X` is already synced in disjoint `ctx->prealloc_y`.
   - Pushes `16K` cold prefill past `1,000 tok/s` (`+4.91%` standalone vs. Phase 1), speeds `61K` `+3.84%`, and saves **`~40 MiB` VRAM** (`11,517.7 → 11,477.7 MiB`).

3. **RC10b Phase 4 — RDNA4 `D=256` `FLASH_ATTN_EXT` Prefill & Long-Context Decode Tuning (`dcc1bfd7c`, `GGML_VK_FA_RDNA4_D256=1` default, bit-exact):**
   - Phase 4a: Enables native Wave32 `SG=32, Bc=32, NSG=8` (`Br=128`, `FL_VT=true`) in `flash_attn_cm1_flip` for long-context prefill (`n_rows >= 256 && n_kv >= 1024`), lifting `D=256 q8_0` FA throughput from `29.1` to `36.7 TFLOPS` (`+26%`).
   - Phase 4b: Adds chunked `gqa_q_batch` in `flash_attn_cm1.comp` with exact `p.ne2` bounds guards when `KV >= 4096` and `N * qk_ratio > 32` (`N = 6..8` GQA `6:1`, yielding `+45%` to `+68%` on `16K`/`49K` verify microbenchmarks), plus `sk_mult=4` at `KV >= 16384`.
   - Adds a further `+6.95%` on `61K` (`-5.0 s`) and `+2.28%` on `16K` cold prefill over Phase 3 while preserving `4/4` golden SHA-256 parity and exact `PPL = 11.0366`.

---

## 2. Full Qualification Results (`campaign_v7/qual_rc10_dcc1bfd7c/`)

### A. 4 Counterbalanced AB/BA Pairs vs. Immutable RC9 (`ced1860b5`)

| Metric | Immutable RC9 (`ced1860b5`) | **RC10 (`dcc1bfd7c`)** | Median Δ | Range | W/L/T |
|---|---:|---:|---:|---:|---:|
| **`2×64K` concurrent decode (tok/s)** | 103.33 | **122.74** | **+18.75%** | `[+18.60%, +19.13%]` | **4/0/0** |
| **`agent_16k_cold` prefill (tok/s)** | 959.31 | **1,027.64** | **+7.05%** | `[+6.97%, +7.19%]` | **4/0/0** |
| **`agent_16k_cold` TTFT (s)** | 16.58 s | **15.48 s** | **-6.56% (`-1.10 s`)** | `[-6.67%, -6.47%]` | **4/0/0** |
| **`core5_gm` decode (tok/s)** | 96.83 | **97.84** | **+0.61%** | `[-0.28%, +1.54%]` | 2/1/1 |
| **`all6_gm` decode (tok/s)** | 92.72 | **93.52** | **+0.48%** | `[-0.30%, +1.25%]` | 2/2/0 |
| **`agent_16k_cached` decode (tok/s)** | 91.64 | **91.84** | **+0.42%** | `[-0.28%, +2.10%]` | 3/1/0 |
| **`agent_16k_cached` TTFT (ms)** | 380.5 ms | **379.5 ms** | **-0.11%** | `[-1.85%, +0.42%]` | 3/1/0 |
| **`short6_pp_gm` prefill (tok/s)** | 388.49 | **387.89** | **-0.24%** | `[-0.57%, +0.13%]` | 1/3/0 |
| **Golden RC4 SHA-256 parity** | — | **4/4 pairs exact** | **100%** (all 8 single + 2-slot cases) | — | **PASS** |

*Note:* For TTFT rows (`agent_16k_cold` TTFT and `agent_16k_cached` TTFT), lower latency is better (`4/0/0` and `3/1/0` wins for RC10).

### B. 2 Counterbalanced AB/BA Pairs vs. Immutable Frozen RC4 (`086933edd`) — Undefeated `2/0/0`

| Metric | Frozen RC4 (`64K`) | **RC10 (`dcc1bfd7c`)** | Median Δ | W/L/T |
|---|---:|---:|---:|---:|
| **`agent_16k_cold` prefill (tok/s / TTFT)** | 559.21 (`28.38 s`) | **1,026.25 (`15.50 s`)** | **+83.52% (`-12.88 s`)** | **2/0/0** |
| **`2×64K` concurrent decode (tok/s)** | 81.90 | **122.53** | **+49.60%** | **2/0/0** |
| **`short6_pp_gm` prefill (tok/s)** | 268.74 | **387.14** | **+44.06%** | **2/0/0** |
| **`agent_16k_cached` decode / TTFT** | 70.21 / `430.2 ms` | **91.70 / `379.3 ms`** | **+30.61% tg / -11.84% TTFT** | **2/0/0** |
| **`all6_gm` decode (tok/s)** | 82.36 | **93.84** | **+13.95%** | **2/0/0** |
| **`core5_gm` decode (tok/s)** | 87.11 | **98.28** | **+12.82%** | **2/0/0** |

### C. `61K` Near-Capacity Comparison (`60,387` prompt tokens)

| Arm | Prompt (tok) | Prefill (tok/s) | TTFT (s) | Decode (tok/s) | Needle | Output SHA-256 |
|---|---:|---:|---:|---:|---|---|
| Immutable RC9 (`ced1860b5`) | 60,387 | 756.90 | 79.82 s | 64.15 | `True` | `b4e3662fae33e853` |
| **RC10 (`dcc1bfd7c`)** | 60,387 | **840.54 (+11.05%)** | **71.88 s (-7.94 s)** | 63.52 | **`True`** | **`b4e3662fae33e853` (EXACT)** |

*(Cumulative `61K` TTFT reduction vs. Frozen RC4 `129.86 s`: **`-57.98 s`** / **`+80.72%`** prefill throughput — cutting a 60K cold prompt from over two minutes down to `71.88 s`!)*

### D. Numerical, Stochastic, Grammar, GDN Rollback, & Safety Gates (10/10 PASS)

| Gate | Requirement | Measured RC10 Result | Status |
|---|---|---|---|
| **GFX1200 Op Audit (`GGML_VK_VISIBLE_DEVICES=1`)** | 3× back-to-back `450/450`, `5x_rep_diff == 0.000000` | `150/150` × 3 = **`450/450 PASSED (0 FAILED)`**, `max_5x_rep_diff = 0.000000` | **PASS** |
| **Frozen Perplexity (`c=512`, 20 chunks, `q8_0` KV)** | `<= 11.067` | **`11.0366 ± 0.47231`** (identical to RC9/RC8/RC7/RC6) | **PASS** |
| **`T=0.8` Stochastic Parity (`color`, `digit`, `fruit`)** | `TV == 0.0`, `JSD == 0.0` (`30/30` seeds vs. `d=0`) | **`TV = 0.000000, JSD = 0.000000`, `30/30` exact seeds** on all 3 prompts | **PASS** |
| **`grammar_T08` Strict JSON Validity** | `20/20` valid JSON | **`20/20` valid JSON** | **PASS** |
| **Grammar `d=5` Bit-Exact Check** | `3/3` valid JSON, bit-exact vs. `d=4` | **`3/3` valid JSON**, `d=4: 103.63 -> d=5: 108.06 tok/s`, bit-exact `True` (`f83357e26ea4a55e`) | **PASS** |
| **Stateful GDN 4-Turn Rollback Parity** | `4/4` bit-exact (`d=4` vs. `d=0`) | **`4/4` bit-exact** | **PASS** |
| **Golden RC4 Greedy SHA-256 Parity** | `4/4` exact pairs | **`4/4` pairs exact** (all 8 single + 2-slot cases) | **PASS** |
| **`2×64K` Peak VRAM** | `<= 12,800 MiB` | **`11,477.72 MiB`** (`-40.0 MiB` vs. RC9, `4.83 GiB` reserve) | **PASS** |
| **Peak Junction Temperature** | `< 101 °C` | **`94.0 °C`** | **PASS** |

---

## 3. Retired / Skipped Sprint 7 Tracks (Kill & Go/No-Go Gates Enforced)

- **Phase 2 — Deeper Adaptive MTP (`2×64K d=4` / `1×64K d=6..7`, Killed & Reverted):** Tested `conc2_cap=4/5` and `LLAMA_MTP_PROMOTE_D6=1` (`d_max=7`) on top of Phase 1's flattened `M=6..16` verify curve. `conc2_cap=4/5` regressed `2×64K` by `-7.2%` / `-8.4%` vs. `cap=3` (`124.07 tok/s`) due to serial MTP drafting overhead; `d_max=7` boosted `hindsight_json` (`+10.5%` / `+8.7%`) but regressed `hermes_tool_call` (`-4.3%` to `-12.5%`), `16k_cached_ttft` (`+3.1%`), and `short6_pp_gm` (`-1.37%`), violating the `<= 0.5%` single-prompt dip gate. Cleanly reverted `tools/server/server-context.cpp` to Phase 1 (`d_max=5`, `conc2_cap=3`).
- **Phase 3 Small-M F32 GDN `alpha`/`beta` (`m=48`) Diagnosis:** Phase 0 measured `m=48` F32 projections at only `6.54 ms/chunk` (`~0.8%` of `16K` prefill); prioritized the `181.4 ms/chunk` `m=17408` FFN fusion (`PTQ1_GATE_UP_SWIGLU`) which delivered the full `> 1,000 tok/s` target cleanly.
- **Phase 5 — `-ub 1024` Serving Profile (Skipped per Phase 0 Gate):** Phase 0 AB/BA screen on immutable RC9 showed `-ub 1024` gained only `+0.54%` on `16K` and `+1.10%` on `61K` at `+386 MiB` VRAM (below the `>= +2%` Go/No-Go threshold). Kept `-ub 512`.

---

## 4. Immutable Promotion & Live Hermes Cutover

- **Immutable Release:** Promoted read-only `releases/rc10-vulkan-bonsai` (`dr-xr-xr-x`, 15 SHA-256 verified files) with freeze manifest [rc10_freeze.json](../rc10-handoff/profiles/rc10_freeze.json). RC4, RC5.1, RC6, RC7, RC8, and RC9 remain untouched on disk alongside their freeze manifests and service backups (`run-model.rc9.bak`, `config.yaml.rc9.bak`).
- **Live Cutover Verification (`hermes-inference-model.service`, `2×64K`, `--reasoning auto`, alias `bonsai-rc10`):**
  - `/health`: `{"status":"ok"}`
  - `/props`: `model_alias = "bonsai-rc10"`, `total_slots = 2`, `n_ctx = 65536`, `build_info = "b65-dcc1bfd7c"`
  - Steady-state RX 9060 XT VRAM: **`11,481.3 / 16,304.0 MiB`** idle / **`11,495.5 MiB`** post-smoke (`4,808.5 MiB` headroom, `~34 MiB` below RC9), junction `48.0 °C` idle / `56.0 °C` post-smoke
  - Live Smoke 1 (`--reasoning auto`): separated `reasoning_content` (`126` chars) + exact concise answer (`391`)
  - Live Smoke 2 (`enable_thinking: false`): exact concise answer (`READY`), `reasoning_content: null`
  - Live Smoke 3 (strict `json_schema`): valid schema match (`{"status": "ok", "version": 10}`)
  - All three Hermes user services (`hermes-inference-model.service`, `hermes-inference-ui.service`, `hermes-inference-dashboard.service`) verified `active`.
