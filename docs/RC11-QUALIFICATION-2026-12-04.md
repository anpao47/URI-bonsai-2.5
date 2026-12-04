# RC11 Qualification & Cutover Report (2026-12-04)

## Executive Summary

**Sprint 8 (RC11)** executed the phased optimization plan in [RC11-PHASED-SPRINT-PLAN-2026-12-04.md](RC11-PHASED-SPRINT-PLAN-2026-12-04.md) against immutable **RC10 (`dcc1bfd7c`)** on **AMD Radeon RX 9060 XT 16 GiB (`gfx1200`, RDNA 4, Vulkan RADV)** for **Ternary Bonsai 2.5 27B PTQ1_0 MTP**. Every sprint track was evaluated under strict Phase 0 profiling and hard kill gates, with **RC11b Phase 3 (RDNA4 Wave32 INT8 `Q×K^T` FlashAttention V2)** and **RC11c Phase 5 (`--slot-prompt-similarity 0.05`)** clearing all gates and **Phases 1, 2, 4, and Phase 5 sub-chunking** rigorously killed/reverted or skipped per quantitative kill gates.

The clean cache-disabled Ninja build (`v8-rc11-clean`, `560/560` targets, zero shader warnings, `-DGGML_CCACHE=OFF`, Vulkan SDK `glslc`) at commit **`bfcac5ab519ab7e7ef89ed7c0d4befeb75e1e7ee`** (tree `3ab07158d7c3991a3e594fceecf8da480377769f`) passed **10/10 qualification gates** across both the legacy suite and **Bench v2**, was promoted as immutable read-only release `releases/rc11-vulkan-bonsai` (`config/rc11_freeze.json`), and cut over cleanly to live Hermes (`bonsai-rc11`).

### Headline Gains (Dual-Suite Counterbalanced AB/BA Qualification)

| Metric | Suite | Immutable RC10 | **RC11 (`bfcac5ab5`)** | RC11 vs. RC10 | RC11 vs. Frozen RC4 |
|---|---|---:|---:|---:|---:|
| `FA_49K` (`D=256 q8_0` kernel) | Microbench | `269.31 ms` (`37.13 TFLOPS`) | **`224.03 ms` (`44.63 TFLOPS`)** | **+20.2%** | — |
| `61K` near-capacity prefill (`60,387` tok) | Legacy 2-pair | `841.59 tok/s` (`71.79 s`) | **`882.80 tok/s` (`68.44 s`)** | **+4.90% (`-3.35 s`)** | **+89.8% (`-61.42 s`)** |
| `48K` cold prefill (`52,853` tok) | Bench v2 2-pair | `862.18 tok/s` (`61.94 s`) | **`892.20 tok/s` (`59.89 s`)** | **+3.48% (`-2.05 s`)** | — |
| `48K` cached 256-tok decode | Bench v2 2-pair | `46.72 tok/s` | **`50.75 tok/s`** | **+8.65%** | — |
| Hermes 3-turn `--reasoning auto` wall | Bench v2 2-pair | `17.99 s` (`t2 cache=0`) | **`17.26 s` (`t2 cache=743`)** | **-4.09% (`-0.73 s`)** | — |
| `agent_16k_cold` prefill | Legacy 4-pair | `1,028.09 tok/s` (`15.47 s`) | **`1,039.72 tok/s` (`15.30 s`)** | **+1.13%** (`4/0/0`) | **+85.64%** (`2/0/0`) |
| `short6_pp_gm` prefill | Legacy 4-pair | `387.24 tok/s` | **`390.05 tok/s`** | **+1.05%** (`4/0/0`) | **+45.18%** (`2/0/0`) |
| `2×64K` concurrent decode (short) | Legacy 4-pair | `122.61 tok/s` | **`122.42 tok/s`** | -0.15% (neutral) | **+49.39%** (`2/0/0`) |
| `2×64K` `16K` cached concurrent agg | Bench v2 2-pair | `72.07 tok/s` | **`72.84 tok/s`** | +1.07% (`both14k=True`) | — |
| `core5_gm` / `all6_gm` decode | Legacy 4-pair | `98.28` / `93.88 tok/s` | **`97.56` / `93.26 tok/s`** | -0.43% / -0.35% (`<=0.5%`) | **+13.02% / +14.10%** (`2/0/0`) |
| `16K` cached decode (`tg` / Bench v2) | Legacy / v2 | `92.13` / `61.09 tok/s` | **`91.65` / `61.09 tok/s`** | -0.38% / +0.01% | **+30.53%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0`) | Frozen gate | `11.0366 ± 0.4723` | **`11.0366 ± 0.4723`** | +0.0000 (identical) | **-0.0304** (`<= 11.067`) |

---

## Promoted Sprint 8 Engineering Changes

### 1. RC11b Phase 3 (`bfcac5ab5`, `GGML_VK_FA_RDNA4_D256_V2=1` default ON): RDNA4 Wave32 INT8 `Q×K^T` FlashAttention V2
- **Motivation from Phase 0:** On `61K` prefill (`70.4 s` GPU), `FLASH_ATTN_EXT` consumed `19.61 s` (`27.85%`). RC10's FP16 `flash_attn_cm1_flip` Wave32 `Br=128` already achieved `37.1 TFLOPS` (`72.5%` of RX 9060 XT's `51.3 TFLOPS` FP16 WMMA peak) with `59.4 KB` LDS and `9L/7S` VGPR spills. Breaking past the FP16 WMMA ceiling required moving `Q×K^T` onto RDNA4's **`102.6 TOPS` INT8 WMMA (`v_wmma_i32_16x16x16_iu8`)**.
- **Design (`5 files changed, +471/-11`):**
  - `dequant_q8_0_transpose_i8.comp`: Fused transpose + per-row INT8 requantization of `q8_0` K (`[256, NH, KV]` → contiguous `[256_i8, KV, NH]` + packed per-row `float` scale tail in the same `prealloc_x` subbuffer), halving K DRAM traffic, K LDS size, and K scratch VRAM (`25%` less total FA scratch VRAM).
  - `flash_attn_cm1_flip_q8k.comp`: Wave32 `Br=128, Bc=32, NSG=8` kernel quantizing Q per-row into `Qa_i8[16]` (32 VGPRs vs. FP16's 64 VGPRs → **zero VGPR spills `0L/0S`**), loading contiguous INT8 K with 2 coalesced `uvec4` loads/thread into `uvec4 k_qs_lds[32 * 17]` (preserving `ds_read_b128` on all 32 `coopMatLoad`s), running 32 back-to-back INT8 WMMAs, storing raw `int32` accumulators via `coopMatStore` into `sshf` for RC10-exact 2-shuffle softmax, and keeping exact FP16 `P×V` + FP32 `Oacc` in `47.7 KB` LDS.
  - Gated strictly to `AMD_RDNA4 && HSK==256 && HSV==256 && k/v==Q8_0 && f32acc && flip && SG==32 && Br==128 && Bc==32 && N>=256 && KV>=4096 && (KV%32)==0`.
- **Scaling across KV lengths (`p=512`, `GGML_VK_PERF_LOGGER=1`):**
  - `KV = 4K`: `23.67 → 23.33 ms` (`+1.5%`, exact crossover)
  - `KV = 8K`: `45.42 → 42.22 ms` (`36.3 → 39.1 TFLOPS`, `+7.6%`)
  - `KV = 16K`: `94.73 → 82.03 ms` (`34.8 → 40.2 TFLOPS`, `+15.5%`)
  - `KV = 32K`: `180.08 → 148.62 ms` (`36.6 → 44.4 TFLOPS`, `+21.2%`)
  - `KV = 49K`: `269.31 → 224.03 ms` (`37.1 → 44.6 TFLOPS`, **`+20.2%`**)
- **Long-context accuracy check:** At `c=2048` (where `KV>=1024` exercised `q8k` during development), PPL actually improved (`8.4292 → 8.4271`); at `KV>=4096`, `61K` produced bit-exact SHA `b4e3662fae33e853` matching RC10 and `c=512` PPL remained identical (`11.0366`).

### 2. RC11c Phase 5 (`--slot-prompt-similarity 0.05` Serving Profile)
- Lowering `--slot-prompt-similarity` from `0.2` to `0.05` cleanly recovered Turn 2 prefix-cache reuse in the Hermes 3-turn `--reasoning auto` loop (`0 → 743` cached tokens, `9.74%`), cutting 3-turn wall time `17.99 → 17.26 s` (**`-4.09%`**) while maintaining `100%` `2×64K` `16K` dual-slot isolation (`slots=[0,1]`, `both_cached_14k=True`, `A=17675, B=17672`).

---

## Killed, Reverted, and Skipped Sprint 8 Tracks (Strict Gate Discipline)

| Track | Hypothesis Tested | Measured Result | Disposition |
|---|---|---|---|
| **Phase 1 (RC11a)** | Fused decode/skinny `PTQ1_GATE_UP_SWIGLU` (`M=1..16`) + coalesced `SK32_K4` | Passed `150/150` audit (`0` spills), but `-0.40%..+0.38%` across `M=1..16` (`B` = `5.6–90 KB` already fits in L1/L2, `fwht_signed_swiglu` already fuses GLU; skinny WMMA is unpack+LDS-write bound) | **Killed & reverted** (`< +2.0%` gate) |
| **Phase 2 (RC11a)** | Batched `M=2` MTP drafting, 64K vocab at `>=12K`, `conc2 d=4/5`, `LLAMA_MTP_CONF_STOP` | `ctx_dft` already batches `M=2` in RC10; dropping 248K tier cut acceptance `62.0→58.9%` (net loss); `conc2 d=4/5` broke `N<=8` GQA packing (`129.2→105.4 tok/s`); `conf_stop` broke 2-slot symmetry and 1 short SHA | **Killed & reverted** |
| **Phase 3a / 3b-v3** | FP16 FA single-buffer `kvshf` / `NO_VT` / `f16acc` / `Bc=16` / `NSG=4`, and full INT8 `P×V` (`v3`) | FP16 variants regressed `FA_49K` (`299–416 ms` vs `269 ms`); full INT8 `P×V` regressed (`349.8 ms`, `c=2048` PPL `+0.033`) due to `384` per-tile `cvt/mul/fma` VALU ops | **Killed & reverted** (superseded by winning INT8 `Q×K^T` + FP16 `P×V` v5) |
| **Phase 4 (RC11b)** | Fused multi-weight `QKV` / `QKVZ` prefill projections | Phase 0 showed `QKV`/`QKVZ` totals `72.57 ms/chunk` already at `71.7–75.2 TFLOPS` (`96–98%` peak), leaving `<= 7.0 ms/chunk` (`1.56%`, `< 10 ms/chunk` / `2.0%` Go/No-Go gate) | **Skipped** per Go/No-Go gate |
| **Phase 5 (RC11c sub-chunking)** | `LLAMA_SERVER_DECODE_PRIO_UBATCH=256/128/96/64` when `!generating.empty()` | `mixed_pp` dropped `-20.1%` to `-43.9%` (`978 → 781..549 tok/s`, exceeding `> 8%` kill gate) with `mixed_dec` stuck at `12.8–15.25 tok/s` due to single-GPU work conservation + hybrid GDN/MTP ubatch overhead | **Killed & reverted** (`--slot-prompt-similarity 0.05` kept) |

---

## Qualification Gate Matrix (10/10 Passed)

| Gate | Requirement | Measured RC11 Result | Status |
|---|---|---|---|
| `op_audit_450` | 3× back-to-back GFX1200 audit (`GGML_VK_VISIBLE_DEVICES=1`), `5x_rep_diff == 0.000000` | **450/450 PASSED**, `0 FAILED`, `max_5x_rep_diff = 0.000000` | **PASS** |
| `ppl_gate` | Frozen `c=512`, 20 chunks, `q8_0` KV `<= 11.067` | **`11.0366 ± 0.4723`** (`-0.0304` vs RC4, exact RC10 match) | **PASS** |
| `stoch_t08_unconstrained` | `T=0.8` vs `d=0` (`color_word`, `digit_pick`, `fruit_pick`) `TV=0 / JSD=0` | **`TV=0.000000`, `JSD=0.000000`, `30/30` exact seeds** across all 3 | **PASS** |
| `grammar_t08_20` | `20/20` valid JSON under `T=0.8` strict JSON schema | **`20/20` valid JSON** | **PASS** |
| `grammar_d5_exact` | `d=5` bit-exact vs `d=4` on strict JSON schema (`3/3` valid) | **`d4=104.48 → d5=108.58 tok/s`, `3/3` valid, bit-exact `True`** | **PASS** |
| `gdn_4turn_exact` | `4/4` bit-exact 4-turn stateful GDN rollback (`d=5` vs `d=0`) | **`4/4` exact** | **PASS** |
| `long_61k_needle_sha` | `61K` needle recall + exact SHA `b4e3662fae33e853` | **2/2 pairs `needle=True`, exact SHA `b4e3662fae33e853`** | **PASS** |
| `gold_sha_parity_4x4` | `4/4` pairs exact golden RC4 SHA-256 across all 8 single + 2-slot cases | **`4/4` pairs exact (`ok=True`, `gold_par=True`)** | **PASS** |
| `vram_under_12800` | `2×64K` peak VRAM `<= 12,800 MiB` | **`11,477.72 MiB`** legacy / **`11,753.77 MiB`** Bench v2 (`<= 12,800 MiB`) | **PASS** |
| `thermal_under_101` | Peak junction temperature `< 101 °C` | **`94.0 °C`** (`< 101 °C`) | **PASS** |

---

## Immutable Promotion & Live Hermes Cutover Verification

- **Immutable Release:** Promoted verified 15-file clean build to `releases/rc11-vulkan-bonsai` (`dr-xr-xr-x`, read-only) with `config/rc11_freeze.json` (`0444`). All prior immutable releases (`rc4`, `rc5.1`, `rc6`, `rc7`, `rc8`, `rc9`, `rc10`) remain untouched.
- **Live Hermes Cutover (`bonsai-rc11`):**
  - Backed up `run-model` → `run-model.rc10.bak` and `profile/config.yaml` → `config.yaml.rc10.bak`.
  - Switched URI profile to `releases/rc11-vulkan-bonsai`, `bonsai-rc11`, `config/rc11_freeze.json` (`bfcac5ab5`), and `--slot-prompt-similarity 0.05`.
  - Restarted `hermes-inference-model.service` (healthy in `12 s`):
    - `/health`: `{"status":"ok"}`, `/props`: `model_alias = "bonsai-rc11"`, `total_slots = 2`.
    - Steady-state `card1` VRAM: **`11,481 / 16,304 MiB`** (`<= 12,800 MiB`), junction `56 °C`.
    - Live smoke tests: `--reasoning auto` (`reasoning_len=87`, answer `391`), `enable_thinking: false` (`reasoning=None`, `RC11_LIVE_OK`), strict JSON schema (`{"release":"bonsai-rc11","status":"ok"}`) — **3/3 PASS**.
    - All 3 Hermes user services (`hermes-inference-model`, `hermes-inference-ui`, `hermes-inference-dashboard`): **`active (running)`**.
