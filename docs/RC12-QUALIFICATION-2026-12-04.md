# RC12 Qualification & Promotion Report (December 4, 2026)

## 1. Executive Summary

**Sprint 9 (RC12, commit `1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`, tree `124d459020dd196366f7bf7641523f5c155cc99c`)** builds cleanly on immutable **RC11 (`bfcac5ab5`)** with two surgical, bit-exact, default-ON improvements (`2 files changed, +48/-7`) while rigorously profiling and retiring lower-yield or regressive tracks under strict kill gates:

- **RC12a Phase 1 (`4faf645f2`, `GGML_VK_FA_GQA_N16=1`):** Extends `ggml_vk_flash_attn` chunked `gqa_q_batch` from `N <= 8` to `N <= 16` (with a `gqa_q_batch == 1` guard on `use_mask_opt`), eliminating the `2.31×–4.36×` `FLASH_ATTN_EXT` `N = 10..16` cliff (`-56.8%` at `16K N=10`, `-45.0%` at `48K N=12`, `-40.9%` at `48K N=10`, `-34.9%` at `48K N=16`), and adds a context-aware 2-slot concurrent adaptive MTP cap (`d=5` for `n_past < 8192` with `temp < 0.5` and `spec_ema_acc >= 0.55`, preserving `d=3` `M <= 8` for `n_past >= 8192`).
- **RC12a Phase 2 (`1b0c4351c`, `LLAMA_MTP_FAST_SPEC=1`):** Skips the exact duplicate ~170 MiB GPU→CPU GDN prompt checkpoint copy (`create_checkpoint()`) on cached turns when `slot.prompt.checkpoints.back()` already covers the exact `pos_min`/`pos_max` range just restored, and recycles superseded checkpoint `shared_ptr` buffers when uniquely owned.

### Headline Dual-Suite Results (`RC12` vs. Immutable `RC11` & Immutable `Frozen RC4`)

- **Legacy `2×64K` concurrent decode (4-pair AB/BA):** `122.66 → 135.00 tok/s` (**`+10.06%`**, `4/0/0` wins vs. RC11; **`+65.37%`** vs. Frozen RC4, `2/0/0`).
- **Legacy `16K` cached TTFT (4-pair AB/BA):** `380.85 → 312.00 ms` (**`-18.21%`**, `4/0/0` faster vs. RC11; **`-27.97%`** vs. Frozen RC4, `2/0/0`).
- **Bench v2 `16K` cached 256-tok TTFT (2-pair AB/BA):** `381.80 → 312.50 ms` (**`-18.15%`** vs. RC11).
- **Bench v2 `48K` cached 256-tok TTFT (2-pair AB/BA):** `457.85 → 389.00 ms` (**`-15.04%`** vs. RC11).
- **Bench v2 `2×64K 16K` concurrent decode (2-pair AB/BA):** `72.81 → 74.58 tok/s` (**`+2.42%`** vs. RC11).
- **Bench v2 Hermes 3-turn `--reasoning auto` wall (2-pair AB/BA):** `17.31 → 17.23 s` (**`-0.48%`** vs. RC11).
- **All 11/11 hard quality, audit, thermal, and VRAM gates PASSED:** `450/450` GFX1200 op-audit (`max_5x_rep_diff = 0.000000`), `4/4` golden RC4 SHA-256 pairs, `61K` needle + exact SHA-256 `b4e3662fae33e853`, `T = 0.8` `TV = 0.0 / JSD = 0.0` (`30/30` seeds across 3 prompts), `20/20` valid `grammar_T08`, `3/3` bit-exact `grammar_d5` (`108.35 tok/s`), `4/4` and `8/8` bit-exact GDN rollback parity, `PPL = 11.0366 ± 0.4723` (`<= 11.067`), peak `2×64K` VRAM `11,477.06 MiB` legacy / `11,753.47 MiB` Bench v2 (`<= 12,800 MiB`), peak junction `94.0 °C` (`< 101 °C`).

---

## 2. Clean Build & Provenance

- **Branch & Commit:** `exp/v9-rc12` branched cleanly from immutable RC11 (`bfcac5ab519ab7e7ef89ed7c0d4befeb75e1e7ee`) → HEAD `1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6` (tree `124d459020dd196366f7bf7641523f5c155cc99c`).
- **Build Configuration:** Fresh cache-disabled Ninja build (`build/v9-rc12-clean`, `[560/560]`, `-DGGML_CCACHE=OFF -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release`, explicit Vulkan SDK `glslc`, `ninja -j4`), **zero compiler or shader warnings**.
- **Artifact Integrity:** All 15 release executables/libraries transferred and SHA-256 verified (`15/15 OK`), then promoted read-only (`chmod -R a-w`) to `releases/rc12-vulkan-bonsai` with immutable freeze manifest `config/rc12_freeze.json` (`chmod 0444`). All prior immutable releases (`rc4` through `rc11`) remain untouched.

---

## 3. Qualification Results

### 3.1 Op-Level Kernel Audit (`GGML_VK_VISIBLE_DEVICES=1`, RX 9060 XT `GFX1200`)

| Run | Result | Failed | `max_5x_rep_diff` | Device Verified |
|---|---|---:|---:|---|
| 1 / 3 | `150/150 PASSED` | 0 | `0.000000` | `GFX1200` (`RX 9060 XT`) |
| 2 / 3 | `150/150 PASSED` | 0 | `0.000000` | `GFX1200` (`RX 9060 XT`) |
| 3 / 3 | `150/150 PASSED` | 0 | `0.000000` | `GFX1200` (`RX 9060 XT`) |
| **Total** | **`450/450 PASSED`** | **0** | **`0.000000`** | **PASS** |

### 3.2 Legacy Suite: 4 Counterbalanced AB/BA Pairs vs. Immutable RC11 & 2 Pairs vs. Frozen RC4

| Metric | Frozen RC4 (`64K`) | Immutable RC11 | **RC12 (`1b0c4351c`)** | RC12 vs. RC11 (4-pair) | RC12 vs. RC4 (2-pair) |
|---|---:|---:|---:|---:|---:|
| `conc_2x64k` (tok/s) | 81.69 | 122.66 | **135.00** | **+10.06%** (`4/0/0`) | **+65.37%** (`2/0/0`) |
| `agent_16k_cached` TTFT (ms) | 432.15 | 380.85 | **312.00** | **-18.21%** (`4/0/0`) | **-27.97%** (`2/0/0`) |
| `agent_16k_cold` prefill (tok/s) | 560.57 | 1,041.84 | **1,041.53** | -0.07% (neutral) | **+85.70%** (`2/0/0`) |
| `agent_16k_cold` TTFT (ms) | 28,313.5 | 15,269.4 | **15,272.9** | +0.07% (neutral) | **-46.03%** (`2/0/0`) |
| `agent_16k_cached` decode (tok/s) | 70.55 | 92.12 | **92.10** | -0.21% (neutral) | **+30.41%** (`2/0/0`) |
| `short6_pp_gm` prefill (tok/s) | 266.76 | 388.19 | **388.62** | +0.11% (neutral) | **+44.46%** (`2/0/0`) |
| `core5_gm` decode (tok/s) | 87.41 | 98.41 | **97.77** | -0.67% (noise band) | **+11.60%** (`2/0/0`) |
| `all6_gm` decode (tok/s) | 82.66 | 93.98 | **93.47** | -0.58% (noise band) | **+12.87%** (`2/0/0`) |
| `61K` near-capacity prefill (tok/s) | 465.1 | 884.14 | **883.99** | -0.02% (neutral) | **+90.06%** |
| `61K` near-capacity TTFT (s) | 129.86 | 68.34 | **68.35** | +0.01% (`+0.01 s`) | **-47.37%** (`-61.51 s`) |
| Golden RC4 SHA-256 parity | ref | 4/4 | **4/4** | 100% exact | 100% exact |
| `61K` needle & SHA (`b4e3662fae33e853`) | — | 2/2 exact | **2/2 exact** | 100% exact | — |

### 3.3 Bench v2 Suite: 2 Counterbalanced AB/BA Pairs vs. Immutable RC11 (Full `48K` Block, `--slot-prompt-similarity 0.05`)

| Bench v2 Metric | Immutable RC11 | **RC12 (`1b0c4351c`)** | Delta vs. RC11 |
|---|---:|---:|---:|
| `ctx16k_cached_256` TTFT (ms) | 381.80 | **312.50** | **-18.15%** |
| `ctx48k_cached_256` TTFT (ms) | 457.85 | **389.00** | **-15.04%** |
| `conc_2x64k_16k` agg decode (tok/s) | 72.81 | **74.58** | **+2.42%** |
| Hermes 3-turn `--reasoning auto` wall (s) | 17.31 | **17.23** | **-0.48%** |
| Hermes T2 prefill (`cache=743`, tok/s) | 1,042.76 | **1,044.20** | +0.14% |
| Hermes T3 decode (`hit=97.89%`, tok/s) | 73.01 | **73.03** | +0.03% |
| `ctx16k_cold` prefill (tok/s) / TTFT (s) | 1,017.23 / 17.64 | **1,016.12 / 17.66** | -0.11% / +0.09% |
| `ctx16k_cached_256` decode (tok/s) | 61.25 | **61.17** | -0.14% |
| `ctx48k_cold` prefill (tok/s) / TTFT (s) | 895.89 / 59.64 | **895.38 / 59.68** | -0.06% / +0.06% |
| `ctx48k_cached_256` decode (tok/s) | 50.84 | **50.85** | +0.02% |
| Mixed contention decode / prefill (tok/s) | 14.86 / 980.80 | **14.86 / 980.89** | 0.00% / +0.01% |
| Peak VRAM (`2×64K`, MiB) | 11,753.77 | **11,753.47** | -0.30 MiB (`<= 12,800`) |
| Peak GPU junction (°C) | 94.0 | **94.0** | 0.0 °C (`< 101 °C`) |

### 3.4 Fidelity, Grammar, GDN Rollback, & Perplexity Gates

| Gate | Requirement | RC12 Measured | Status |
|---|---|---|---|
| Stochastic `T=0.8` (`color_word`, `digit_pick`, `fruit_pick`) | `TV = 0, JSD = 0` (`30/30` seeds vs. `d=0`) | `TV = 0.000000, JSD = 0.000000` (`30/30` each) | **PASS** |
| Strict JSON grammar `T=0.8` | `20/20` valid | `20/20` valid | **PASS** |
| Grammar `d=5` (`LLAMA_MTP_GRAMMAR_D5=1`) | `3/3` valid, bit-exact vs. `d=4` | `3/3` valid, bit-exact (`104.58 → 108.35 tok/s`) | **PASS** |
| GDN Multi-Turn Rollback Parity (`d=5` vs. `d=0`) | `4/4` canonical + `8/8` extended bit-exact | **`4/4` AND `8/8` bit-exact** | **PASS** |
| Frozen Perplexity (`c=512`, 20 chunks, `q8_0` KV) | `<= 11.067` | **`11.0366 ± 0.47231`** (identical to RC11) | **PASS** |

---

## 4. Profiled, Retired, and Skipped Sprint 9 Tracks

Strict adherence to Phase 0 micro-profiling and kill gates kept RC12 lean and regression-free:

- **Phase 2a (Defer `ctx_dft` `process()` into `draft()` step 0):** Profiled and **killed/reverted** (`< +0.25%` on 16K/48K, `-2.82%` on `2×64K` due to variable-batch graph churn; RC11 already has `n_rs_tgt=5` + `BONSAI_DRAFT_KV_ONLY=1` taking only `0.23–0.37 ms/cycle`).
- **Phase 3 (`FLASH_ATTN_EXT` Decode BW & `-ctv q4_0`):** Systematically tested four approaches and **retired/reverted** all per kill gate:
  - Zero-code `-ctk q8_0 -ctv q4_0`: passed PPL (`11.0419`) & needles and saved 1 GiB VRAM, but regressed `16K/48K/61K` prefill `-18.7% / -37.1% / -40.6%` (bypassing INT8 FA V2) and `48K` cached decode `-0.6%`.
  - Coalesced `u32` `Q8_0` decode in `flash_attn_cm1.comp` (`FAST_Q8_DEC`): `+5.0%` to `+8.6%` slower FA at `48K p=1/4`.
  - `FA_SCALAR` (`MMQ` `dotPacked4x8EXT`, all `Br`/`Bc`/`row_split`/Wave32 variants): `+144%` to `+351%` slower (`27.0–49.8 ms` vs. `11.0 ms`).
  - `SHMEM_STAGING=1` (eliminating 31/32 K barriers & 7/8 V barriers) and `Wave32 2sg/4sg`: `+1.7%` to `+290%` slower (`47 KiB` LDS halves WG occupancy). Confirmed RC11's `flash_attn_cm1.comp` is already occupancy-optimal for `Q8_0` KV decode.
- **Phase 4 (`GATED_DELTA_NET` CM1 Prefill & Pre-Transposed `V`):**
  - Track 4a (`NO_CM_M1` LDS-staged `bf16` `coopmat1` `gated_delta_net_cm.comp` for `V=32/128`, Wave32/64, non-replay + replay): compiled cleanly and passed `150/150` audit, but all four configs ran `+18.9%` to `+161.3%` slower than RC11's scalar subgroup GDN scan at `M=512` (`28.09–63.76 ms` vs. `23.34–24.40 ms`) due to the `3×` bf16 split `PRODUCT()` and `50 KiB` LDS 1-WG/CU limit → **killed/reverted**.
  - Track 4b (`fl_store_v()` pre-transposed FP16 `V`): Amdahl ceiling `<= +0.77%` on `61K` TTFT (`< +1.5%` kill gate) → **skipped**.
- **Phase 5 (2-Branch MTP Tree Speculation):** **Skipped** by first-principles architectural analysis — 48/64 layers are recurrent `GATED_DELTA_NET` (`150 MiB` recurrent state with no attention mask), so evaluating two branches requires `n_seqs=2` state cloning per cycle plus `N >= 6` target verify (crossing the `Br=32` 2-pass KV cliff at `48K`, `+8.8 ms` FA alone), yielding `~-15%` net regression.

---

## 5. Live Cutover Verification

- Immutable release promoted to `releases/rc12-vulkan-bonsai` (`chmod -R a-w`) with freeze manifest `config/rc12_freeze.json` (`chmod 0444`).
- Live Hermes launcher (`run-model`) and `config.yaml` backed up (`run-model.rc11.bak`, `config.yaml.rc11.bak`) and cut over to `releases/rc12-vulkan-bonsai` / `bonsai-rc12` / `config/rc12_freeze.json` / `1b0c4351c` (`17/17` file SHA-256 verification passed).
- Verified live on RX 9060 XT (`card1` `runtime_status=active`, steady-state VRAM `11,481 / 16,304 MiB`, `4,823 MiB` headroom): all 3 Hermes user services `active (running)`, `/health` `ok`, `/props` reporting `bonsai-rc12` / `total_slots: 2` / `n_ctx: 65536`, and all live smoke checks (`--reasoning auto`, `enable_thinking: false`, strict JSON schema) passed.
