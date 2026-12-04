# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC10 (`dcc1bfd7c`)

- **Status:** Qualified on December 4, 2026 (`450/450` GFX1200 kernel audit across 3× back-to-back runs with `5x_rep_diff = 0.000000`, `4/0/0` vs. immutable RC9 on `2×64K` concurrent decode **`+18.75%`** & `16K` cold prefill **`+7.05%`** breaking **`1,000 tok/s`** + undefeated **`2/0/0`** vs. Frozen RC4 on all 8 decode/concurrent/prefill metrics, `4/4` exact golden RC4 SHA-256 pairs, `TV = 0.0 / JSD = 0.0` stochastic parity at `T = 0.8` across `30/30` exact seeds, `20/20` valid JSON on `grammar_T08`, `4/4` stateful GDN rollback parity, exact `61K` SHA-256 `b4e3662fae33e853` in **`71.88 s`** (`-7.94 s` vs. RC9 / **`-57.98 s`** vs. RC4), perplexity `11.0366 ± 0.4723` vs. Frozen RC4 `11.0670`), promoted as an immutable read-only release, and cut over to live Hermes (`2×64K`, `--reasoning auto`, alias `bonsai-rc10`, steady-state VRAM `11,481 / 16,304 MiB`, `~34 MiB` below RC9).
- **Immutable rollback references:** **RC9 (`ced1860b5`)**, **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain intact and untouched on disk.

| Metric | Frozen RC4 (`64K`) | RC8 (`868a53440`) | RC9 (`ced1860b5`) | **RC10 (`dcc1bfd7c`)** | RC10 vs. RC9 | RC10 vs. RC4 |
|---|---:|---:|---:|---:|---:|---:|
| `2×64K` concurrent decode (tok/s) | 81.90 | 96.25 | 103.33 | **122.74** | **+18.75%** (`4/0/0`) | **+49.60%** (`2/0/0`) |
| `agent_16k_cold` prefill (tok/s / TTFT) | 559.2 (`28.38 s`) | 883.0 (`18.00 s`) | 959.3 (`16.58 s`) | **1,027.6 (`15.48 s`)** | **+7.05%** (**`-1.10 s`**, `4/0/0`) | **+83.52%** (**`-12.88 s`**, `2/0/0`) |
| `61K` near-capacity prefill (`60,387` tok) | 465.1 (`129.86 s`) | 710.4 (`85.05 s`) | 756.9 (`79.82 s`) | **840.5 (`71.88 s`)** | **+11.05%** (**`-7.94 s`**) | **+80.72%** (**`-57.98 s`**) |
| `short6_pp_gm` prefill (tok/s) | 268.74 | 365.26 | 388.49 | **387.89** | -0.24% | **+44.06%** (`2/0/0`) |
| `agent_16k_cached` TTFT / decode (tg) | 430.2 ms / 70.21 | 393.1 ms / 88.97 | 380.5 ms / 91.64 | **379.5 ms / 91.84** | -0.11% TTFT / +0.42% tg | **-11.84% TTFT / +30.61% tg** (`2/0/0`) |
| `core5_gm` decode (tok/s) | 87.11 | 94.55 | 96.83 | **97.84** | +0.61% | **+12.82%** (`2/0/0`) |
| `all6_gm` decode (tok/s) | 82.36 | 90.55 | 92.72 | **93.52** | +0.48% | **+13.95%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | 11.0366 ± 0.4723 | 11.0366 ± 0.4723 | **11.0366 ± 0.4723** | +0.0000 (identical) | **-0.0304** (passes `<= 11.067`) |

## Repository Guide

- **[RC10 source handoff](rc10-handoff/README.md)** — incremental RC9→RC10 (`07-rc9-to-rc10-dcc1bfd7c.patch`) and cumulative RC4→RC10 (`rc4-to-rc10-dcc1bfd7c.patch`) patches, [checksum manifest](rc10-handoff/MANIFEST.sha256), portable [RC10 serving profiles](rc10-handoff/profiles/rc10_profiles.env), and [freeze manifest](rc10-handoff/profiles/rc10_freeze.json).
- **[RC10 qualification & cutover report (2026-12-04)](docs/RC10-QUALIFICATION-2026-12-04.md)** — Sprint 7 engineering stack (RC10a skinny-batch RDNA4 INT8 WMMA `BN=16` `mul_mmq_cm1` for `M=6..16` + RC10b fused dual-weight `PTQ1_GATE_UP_SWIGLU` across 63/63 FFN layers + RDNA4 `D=256` `FLASH_ATTN_EXT` Wave32 `Br=128` & chunked `gqa_q_batch`), 450/450 GFX1200 op audit, AB/BA tables vs. RC9 & RC4, `61K` needle (`71.88 s`), fidelity gates, retired/skipped tracks, and live Hermes cutover verification.
- **[Sprint 7 (RC10) phased optimization plan & handoff (2026-12-04)](docs/RC10-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC10.
- **[RC9 source handoff](rc9-handoff/README.md)** — incremental RC8→RC9 (`06-rc8-to-rc9-ced1860b5.patch`) and cumulative RC4→RC9 (`rc4-to-rc9-ced1860b5.patch`) patches, [checksum manifest](rc9-handoff/MANIFEST.sha256), portable [RC9 serving profiles](rc9-handoff/profiles/rc9_profiles.env), and [freeze manifest](rc9-handoff/profiles/rc9_freeze.json).
- **[RC9 qualification & cutover report (2026-12-04)](docs/RC9-QUALIFICATION-2026-12-04.md)** — Sprint 6 engineering stack (RC9a decode `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` single-pass `M=6..8` + RC9b shared-`src1` `Q8_128` cache & direct `fwht_signed[_swiglu] -> Q8_128` + `mul_mmq_cm1` V3 coalesced epilogue & `BM=64` small-M tile), 450/450 GFX1200 op audit, undefeated 4/0/0 AB/BA tables vs. RC8 & 2/0/0 vs. RC4, `61K` needle (`79.84 s`), fidelity gates, retired/skipped tracks, and live Hermes cutover verification.
- **[Sprint 6 (RC9) phased optimization plan & handoff (2026-12-04)](docs/RC9-PHASED-SPRINT-PLAN-2026-12-04.md)** — profiler-grounded Phase 0–6 plan executed to produce RC9.
- **[RC8 source handoff](rc8-handoff/README.md)** — incremental RC7→RC8 (`05-rc7-to-rc8-868a53440.patch`) and cumulative RC4→RC8 (`rc4-to-rc8-868a53440.patch`) patches, [checksum manifest](rc8-handoff/MANIFEST.sha256), portable [RC8 serving profiles](rc8-handoff/profiles/rc8_profiles.env), and [freeze manifest](rc8-handoff/profiles/rc8_freeze.json).
- **[RC8 qualification & cutover report (2026-12-03)](docs/RC8-QUALIFICATION-2026-12-03.md)** — Sprint 5 engineering stack (RC8a fused GDN `CONCAT+TRANSPOSE+CONT+SSM_CONV+SILU` + RC8b RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` V2), 450/450 GFX1200 op audit, AB/BA tables vs. RC7 & RC4, `61K` needle (`85.37 s`), fidelity gates, retired tracks, and live Hermes cutover verification.
- **[Sprint 5 (RC8) phased optimization plan & handoff (2026-12-03)](docs/RC8-PHASED-SPRINT-PLAN-2026-12-03.md)** — profiler-grounded Phase 0–6 plan executed to produce RC8.
- **[RC7 source handoff](rc7-handoff/README.md)** — incremental RC6→RC7 (`04-rc6-to-rc7-78a6566ba.patch`) and cumulative RC4→RC7 (`rc4-to-rc7-78a6566ba.patch`) patches, [checksum manifest](rc7-handoff/MANIFEST.sha256), portable [RC7 serving profiles](rc7-handoff/profiles/rc7_profiles.env), and [freeze manifest](rc7-handoff/profiles/rc7_freeze.json).
- **[RC7 qualification & cutover report (2026-12-03)](docs/RC7-QUALIFICATION-2026-12-03.md)** — Sprint 4 engineering stack (`fwht_signed_swiglu` + FWHT graph-optimizer protection + speculative target GPU sampling + `set_sampler` fast-path), 450/450 GFX1200 op audit, 4/0/0 AB/BA tables vs. RC6 & RC4, `61K` needle, fidelity gates, retired tracks, and live Hermes cutover verification.
- **[Sprint 4 (RC7) phased optimization plan (2026-12-03)](docs/RC7-PHASED-SPRINT-PLAN-2026-12-03.md)** — profiler-grounded Phase 0–5 plan executed to produce RC7.
- **[RC6 source handoff](rc6-handoff/README.md)** & **[RC6 qualification report (2026-12-03)](docs/RC6-QUALIFICATION-2026-12-03.md)** — Sprint 3 (`Q8_128` Hadamard INT8 WMMA + fused `CM1_ADD`) provenance and immutable release.
- **[RC5.1 source handoff](rc5.1-handoff/README.md)** & **[RC5.1 qualification report (2026-12-03)](docs/RC5_1-QUALIFICATION-2026-12-03.md)** — Sprint 1 (RC5) + Sprint 2 (RC5.1) provenance and immutable intermediate release.
- **[Hermes RC5.1 prefix-cache audit & cutover (2026-12-03)](docs/HERMES-RC5_1-CUTOVER-2026-12-03.md)** — `1×64K` vs. `2×64K` multi-turn tool-loop + subagent prefix-cache benchmark (`99.86%` cache hit).
- **[Sprint 3 (RC6) further optimization plan (2026-12-03)](docs/SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)** — profiler-grounded design plan that produced RC6.
- **[Handoff & continuation log](docs/HANDOFF.md)** — current RC9 operational state, RC8/RC7/RC6/RC5.1 records, and preserved December 2, 2026 pause record.
- **[Neon’s exact RC4 source handoff](rc4-handoff/README.md)** — immutable RC4 baseline provenance, [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- **[Astra’s continuation and prior gate record](docs/ASTRA-CONTINUATION.md)**.

The repo does not include model weights, compiled executables, private benchmark logs, live service configuration, or credentials.
