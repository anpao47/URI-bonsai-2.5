# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC9 (`ced1860b5`)

- **Status:** Qualified on December 4, 2026 (`450/450` GFX1200 kernel audit across 3× back-to-back runs with `5x_rep_diff = 0.000000`, **undefeated `4/0/0`** across 4 counterbalanced AB/BA pairs vs. immutable RC8 + **`2/0/0`** vs. Frozen RC4 on all 8 decode/concurrent/prefill metrics, `4/4` exact golden RC4 SHA-256 pairs, `TV = 0.0 / JSD = 0.0` stochastic parity at `T = 0.8` across `30/30` exact seeds, `20/20` valid JSON on `grammar_T08`, `4/4` stateful GDN rollback parity, exact `61K` SHA-256 `b4e3662fae33e853` in **`79.84 s`**, perplexity `11.0366 ± 0.4723` vs. Frozen RC4 `11.0670`), promoted as an immutable read-only release, and cut over to live Hermes (`2×64K`, `--reasoning auto`, alias `bonsai-rc9`, steady-state VRAM `11,515 / 16,304 MiB`).
- **Immutable rollback references:** **RC8 (`868a53440`)**, **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain intact and untouched on disk.

| Metric | Frozen RC4 (`64K`) | RC7 (`78a6566ba`) | RC8 (`868a53440`) | **RC9 (`ced1860b5`)** | RC9 vs. RC8 | RC9 vs. RC4 |
|---|---:|---:|---:|---:|---:|---:|
| `agent_16k_cold` prefill (tok/s / TTFT) | 558.7 (`28.41 s`) | 752.5 (`21.11 s`) | 883.0 (`18.00 s`) | **958.6 (`16.59 s`)** | **+8.51%** (**`-1.41 s`**, `4/0/0`) | **+71.44%** (**`-11.81 s`**, `2/0/0`) |
| `61K` near-capacity prefill (`60,387` tok) | 465.1 (`129.86 s`) | 621.2 (`97.25 s`) | 710.4 (`85.05 s`) | **756.7 (`79.84 s`)** | **+6.53%** (**`-5.21 s`**) | **+62.70%** (**`-50.02 s`**) |
| `short6_pp_gm` prefill (tok/s) | 263.79 | 329.39 | 365.26 | **382.34** | **+5.28%** (`4/0/0`) | **+44.87%** (`2/0/0`) |
| `agent_16k_cached` TTFT / decode (tg) | 429.8 ms / 70.20 | 380.7 ms / 89.69 | 393.1 ms / 88.97 | **380.5 ms / 91.91** | **-2.98% TTFT / +3.58% tg** (`4/0/0`) | **-11.03% TTFT / +30.23% tg** (`2/0/0`) |
| `core5_gm` decode (tok/s) | 87.08 | 95.04 | 94.55 | **97.15** | **+2.64%** (`4/0/0`) | **+12.19%** (`2/0/0`) |
| `all6_gm` decode (tok/s) | 82.34 | 91.00 | 90.55 | **92.93** | **+2.46%** (`4/0/0`) | **+13.40%** (`2/0/0`) |
| `2×64K` concurrent decode (tok/s) | 81.80 | 95.27 | 96.25 | **103.13** | **+7.03%** (`4/0/0`) | **+26.16%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | 11.0366 ± 0.4723 | 11.0366 ± 0.4723 | **11.0366 ± 0.4723** | +0.0000 (identical) | **-0.0304** (passes `<= 11.067`) |

## Repository Guide

- **[Sprint 7 (RC10) phased optimization plan & handoff (2026-12-04)](docs/RC10-PHASED-SPRINT-PLAN-2026-12-04.md)** — next-sprint phased roadmap combining **RC10a** (skinny-batch RDNA4 INT8 WMMA `BN=16` `mul_mmq_cm1` for decode/verify `M=4..16` + conditional deeper adaptive MTP `2×64K d=4` / `1×64K d=6..7` & width-2 branching) and **RC10b** (fused `gate+up+SwiGLU` `PTQ1_0` `mul_mmq_cm1` for `m=17408` targeting `16K > 1,000 tok/s`, small-M F32 GDN `alpha`/`beta` fix, RDNA4 `FLASH_ATTN_EXT` `D=256 q8_0` tuning, and `-ub 1024` validation).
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
