# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC8 (`868a53440`)

- **Status:** Qualified on December 3, 2026 (`450/450` GFX1200 kernel audit across 3× back-to-back runs with `5x_rep_diff = 0.000000`, 4 counterbalanced AB/BA pairs vs. immutable RC7 + 2 vs. Frozen RC4, `4/4` exact SHA-256 pairs vs. RC7, `TV = 0.0 / JSD = 0.0` stochastic parity at `T = 0.8` across `30/30` exact seeds, `20/20` valid JSON on `grammar_T08`, `4/4` stateful GDN rollback parity, exact `61K` SHA-256 `b4e3662fae33e853`, perplexity `11.0366 ± 0.4723` vs. Frozen RC4 `11.0670`), promoted as an immutable read-only release, and cut over to live Hermes (`2×64K`, `--reasoning auto`, alias `bonsai-rc8`, steady-state VRAM `11,515 / 16,304 MiB`).
- **Immutable rollback references:** **RC7 (`78a6566ba`)**, **RC6 (`570f2387f`)**, **RC5.1 (`ab1b52a03`)**, and **Frozen RC4 (`086933edd`)** all remain intact and untouched on disk.

| Metric | Frozen RC4 (`64K`) | RC6 (`570f2387f`) | RC7 (`78a6566ba`) | **RC8 (`868a53440`)** | RC8 vs. RC7 | RC8 vs. RC4 |
|---|---:|---:|---:|---:|---:|---:|
| `agent_16k_cold` prefill (tok/s / TTFT) | 559.0 (`28.39 s`) | 715.1 (`22.21 s`) | 752.5 (`21.11 s`) | **882.9 (`18.00 s`)** | **+17.28%** (**`-3.11 s`**, `4/0/0`) | **+57.78%** (**`-10.37 s`**) |
| `61K` near-capacity prefill (`60,387` tok) | 465.1 (`129.86 s`) | 595.6 (`101.42 s`) | 621.2 (`97.25 s`) | **707.7 (`85.37 s`)** | **+13.92%** (**`-11.88 s`**) | **+52.16%** (**`-44.49 s`**) |
| `short6_pp_gm` prefill (tok/s) | 267.52 | 321.53 | 329.39 | **371.92** | **+12.76%** (`4/0/0`) | **+39.27%** |
| `agent_16k_cached` TTFT / decode (tg) | 427.3 ms / 70.55 | 384.7 ms / 86.44 | 380.7 ms / 89.69 | **377.5 ms / 89.16** | **-0.83% TTFT / -0.61% tg** | **-11.19% TTFT / +26.79% tg** |
| `core5_gm` decode (tok/s) | 87.38 | 91.06 | 95.04 | **94.39** | `-0.59%` (`<= 1%` budget) | **+7.64%** (`2/0/0`) |
| `all6_gm` decode (tok/s) | 82.59 | 87.27 | 91.00 | **90.50** | `-0.50%` (`<= 1%` budget) | **+9.21%** (`2/0/0`) |
| `2×64K` concurrent decode (tok/s) | 81.83 | 92.26 | 95.27 | **96.37** | **+1.11%** (`4/0/0`) | **+17.77%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | 11.0366 ± 0.4723 | 11.0366 ± 0.4723 | **11.0366 ± 0.4723** | +0.0000 (identical) | **-0.0304** (passes `<= 11.067`) |

## Repository Guide

- **[Sprint 6 (RC9) phased optimization plan & handoff (2026-12-04)](docs/RC9-PHASED-SPRINT-PLAN-2026-12-04.md)** — next-sprint phased roadmap combining **RC9a** (decode `mul_mat_vecq_ptq1_0` → `Q8_128` + RDNA4 `CG=8` unlocking `2×64K d=3` & `1×64K d=6`, plus confidence-gated mid-cycle draft early-exit) and **RC9b** (shared-`src1` `Q8_128` cache + fused `FWHT → Q8_128`, `mul_mmq_cm1` V3 `BM=64` small-M + LDS LUT/double-buffering, and conditional chunkwise parallel WY-form `GATED_DELTA_NET`).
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
- **[Handoff & continuation log](docs/HANDOFF.md)** — current RC8 operational state, RC7/RC6/RC5.1 records, and preserved December 2, 2026 pause record.
- **[Neon’s exact RC4 source handoff](rc4-handoff/README.md)** — immutable RC4 baseline provenance, [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- **[Astra’s continuation and prior gate record](docs/ASTRA-CONTINUATION.md)**.

The repo does not include model weights, compiled executables, private benchmark logs, live service configuration, or credentials.
