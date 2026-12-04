# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC6 (`570f2387f`)

- **Status:** Qualified on December 3, 2026 (`750/750` GFX1200 kernel audit with `5x_rep_diff = 0.000000`, 4 counterbalanced AB/BA pairs vs. immutable RC5.1 + 2 pairs vs. Frozen RC4, `TV = 0.0 / JSD = 0.0` stochastic parity at `T = 0.8`, `4/4` stateful GDN rollback parity, exact `61K` SHA-256 `b4e3662fae33e853`, perplexity `11.0366 ± 0.4723` vs. Frozen RC4 `11.0670`), promoted as an immutable read-only release, and cut over to live Hermes (`2×64K`, `--reasoning auto`).
- **Immutable rollback references:** Both **RC5.1 (`ab1b52a03`)** and **Frozen RC4 (`086933edd`)** remain intact and untouched on disk.

| Metric | Frozen RC4 (`64K`) | RC5.1 (`ab1b52a03`) | **RC6 (`570f2387f`)** | RC6 vs. RC5.1 | RC6 vs. RC4 |
|---|---:|---:|---:|---:|---:|
| `agent_16k_cold` prefill (tok/s / TTFT) | 559.8 (`28.35 s`) | 635.5 (`24.98 s`) | **715.9 (`22.19 s`)** | **+12.65%** (`-2.80 s`, `4/0/0`) | **+27.61%** (**`-6.12 s`**) |
| `61K` near-capacity prefill (`60,387` tok) | 465.1 (`129.86 s`) | 539.2 (`112.02 s`) | **595.9 (`101.38 s`)** | **+10.52%** (**`-10.64 s`**) | **+28.12%** (**`-28.48 s`**) |
| `short6_pp_gm` prefill (tok/s) | 265.67 | 297.95 | **322.14** | **+8.22%** (`4/0/0`) | **+20.35%** |
| `agent_16k_cached` TTFT / decode (tg) | 427.6 ms / 70.39 | 398.9 ms / 85.66 | **384.5 ms / 86.25** | **-3.87% TTFT / +0.81% tg** (`4/0/0`) | **-9.05% TTFT / +22.92% tg** |
| `core5_gm` decode (tok/s) | 87.09 | 90.64 | **90.94** | **+0.21%** (parity) | **+4.24%** (`2/0/0`) |
| `all6_gm` decode (tok/s) | 82.36 | 86.85 | **87.08** | **+0.24%** (`3/1/0`) | **+5.59%** (`2/0/0`) |
| `2×64K` concurrent decode (tok/s) | 81.96 | 92.68 | **92.06** | -0.68% (within noise) | **+12.18%** (`2/0/0`) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | 11.0330 ± 0.4720 | **11.0366 ± 0.4723** | +0.0036 | **-0.0304** (passes `<= 11.067`) |

## Repository Guide

- **[Sprint 4 (RC7) phased optimization plan & handoff (2026-12-03)](docs/RC7-PHASED-SPRINT-PLAN-2026-12-03.md)** — next-sprint phased roadmap (Phase 0 Hermes/ubatch audit, Phase 1 `GLU+MUL` fusion, Phase 2 graph-level GDN replay cleanup, Phase 3 draft-loop GPU `ARGMAX`, conditional Phase 4 `61K` FlashAttention KV reuse, and Phase 5 clean qualification & promotion).
- **[RC6 source handoff](rc6-handoff/README.md)** — incremental RC5.1→RC6 (`03-rc5.1-to-rc6-570f2387f.patch`) and cumulative RC4→RC6 (`rc4-to-rc6-570f2387f.patch`) patches, [checksum manifest](rc6-handoff/MANIFEST.sha256), portable [RC6 serving profiles](rc6-handoff/profiles/rc6_profiles.env), and [freeze manifest](rc6-handoff/profiles/rc6_freeze.json).
- **[RC6 qualification & cutover report (2026-12-03)](docs/RC6-QUALIFICATION-2026-12-03.md)** — Sprint 3 engineering stack (`Q8_128` Hadamard INT8 WMMA + `h`-outer streaming + fused `CM1_ADD`), GFX1200 `750/750` op-audit, counterbalanced AB/BA tables vs. RC5.1 & RC4, `61K` needle, fidelity gates, retired Sprint 3 tracks, and live Hermes cutover verification.
- **[RC5.1 source handoff](rc5.1-handoff/README.md)** & **[RC5.1 qualification report (2026-12-03)](docs/RC5_1-QUALIFICATION-2026-12-03.md)** — Sprint 1 (RC5) + Sprint 2 (RC5.1) provenance and immutable intermediate release.
- **[Hermes RC5.1 prefix-cache audit & cutover (2026-12-03)](docs/HERMES-RC5_1-CUTOVER-2026-12-03.md)** — `1×64K` vs. `2×64K` multi-turn tool-loop + subagent prefix-cache benchmark (`99.86%` cache hit).
- **[Sprint 3 (RC6) further optimization plan (2026-12-03)](docs/SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)** — profiler-grounded design plan that produced RC6.
- **[Handoff & continuation log](docs/HANDOFF.md)** — current RC6 operational state, RC5.1 record, and preserved December 2, 2026 pause record.
- **[Neon’s exact RC4 source handoff](rc4-handoff/README.md)** — immutable RC4 baseline provenance, [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- **[Astra’s continuation and prior gate record](docs/ASTRA-CONTINUATION.md)**.

The repo does not include model weights, compiled executables, private benchmark logs, live service configuration, or credentials.
