# URI Ternary Bonsai 2.5 on RX 9060 XT

Source provenance, qualification history, and optimization roadmap for **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV). The objective is reliable, low-latency **Hermes** agentic inference and Librarian work, with every gain measured on URI (`RX 9060 XT 16 GiB`) under strict numerical, stochastic, and parity gates rather than inferred from microbenchmarks.

## Current Recommended Release — RC5.1 (`ab1b52a03`)

- **Status:** Qualified on December 3, 2026 (`150/150` kernel audit, `100%` golden SHA-256 parity across 6 counterbalanced AB/BA pairs, `TV = 0.0 / JSD = 0.0` stochastic parity at `T = 0.8`, perplexity improved `11.0670 → 11.0330`), promoted as an immutable read-only release, and cut over to live Hermes (`2×64K`, `--reasoning auto`).
- **Frozen RC4 (`086933edd`)** remains intact and untouched as the immutable rollback reference.

| Metric | Frozen RC4 `64K` | Frozen RC4 `248K` | **RC5.1 (`ab1b52a03`)** | Gain vs. RC4 |
|---|---:|---:|---:|---:|
| `core5_gm` decode (tok/s) | 85.89 | 83.61 | **89.50** | **+4.01%** (`6/0/0`) / **+7.3%** vs. `248K` |
| `all6_gm` decode (tok/s) | 81.27 | 81.69 | **85.81** | **+5.44%** (`6/0/0`) / **+5.2%** vs. `248K` |
| `2×64K` concurrent decode (tok/s) | 81.09 | 79.45 | **91.22** | **+12.54%** (`6/0/0`) / **+14.3%** vs. `248K` |
| `multilingual_cjk_eu` decode (tok/s) | 61.55 | — | **69.44** | **+12.85%** (`6/0/0`, `+18.8%` pp) |
| `agent_16k_cold` prefill (tok/s / TTFT) | — | 559.1 (`28.39 s`) | **633.6 (`25.05 s`)** | **+13.3%** (`-3.34 s` TTFT) |
| `agent_16k_cached` TTFT / decode | — | 422.5 ms / 81.96 | **399.3 ms / 84.78** | **-5.5% TTFT / +3.4% tg** |
| `61K` near-capacity cold prefill (`60,387` tok) | 465.1 (`129.86 s`) | — | **538.3 (`112.22 s`)** | **+15.7%** (**`-17.64 s` TTFT**, exact needle) |
| Perplexity (`c=512`, 20 chunks, `q8_0` KV) | 11.0670 ± 0.4743 | — | **11.0330 ± 0.4720** | **-0.034** (improved via INT32→FP32 WMMA) |

## Repository Guide

- **[RC5.1 source handoff](rc5.1-handoff/README.md)** — ordered patches over RC4 (`086933edd..ab1b52a03`), [checksum manifest](rc5.1-handoff/MANIFEST.sha256), portable [RC5.1 serving profiles](rc5.1-handoff/profiles/rc5.1_profiles.env), and [freeze manifest](rc5.1-handoff/profiles/rc5.1_freeze.json).
- **[RC5.1 qualification report (2026-12-03)](docs/RC5_1-QUALIFICATION-2026-12-03.md)** — full Sprint 1 (RC5) + Sprint 2 (RC5.1) engineering stack, AB/BA tables, 16K/61K prefill, grammar `d=5`, perplexity, stochastic/GDN gates, and retired experiments.
- **[Hermes RC5.1 prefix-cache audit & cutover (2026-12-03)](docs/HERMES-RC5_1-CUTOVER-2026-12-03.md)** — `1×64K` vs. `2×64K` multi-turn tool-loop + subagent prefix-cache benchmark (`99.86%` cache hit, `297 ms` Turn 2, `414.9 ms` Turn 3) and rollback hierarchy.
- **[Sprint 3 (RC6) further optimization plan (2026-12-03)](docs/SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)** — profiler-grounded roadmap for further prefill, GDN decode, draft-loop, and Hermes system gains.
- **[Handoff & continuation log](docs/HANDOFF.md)** — current operational state plus the preserved December 2, 2026 pause record.
- **[Neon’s exact RC4 source handoff](rc4-handoff/README.md)** — immutable RC4 baseline provenance, [40-file manifest](rc4-handoff/MANIFEST.sha256), ordered patches, portable profiles, synthetic fixtures, and reproduction scripts.
- **[Astra’s continuation and prior gate record](docs/ASTRA-CONTINUATION.md)**.

The repo does not include model weights, compiled executables, private benchmark logs, live service configuration, or credentials.
