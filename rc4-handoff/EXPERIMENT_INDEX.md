# Experiment Index — Accepted vs. Retired & Historical RC1/RC2 Defect Labeling

> **CRITICAL DEFECT NOTICE (Vulkan `mul_mm_funcs.glsl` `narrow_n_cm1` LDS OOB Race):**  
> Commit `996538e35` (PTQ1_0 `mul_mm` v5, `LOAD_VEC_A=16`) omitted a `col >= BM` guard in `load_a_to_shmem`. On RDNA 4 `narrow_n_cm1` tiles (`N = 17..32`, `BM = 32`, `BLOCK_SIZE = 128`), out-of-bounds lanes wrote into adjacent shared memory (`buf_b`), causing nondeterministic corruption (`max_err = 15.2–34.6`, `5x_rep_diff = 18.75–45.97` in the Phase N0 op-level audit).
>
> **Affected commits (HISTORICAL ONLY — NEVER USE AS NUMERICAL OR PRODUCTION FALLBACKS):**
> - `996538e35` (PTQ1_0 V5)
> - `0a6ee0490` (MTP GDN replay fix)
> - **`28003e0a0` (RC1)**
> - `fdda9b630`, `ec3c305ad`, `b8c3c04f0`, `7423b1ed6`
> - **`16ac4a9f9` (RC2)**
> - `414de1167`, `029d6adcb` (Sprint 3 pre-fix Adaptive MTP v1/v2)
>
> **Defect resolved in:** `714eb02c6` (**RC3**), `d4473f1ec` (**RC3 fix-only**), `f7acf1692`, and `086933edd` (**RC4** — also adds explicit `idx_m >= p.M` zero-store guard). All pass `150/150` Vulkan-vs-CPU op-level audit with `5x_rep_diff = 0.000000`.

---

## 1. Accepted & Active Changes in RC4 (`086933edd`)

| Order | Commit | Experiment ID(s) | Summary | Status | RC1/RC2 Affected? |
|---:|---|---|---|---|---|
| Base | `d9dae0344` | `H1-screen5`, `P1` | Upstream `ggml-org/llama.cpp` tag `b12760` (`Q2_0` balanced control) | **Base** | No (upstream) |
| 1 | `76c350116` | `P3-clean-rebase` | Clean rebase of Prism Vulkan ternary support (`PTQ1_0`/`PQ2_0`/`PQ2_0M`/`fwht_signed`) from `PrismML-Eng/llama.cpp` `43f31f400` onto `b12760` | **Accepted** | No |
| 2–4 | `5a55de16f`, `03cfdcd89`, `996538e35` | `P3-ptq1-gemm-v1-to-v5` | `PTQ1_0` Vulkan `mul_mm` v1–v5 prefill GEMM vectorization (`LOAD_VEC_A=16`, SWAR trit unpack, shared `pow3`) | **Accepted (fixed in #13)** | **YES — introduced `col >= BM` bug; fixed in `714eb02c6`** |
| 5 | `0a6ee0490` | `PD-vulkan-mtp-gdn-fix` | Restore GPU `GATED_DELTA_NET` replay support for MTP (eliminated 98 CPU/GPU graph splits) | **Accepted** | Historical eval ran pre-fix |
| 6 | `28003e0a0` | `PD-mtp-cg4`, `PF1`–`PF5` | `PTQ1_0` `MMVQ` single-pass `CG=4` (`M=4` in 1 weight pass) + `$ORIGIN` rpath (**RC1**) | **Accepted (kernel); RC1 artifact historical-only** | **YES — RC1 artifact defective (`col >= BM`)** |
| 7 | `fdda9b630` | `PG3-inplace-rs` | Cherry-pick upstream PR `#30139` (`#28841`): read recurrent states in place instead of copying | **Accepted** | Historical eval ran on RC1 base |
| 8 | `ec3c305ad` | `PH1-gqa-fa` | Multi-query GQA batching in `flash_attn_cm1` (single KV pass for MTP `M=2..5`) | **Accepted** | Historical eval ran on RC1 base |
| 9 | `b8c3c04f0` | `PJ1-fwht-shmem` | Signed + Wave32 subgroup-accelerated `fwht_shmem` for `n=1024` Hadamard blocks | **Accepted** | Historical eval ran on RC1 base |
| 10 | `7423b1ed6` | `PI1-mmvq-cg5` | Extend `PTQ1_0` `MMVQ` single-pass `CG` up to `5` (`M=5` single pass) | **Accepted** | Historical eval ran on RC1 base |
| 11 | `16ac4a9f9` | `PH2-fa-occ2`, `PL`, `PM` | RDNA 4 FlashAttention occupancy (`Q_IN_REGS` for `Br=32` GQA + `split_k x4` at `KV >= 16K`) (**RC2**) | **Accepted (kernel); RC2 artifact historical-only** | **YES — RC2 artifact defective (`col >= BM`)** |
| 12 | `029d6adcb` | `S3-T1-v2`, `S3-T4` | Per-slot `dp.n_max` fix + Adaptive MTP v2 (low-churn hysteresis, context-depth cap, `2×64K` `d=1` single-pass concurrency cap) | **Accepted (refined in #15)** | Historical Sprint 3 T1/T4 ran pre-fix |
| 13 | `714eb02c6` | `S3-T5`, `S3-T7`, `S4-N0`, `S4-N1` | **Critical Fix (`col >= BM` guard in `mul_mm_funcs.glsl`)** -> **Immutable RC3** (`150/150` op audit, `8/8` greedy parity, `TV=0, JSD=0`) | **Accepted — Trusted Baseline (RC3)** | **NO (Defect Fixed)** |
| Fix-only | `d4473f1ec` | `S4-N0` | Isolated `16ac4a9f9` + ONLY `col >= BM` fix (no Adaptive MTP) | **Trusted Fix-Only Control** | **NO (Defect Fixed)** |
| 14 | `f7acf1692` | `S4-N2` | Explicit `idx_m >= p.M` zero-store guard + compact read-only draft-only pruned LM-head (`LLAMA_MTP_DRAFT_VOCAB_MAP`, `64K` default, `+70 MiB` VRAM, exact Prism Hadamard rotation, exact Leviathan lossless rejection sampling) | **Accepted in RC4** | **NO** |
| 15 | `086933edd` | `S4-N4A`, `S4-N5`–`N7` | Adaptive MTP v3 (stricter `d3→d4` promotion + fast `d4→d3` demotion; fixes `math_reasoning` & `code_python` regressions; keeps symmetric `d1d1` default) -> **Immutable RC4** (`+3.38%` `1×64K` core GM, `+2.01%` `2×64K` agg, `15/0` wins, `4.02h` soak `0` errors) | **Accepted — Promoted Finalist (RC4)** | **NO** |

---

## 2. Retired, Negative, or Superseded Experiments (Do Not Reopen Without New Evidence)

| Experiment ID | Phase | Commit / Ref | Measured Outcome & Reason for Retirement | RC1/RC2 Defect Note |
|---|---|---|---|---|
| `P3-rocm-kfd-readonly-gate` / `PC-isolated-rocm-7-2-hip` | Phase 3 / C | Isolated bwrap ROCm 7.2 | Functional via `bwrap`, but Vulkan decisively outperformed ROCm/HIP on `PTQ1_0` on `gfx1200`; retired to avoid host ROCm risk | Pre-RC1 |
| `P4-mtp-speculative-eval` | Phase 4 | `996538e35` | Negative before GDN replay fix (98 CPU/GPU graph splits); resolved by `0a6ee0490` | Pre-fix (`996538e35`) |
| `PI1-mmvq-cg6` | Phase I.1 | `50c5ac2e5` (CG6 branch) | `CG=6` regressed due to VGPR spilling / low occupancy; `CG=5` kept, `CG=6` retired | Historical (RC1 base) |
| `PI2-ngram-speculative` | Phase I.2 | RC2 `ngram` sweep | N-gram speculative drafting significantly trailed native MTP on all workloads; retired | Historical (RC2 base) |
| `PK-ptq1-rows2` | Phase K | `exp/rc2-phaseK-ptq1-rows2` (`e6cf45d5e`) | 2-row-per-thread `PTQ1_0` MMVQ regressed/null vs 1-row; retired | Historical (RC2 base) |
| `PH3-kv-precision-lossy` | Phase H.3 | Q4_0 KV ablation | Lower-precision KV (`q4_0`) degraded quality/recall with negligible speed gain over `q8_0`; retired | Historical (RC2 base) |
| `S3-T1-adaptive-v1` | Sprint 3 T1 | `414de1167` | High draft-length churn; superseded by Adaptive MTP v2 (`029d6adcb`) and v3 (`086933edd`) | Historical (pre-fix) |
| `S4-N2-shortlists-16k-32k-v2` | Sprint 4 N2 | `f7acf1692` | `16k` (`69.85`), `32k` (`76.72`), `32k_v2` (`73.57`), `48k_v2` (`78.67`), `64k_v2` (`79.53`) all trailed `64k` v1 (`80.04`) on core geomean; retired (`128k` retained only as optional multilingual toggle) | **NO (post-fix)** |
| `S4-N3-mmvq-cg5-vgpr` | Sprint 4 N3 | `exp/rc4-mmvq-cg5-vgpr` (`b97b115aa`) | Freed ~29 VGPRs (`150/150` audit pass); `-2.96%` on cold `LMHD N=5` but `+6.01%` regression on L3-hot `FFN N=5` from `dsj` L1 reload; retired | **NO (post-fix)** |
| `S4-N4B-asym-2slot-M5` | Sprint 4 N4.B | `086933edd` (`LLAMA_MTP_ASYM_MODE=d2d1\|d3d0\|auto`) | Crossing `M=4 → M=5` regressed `2×64K` aggregate throughput `-19.7%` to `-31.4%` (`84.45 → 65.58/67.80`, `73.56 → 56.87/56.04`) and degraded fairness (`1.23× → 1.74×`); asymmetric `M=5` modes retired, symmetric `d1d1` kept | **NO (post-fix)** |
| `S4-N5-ub128` | Sprint 4 N5 | `086933edd` (`-b 512 -ub 128`) | `-7%` wall-time penalty on mixed workloads (`66.14s → 70.83s`) without beating `b1024/ub256 + sim=0.2 + lane1`; retired | **NO (post-fix)** |

---

## 3. Historical-Only Audit Trail for Reported RC1 / RC2 Numbers

Any earlier Sprint 1–3 report numbers citing **RC1 (`28003e0a0`)** or **RC2 (`16ac4a9f9`)** — including `PF1`–`PF5`, `PM-confirmatory-ab`, `S3-T2`, `S3-T3`, and the RC2 comparator arm of `S3-T7` — were collected on binaries containing the `mul_mm_funcs.glsl` `col >= BM` defect (`N = 17..32`). Those numbers are **historical performance context only**. All **Sprint 4 confirmatory results (`S4-N0`, `S4-N1`, `S4-N2`, `S4-N4`, `S4-N5`, `S4-N6`, `S4-N7.1` `n=15` AB/BA, `S4-N7.2` expanded fidelity + V2 gates, and `S4-N7.3` 4.02-hour soak)** were measured exclusively on defect-free post-fix builds (`d4473f1ec`, `714eb02c6`, `f7acf1692`, `086933edd`).
