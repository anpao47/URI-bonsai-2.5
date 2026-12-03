# RC5.1 (`ab1b52a03`) Source Handoff — Ternary Bonsai 2.5 27B on RX 9060 XT

Exact source provenance, ordered patches over frozen RC4 (`086933edd`), portable serving profiles, and freeze manifest for **RC5.1 (`ab1b52a035d280565c27fda90f87068b198eca02`)**.

## 1. Git Ancestry & Commit Identity

| Milestone | Commit SHA | Tree SHA | Diff vs. Parent |
|---|---|---|---|
| Upstream `llama.cpp` b12760 | `d9dae03443bd8cae19b2ecd75d5da316b0b238e7` | — | Upstream base |
| Immutable Frozen RC4 | `086933edd77aa4d1214d9fb3c499b4e3182abc5a` | `e351ae9ce84b343ba10a77047f46e7ee22c38f3b` | See [rc4-handoff](../rc4-handoff/README.md) |
| Sprint 1 — RC5 | `76f7ba73fcb9b46aab99b4b8b3273a6ed146d04d` | `0b392439e7a16a3162974f0ec5b098ee4c318708` | `10 files changed, +228/-28` |
| **Sprint 2 — RC5.1 (Qualified & Live)** | **`ab1b52a035d280565c27fda90f87068b198eca02`** | **`b1450bc6f033ff695f83a9390d792e458838be3b`** | `5 files changed, +192/-18` (**`13 files, +420/-46`** vs. RC4) |

## 2. Contents

- `patches/01-rc4-to-rc5-76f7ba73f.patch` — Sprint 1 (RDNA 4 per-`N` Wave32 `N>=4` + `CG<=6`, multi-column `MUL_MAT_ADD` fusion, K/V-only single-layer draft catch-up, unified `DVM2` prefix-nested draft vocab `64K ⊂ 128K ⊂ 248K` with O(1) online promotion, Adaptive MTP v4 `2×64K` `d2d2`).
- `patches/02-rc5-to-rc5.1-ab1b52a03.patch` — Sprint 2 (RDNA 4 `PTQ1_0` INT8 WMMA prefill `matmul_ptq1_0_q8_1_cm1`, RDNA 4 FlashAttention `kvsep` LDS staging for `HSK/HSV >= 256`, grammar-only `d=5` Adaptive MTP).
- `patches/rc4-to-rc5.1-ab1b52a03.patch` — Cumulative patch (`086933edd..ab1b52a03`, SHA-256 `e3f46b08f3cb3229cfb69dac32685210cf3766285cfdbeb8617b3ee614b9b357`).
- `profiles/rc5.1_profiles.env` — Portable serving profiles (`1×64K`, `2×64K`, `2×64K --reasoning auto`, and zero-recompile fallback modes).
- `profiles/rc5.1_freeze.json` — Release freeze manifest with all 15 binary/shared-library SHA-256 digests and unified `DVM2` draft vocab checksum (`85ec292ef69fe3379a4687fd05697a4c1778ed953d2a8395afdc558131ecf3d6`).
- `MANIFEST.sha256` — SHA-256 checksums of all files in `rc5.1-handoff/`.

## 3. Clean Reproduction Build (Inside `neon-bonsai-lab`)

Always perform a **fresh, cache-disabled Ninja build** (never an incremental rebuild over stale Vulkan shader objects):

```bash
# 1. Start from a clean checkout of RC4 (086933edd77aa4d1214d9fb3c499b4e3182abc5a)
git checkout -b exp/rc5.1-repro 086933edd77aa4d1214d9fb3c499b4e3182abc5a

# 2. Apply ordered patches (or apply patches/rc4-to-rc5.1-ab1b52a03.patch directly)
git apply --check rc5.1-handoff/patches/01-rc4-to-rc5-76f7ba73f.patch
git apply rc5.1-handoff/patches/01-rc4-to-rc5-76f7ba73f.patch
git apply --check rc5.1-handoff/patches/02-rc5-to-rc5.1-ab1b52a03.patch
git apply rc5.1-handoff/patches/02-rc5-to-rc5.1-ab1b52a03.patch

# 3. Clean Ninja build with Vulkan SDK glslc
cmake -S . -B build/v2-rc51-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build/v2-rc51-clean --target llama-server llama-bench llama-perplexity test-ptq1-op-audit -j"$(nproc)"
```

> **Note:** A matching source tree does not imply byte-identical ELF binaries across toolchains; verify `test-ptq1-op-audit` (`150/150 PASSED, 5x_rep_diff = 0.000000`) and counterbalanced AB/BA parity on URI after transfer.

## 4. Related Documentation

- [RC5.1 Qualification Report](../docs/RC5_1-QUALIFICATION-2026-12-03.md)
- [Hermes Prefix-Cache Audit & RC5.1 Cutover](../docs/HERMES-RC5_1-CUTOVER-2026-12-03.md)
- [Sprint 3 (RC6) Further Optimization Plan](../docs/SPRINT3-OPTIMIZATION-PLAN-2026-12-03.md)
