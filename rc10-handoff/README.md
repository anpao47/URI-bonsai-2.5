# RC10 Source Handoff (`dcc1bfd7c`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC10 (`dcc1bfd7c26a55526ee280f3d33648ddd92f624a`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC10 tree (`720f001821f0f66142db11f3274e1494bdf6c301`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC9 (`ced1860b5`):**
   - Apply `patches/07-rc9-to-rc10-dcc1bfd7c.patch` (`5 files changed, +728/-30`) on top of RC9 (`ced1860b5`, see `../rc9-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc10-dcc1bfd7c.patch` (`23 files changed, +2836/-135`) directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC10 Adds Over RC9

- **RC10a Phase 1 (`d12298cad`, `GGML_VK_PTQ1_CM1_SKINNY=1`, default ON, bit-exact):**
  - Adds a skinny-batch RDNA4 INT8 WMMA (`BM=64, BN=16, BS=128`, 4 Wave32, 72 VGPRs, 0 spills, 11 KB LDS, 10 waves/SIMD, `disable_split_k=true`) path inside `PTQ1_CM1_V3` `mul_mmq_cm1.comp` (supporting regular `MUL_MAT`, fused `MATMUL_ADD`, and direct `fwht_signed -> Q8_128`) for verify/concurrent decode batches `M = 6..16`.
  - Cuts `M=8` verify latency by `-18.7%` and eliminates the `M=10..16` two-pass MMVQ cliff (`2.04×` speedup), driving `2×64K` concurrent decode **`+18.75%`** (`103.33 → 122.74 tok/s`, `4/0/0`).
- **RC10b Phase 3 (`51dd52337`, `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU=1`, default ON, bit-exact):**
  - Adds a dual-weight fused `PTQ1_GATE_UP_SWIGLU` `mul_mmq_cm1` pipeline (`BM=64, BN=128, BS=256`, 8 Wave32, 0 VGPR spills, 27 KB LDS, 8 waves/SIMD, `80.7 TFLOPS` effective) across all **63/63 FFN layers** (`N >= 64`), sharing `B` (`Q8_128`) across `W_gate` and `W_up` with double-buffered prefetch, exact base-3 SWAR unpack, and coalesced V3 SwiGLU epilogue.
  - Protects `{MUL_MAT, MUL_MAT, GLU}` in `ggml_vk_graph_optimize` (`keep_pattern` + interior protection) and allows dead-`X` staging overlap since `X` is already synchronized in disjoint `ctx->prealloc_y`. Breaks `16K` cold prefill past **`1,000 tok/s`** while saving **`~40 MiB` VRAM**.
- **RC10b Phase 4 (`dcc1bfd7c`, `GGML_VK_FA_RDNA4_D256=1`, default ON, bit-exact):**
  - Tunes RDNA4 `D=256` `FLASH_ATTN_EXT` (`q8_0` KV, GQA `6:1`) with native Wave32 `SG=32, Bc=32, NSG=8` (`Br=128`, `FL_VT=true`) in `flash_attn_cm1_flip` for long-context prefill (`n_rows >= 256 && n_kv >= 1024`, raising FA throughput `29.1 → 36.7 TFLOPS`, `+26%`).
  - Adds chunked `gqa_q_batch` in `flash_attn_cm1.comp` with exact `p.ne2` bounds guards for `KV >= 4096` and `N * qk_ratio > 32` (`N=6..8`, `+45%` to `+68%` on `16K`/`49K` verify) plus `sk_mult=4` at `KV >= 16384`.
  - Pushes `61K` near-capacity prefill to **`840.54 tok/s`** (`71.88 s`, **`-7.94 s`** vs. RC9 / **`-57.98 s`** vs. RC4) and `16K` cold prefill to **`1,027.64 tok/s`** (`15.48 s`, **`+7.05%`** vs. RC9 / **`+83.52%`** vs. RC4).

## Contents

- `patches/07-rc9-to-rc10-dcc1bfd7c.patch` — incremental patch from RC9 (`ced1860b5`) to RC10 (`dcc1bfd7c`).
- `patches/rc4-to-rc10-dcc1bfd7c.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC10 (`dcc1bfd7c`).
- `profiles/rc10_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles (`GGML_VK_FA_RDNA4_D256=0`, `GGML_VK_FUSE_PTQ1_GATE_UP_SWIGLU=0`, `GGML_VK_PTQ1_CM1_SKINNY=0`, RC9-compat, no-gpu-argmax, no-mtp).
- `profiles/rc10_freeze.json` — SHA-256 inventory of the 15 immutable RC10 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with `-DGGML_VULKAN=ON` and explicitly pointing `-DVulkan_GLSLC_EXECUTABLE` to a Vulkan SDK `glslc` that supports `GL_EXT_integer_dot_product` and `GL_KHR_cooperative_matrix` (avoid older distro `/bin/glslc`):

```bash
cmake -S . -B build/v7-rc10-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/bin/glslc \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/v7-rc10-clean --target llama-server llama-bench llama-perplexity llama-cli
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
