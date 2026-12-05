# RC12 Source Handoff (`1b0c4351c`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC12 (`1b0c4351ce4c1656796f1c5cda9ff8b6798c2ef6`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC12 tree (`124d459020dd196366f7bf7641523f5c155cc99c`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC11 (`bfcac5ab5`):**
   - Apply `patches/09-rc11-to-rc12-1b0c4351c.patch` (`2 files changed, +48/-7`) on top of RC11 (`bfcac5ab5`, see `../rc11-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc12-1b0c4351c.patch` (`25 files changed, +3353/-151`) directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC12 Adds Over RC11

- **RC12a Phase 1 (`4faf645f2`, `GGML_VK_FA_GQA_N16=1`, default ON, bit-exact):**
  - Extends `ggml_vk_flash_attn` chunked `gqa_q_batch` from `N <= 8` to `N <= 16` (with an explicit `gqa_q_batch == 1` guard on `use_mask_opt`), eliminating the `2.31×–4.36×` `FLASH_ATTN_EXT` cliff at `N = 10..16` (`-56.8%` at `16K N=10`, `-45.0%` at `48K N=12`, `-40.9%` at `48K N=10`, `-34.9%` at `48K N=16`).
  - Adds a context-aware 2-slot concurrent adaptive MTP cap in `tools/server/server-context.cpp` (`d=5` for `n_past < 8192` with `temp < 0.5` and `spec_ema_acc >= 0.55`; preserves `d=3` `M <= 8` sweet spot for `n_past >= 8192`).
  - Boosts Legacy `2×64K` concurrent decode from `122.66 → 135.00 tok/s` (**`+10.06%`**, `4/0/0` wins vs. RC11; **`+65.37%`** vs. Frozen RC4) with `100%` golden RC4 SHA-256 parity.
- **RC12a Phase 2 (`1b0c4351c`, `LLAMA_MTP_FAST_SPEC=1`, default ON, bit-exact):**
  - Skips the exact duplicate ~170 MiB GPU→CPU GDN prompt checkpoint copy (`create_checkpoint()`) on cached turns when `slot.prompt.checkpoints.back()` already covers the exact `pos_min`/`pos_max` range just restored, and recycles superseded checkpoint `shared_ptr` buffers when uniquely owned.
  - Cuts Legacy `16K` cached TTFT from `380.85 → 312.00 ms` (**`-18.21%`**, `4/0/0`), Bench v2 `16K` cached TTFT from `381.80 → 312.50 ms` (**`-18.15%`**), and Bench v2 `48K` cached TTFT from `457.85 → 389.00 ms` (**`-15.04%`**), while lifting Bench v2 `2×64K 16K` concurrent throughput by **`+2.42%`** (`72.81 → 74.58 tok/s`) with zero decode/VRAM overhead and `4/4` & `8/8` bit-exact GDN rollback parity.

## Contents

- `patches/09-rc11-to-rc12-1b0c4351c.patch` — incremental patch from RC11 (`bfcac5ab5`) to RC12 (`1b0c4351c`).
- `patches/rc4-to-rc12-1b0c4351c.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC12 (`1b0c4351c`).
- `profiles/rc12_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles (`LLAMA_MTP_FAST_SPEC=0`, RC11-compat, RC10-compat, RC9-compat, no-gpu-argmax, no-mtp).
- `profiles/rc12_freeze.json` — SHA-256 inventory of the 15 immutable RC12 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with `-DGGML_VULKAN=ON` and explicitly pointing `-DVulkan_GLSLC_EXECUTABLE` to a Vulkan SDK `glslc` that supports `GL_EXT_integer_dot_product` and `GL_KHR_cooperative_matrix` (avoid older distro `/bin/glslc`):

```bash
cmake -S . -B build/v9-rc12-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/bin/glslc \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
ninja -C build/v9-rc12-clean -j4 llama-server llama-bench llama-perplexity llama-cli
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
