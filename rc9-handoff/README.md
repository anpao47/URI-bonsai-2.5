# RC9 Source Handoff (`ced1860b5`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC9 (`ced1860b5663dacf8cc9a1d52fea92f5255ff158`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC9 tree (`c24decc6d6b42c78b231ab1e2488fa99ad69a6fd`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC8 (`868a53440`):**
   - Apply `patches/06-rc8-to-rc9-ced1860b5.patch` (`8 files changed, +780/-37`) on top of RC8 (`868a53440`, see `../rc8-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc9-ced1860b5.patch` (`22 files changed, +2115/-112`) directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC9 Adds Over RC8

- **RC9a Phase 1 (`36155dc84`, `GGML_VK_PTQ1_MMVQ_Q8_128=1`, `GGML_VK_PTQ1_MMVQ_CG=8`, `LLAMA_MTP_PROMOTE_D5=1`, default ON):**
  - Migrates decode `mul_mat_vecq_ptq1_0.comp` from `Q8_1` (32-element blocks, `acc_hi`/`acc_lo`) to `Q8_128` (128-element Hadamard blocks with exact `int32_t sum_i` stored in the unused `block_q8_1_x4.ds[1]` dword by `quantize_q8_1.comp`).
  - Eliminates separate `acc_hi`/`acc_lo` accumulators (retaining 6 independent `int32` accumulators on `M=1` to avoid `v_dot4` serial RAW stalls), slashing RDNA4 VGPR usage from `192/256/256(+126 spills)` down to `120/168/192 (0 spills)` across `M=4/6/8`.
  - Unlocks single-pass `CG=8` (`M <= 8`) on RDNA4: raises `adaptive_mtp_conc2_cap()` default `2 -> 3` (`2×64K d=3` = `M=8` in a single pass) and enables ultra-high-acceptance `d=4 -> d=5` promotion (`consec_full >= 6 && ema >= 0.97`, `M=6` single-pass).
- **RC9b Phase 3 (`e549000ec`, `GGML_VK_FUSE_FWHT_Q8_128=1`, default ON, bit-exact):**
  - Tracks the underlying base tensor across `RESHAPE` views (`prealloc_y_last_base_tensor`, `prealloc_y_last_ne`) so sibling projections (`Q/K/V`, `gate/up`) reuse the already-quantized `Q8_128` buffer in `ctx->prealloc_y`.
  - Adds fused direct `fwht_signed[_swiglu] -> Q8_128` (`fwht.comp` `#ifdef FWHT_Q8_128` for `N=1024`, `BLOCK_SIZE=256`, `ROWS=1`), writing `Q8_128` directly into `ctx->prealloc_y` for single-consumer `PTQ1_0` projections and eliminating `~8.7 GB/chunk` of F32 VRAM round-trips and `~256` `quantize_q8_128_x4` dispatches.
- **RC9b Phase 4 (`ced1860b5`, `GGML_VK_PTQ1_CM1_V3=1`, default ON, bit-exact):**
  - Upgrades RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` to V3 with a zero-extra-LDS, zero-workgroup-barrier per-warp LDS epilogue transpose (reusing dead `buf_a_qs`/`buf_b_qs` with 33-stride bank-conflict-free padding), replacing 16-way uncoalesced `68 KB`-strided `data_d` writes and `MATMUL_ADD` reads with coalesced linear accesses.
  - Adds a targeted `BM=64, BN=128, BS=256` (`26.25 KB` LDS, 2 WGs/CU, `max_vgpr=121`, 0 spills) small-M tile for `MATMUL_ADD` shapes `m in (1024, 5120] && k <= 8192`.

## Contents

- `patches/06-rc8-to-rc9-ced1860b5.patch` — incremental patch from RC8 (`868a53440`) to RC9 (`ced1860b5`).
- `patches/rc4-to-rc9-ced1860b5.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC9 (`ced1860b5`).
- `profiles/rc9_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles (`GGML_VK_PTQ1_CM1_V3=0`, `GGML_VK_FUSE_FWHT_Q8_128=0`, `GGML_VK_PTQ1_MMVQ_Q8_128=0`, no-gpu-argmax, no-mtp).
- `profiles/rc9_freeze.json` — SHA-256 inventory of the 15 immutable RC9 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with `-DGGML_VULKAN=ON` and explicitly pointing `-DVulkan_GLSLC_EXECUTABLE` to a Vulkan SDK `glslc` that supports `GL_EXT_integer_dot_product` and `GL_KHR_cooperative_matrix` (avoid older distro `/bin/glslc`):

```bash
cmake -S . -B build/v6-rc9-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/bin/glslc \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/v6-rc9-clean --target llama-server llama-bench llama-perplexity llama-cli
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
