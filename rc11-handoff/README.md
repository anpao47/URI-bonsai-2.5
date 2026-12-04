# RC11 Source Handoff (`bfcac5ab5`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC11 (`bfcac5ab519ab7e7ef89ed7c0d4befeb75e1e7ee`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC11 tree (`3ab07158d7c3991a3e594fceecf8da480377769f`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC10 (`dcc1bfd7c`):**
   - Apply `patches/08-rc10-to-rc11-bfcac5ab5.patch` (`5 files changed, +471/-11`) on top of RC10 (`dcc1bfd7c`, see `../rc10-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc11-bfcac5ab5.patch` (`25 files changed, +3307/-146`) directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC11 Adds Over RC10

- **RC11b Phase 3 (`bfcac5ab5`, `GGML_VK_FA_RDNA4_D256_V2=1`, default ON, bit-exact):**
  - Adds `dequant_q8_0_transpose_i8.comp`, which requantizes and transposes `q8_0` K cache (`[256, NH, KV]`) into contiguous per-row INT8 `[256, KV, NH]` plus a packed per-row `float` scale array in the same scratch buffer, halving K DRAM traffic, K LDS footprint, and K FA scratch VRAM.
  - Adds `flash_attn_cm1_flip_q8k.comp`, an RDNA4 Wave32 (`Br=128, Bc=32, NSG=8`) FlashAttention kernel executing `Q×K^T` on RDNA4's `102.6 TOPS` INT8 WMMA (`v_wmma_i32_16x16x16_iu8`, 2× FP16 peak) using `uvec4` `k_qs_lds` (`ds_read_b128`), RC10-exact 2-shuffle `sshf` softmax (`coopMatStore` of raw `int32` accumulators), exact FP16 `P×V`, and FP32 `Oacc` with **zero VGPR spills** (`0L/0S`) and `47.7 KB` LDS (down `11.6 KB` from RC10's `59.4 KB`).
  - Gated strictly to `AMD_RDNA4 && HSK == 256 && HSV == 256 && k/v == Q8_0 && f32acc && flip && SG == 32 && Br == 128 && Bc == 32 && N >= 256 && KV >= 4096 && (KV % 32) == 0`, preserving 100% bit-exact behavior on all `< 4K` prompts.
  - Raises `FA_49K` throughput from `37.13 → 44.63 TFLOPS` (`269.31 → 224.03 ms`, **`+20.2%`**), cutting `61K` near-capacity TTFT by **`-3.35 s`** (`71.79 → 68.44 s`, **`-4.67%`**, `pp +4.90%`, exact SHA `b4e3662fae33e853`), Bench v2 `48K` cold TTFT by **`-2.05 s`** (`61.94 → 59.89 s`, **`-3.32%`**, `pp +3.48%`) with `48K` cached 256-token decode **`+8.65%`** (`46.72 → 50.75 tok/s`), and `16K` cold prefill **`+1.13%`** (`1,028.09 → 1,039.72 tok/s`, `4/0/0`).
- **RC11c Phase 5 (Serving Profile Tuning, `--slot-prompt-similarity 0.05`):**
  - Lowers `--slot-prompt-similarity` from `0.2` to `0.05` in the Hermes `2×64K` live profile, recovering Turn 2 prefix-cache reuse (`0 → 743` cached tokens, `9.74%`) and cutting Bench v2 3-turn `--reasoning auto` Hermes wall time from `17.99 → 17.26 s` (**`-4.09%`**) while preserving `100%` `2×64K` dual-slot isolation.

## Contents

- `patches/08-rc10-to-rc11-bfcac5ab5.patch` — incremental patch from RC10 (`dcc1bfd7c`) to RC11 (`bfcac5ab5`).
- `patches/rc4-to-rc11-bfcac5ab5.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC11 (`bfcac5ab5`).
- `profiles/rc11_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles (`GGML_VK_FA_RDNA4_D256_V2=0`, RC10-compat, RC9-compat, no-gpu-argmax, no-mtp).
- `profiles/rc11_freeze.json` — SHA-256 inventory of the 15 immutable RC11 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with `-DGGML_VULKAN=ON` and explicitly pointing `-DVulkan_GLSLC_EXECUTABLE` to a Vulkan SDK `glslc` that supports `GL_EXT_integer_dot_product` and `GL_KHR_cooperative_matrix` (avoid older distro `/bin/glslc`):

```bash
cmake -S . -B build/v8-rc11-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/bin/glslc \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
ninja -C build/v8-rc11-clean -j4 llama-server llama-bench llama-perplexity llama-cli
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
