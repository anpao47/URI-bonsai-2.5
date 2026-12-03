# RC6 Source Handoff (`570f2387f`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC6 (`570f2387f688543ef109104893a62a28b3475568`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC6 tree (`e35e8b8bede172bf863c4814cb5530b8888ff8aa`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC5.1 (`ab1b52a03`):**
   - Apply `patches/03-rc5.1-to-rc6-570f2387f.patch` (`7 files changed, +206/-13`) on top of RC5.1 (`ab1b52a03`, see `../rc5.1-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc6-570f2387f.patch` directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC6 Adds Over RC5.1

- **Track 2 (`GGML_VK_PTQ1_Q8_128=1`, default ON):** 128-element Hadamard-matched activation quantization (`quantize_q8_128_x4[_subgroup]`) + `matmul_ptq1_0_q8_128_cm1` accumulating all 8 consecutive `16×16×16` INT8 WMMAs in `int32` across `BK_STEP=4` with 1 FP32 rescale per 128 elements, 4× smaller `buf_b_d`, and `h`-outer fragment streaming.
- **Track 3a (`GGML_VK_FUSE_CM1_ADD=1`, default ON):** Fused CM1 residual `ADD` epilogue (`matmul_ptq1_0_q8_128_add_cm1`, binding 3 `AddBuf`), eliminating 128/128 prefill residual `ADD` dispatches per 512-token chunk.
- **Zero decode or GDN changes** relative to RC5.1 (`ab1b52a03`).

## Contents

- `patches/03-rc5.1-to-rc6-570f2387f.patch` — incremental patch from RC5.1 (`ab1b52a03`) to RC6 (`570f2387f`).
- `patches/rc4-to-rc6-570f2387f.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC6 (`570f2387f`).
- `profiles/rc6_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles.
- `profiles/rc6_freeze.json` — SHA-256 inventory of the 13 immutable RC6 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with the Vulkan SDK `glslc` compiler on `PATH` and `-DGGML_VULKAN=ON`:

```bash
cmake -S . -B build/v3-rc6-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/v3-rc6-clean --target llama-server llama-bench llama-perplexity
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
