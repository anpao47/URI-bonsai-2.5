# RC8 Source Handoff (`868a53440`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC8 (`868a53440559967a1f550b416ed8403be6de7018`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC8 tree (`6d5763b388def912c3f1b2cc3559fd88c25f98c8`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC7 (`78a6566ba`):**
   - Apply `patches/05-rc7-to-rc8-868a53440.patch` (`8 files changed, +511/-22`) on top of RC7 (`78a6566ba`, see `../rc7-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc8-868a53440.patch` (`21 files changed, +1354/-94`) directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC8 Adds Over RC7

- **RC8a Phase 3 (`GGML_VK_FUSE_GDN_CONV=1`, default ON, bit-exact):**
  - Reorders the non-rollback prefill GDN state update under `--spec-type draft-mtp` (`!rs_replay_keep && n_seq_tokens >= n_conv`) so `CONCAT -> TRANSPOSE -> CONT -> SSM_CONV -> SILU` forms an unbroken 5-node chain, fused into `ssm_conv_concat.comp` across all `48/48` GDN layers with unit-stride channel-coalesced loads and a sliding 4-token register window (leaving the decode/rollback `rs_replay_keep` path untouched).
- **RC8b Phase 5 (`GGML_VK_PTQ1_CM1_V2=1`, default ON, bit-exact):**
  - Replaces the RDNA4 `mul_mmq_cm1` `PTQ1_0 Q8_128` prefill kernel with V2: uniform-wave subgroup load partitioning (0 intra-wave divergence), all-512-thread 4-thr/col B loader (`pre_b` `20 -> 8` VGPRs), peeled K-loop overlapping `buffer_load` with `v_wmma_i32_16x16x16_iu8`, `[[dont_unroll]] ks` + `[[unroll]] h=0..1` (`maxV 159 -> 114`, 3 waves/SIMD), and `QPITCH=34` eliminating 16-lane `ds_load_b64` LDS bank conflicts.

## Contents

- `patches/05-rc7-to-rc8-868a53440.patch` — incremental patch from RC7 (`78a6566ba`) to RC8 (`868a53440`).
- `patches/rc4-to-rc8-868a53440.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC8 (`868a53440`).
- `profiles/rc8_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles (including `GGML_VK_PTQ1_CM1_V2=0` and `GGML_VK_FUSE_GDN_CONV=0`).
- `profiles/rc8_freeze.json` — SHA-256 inventory of the 15 immutable RC8 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with `-DGGML_VULKAN=ON` and explicitly pointing `-DVulkan_GLSLC_EXECUTABLE` to a Vulkan SDK `glslc` that supports `GL_EXT_integer_dot_product` and `GL_KHR_cooperative_matrix` (avoid older distro `/bin/glslc`):

```bash
cmake -S . -B build/v5-rc8-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/path/to/vulkan-sdk/bin/glslc \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/v5-rc8-clean --target llama-server llama-bench llama-perplexity llama-cli
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
