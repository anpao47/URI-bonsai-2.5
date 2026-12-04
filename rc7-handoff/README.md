# RC7 Source Handoff (`78a6566ba`)

Source provenance, patches, portable serving profiles, and freeze manifest for **RC7 (`78a6566ba0bd1f673e83c831fb9621fc99cfc31d`)** of **Ternary Bonsai 2.5 27B PTQ1_0 MTP** on AMD RDNA 4 (`gfx1200`, Vulkan RADV).

## Patch Chain over Immutable Frozen RC4 (`086933edd`)

Two equivalent ways to reconstruct the exact RC7 tree (`0ce84705ec683c28e3500de6f4de3201e2e9e30f`) from Frozen RC4 (`086933edd77aa4d1214d9fb3c499b4e3182abc5a`):

1. **Incremental from RC6 (`570f2387f`):**
   - Apply `patches/04-rc6-to-rc7-78a6566ba.patch` (`10 files changed, +223/-19`) on top of RC6 (`570f2387f`, see `../rc6-handoff/`).
2. **Single cumulative patch from Frozen RC4 (`086933edd`):**
   - Apply `patches/rc4-to-rc7-78a6566ba.patch` directly on top of Frozen RC4 (`086933edd`, see `../rc4-handoff/`).

## What RC7 Adds Over RC6

- **Phase 1 (`GGML_VK_FUSE_GLU_MUL=1`, default ON, bit-exact):**
  - Fuses `GLU(SWIGLU split) -> MUL(signs) -> RESHAPE -> MUL_MAT(hadamard)` directly into `fwht_signed_swiglu` (`fwht.comp` + `ggml-vulkan.cpp`), eliminating all 64 standalone FFN `GLU` dispatches and 47 unfused FFN sign-flip `MUL` round-trips per pass (`~4.56 GB` VRAM traffic saved per 512-token chunk).
  - Adds `ggml_vk_graph_optimize` `keep_pattern` + lookahead + alloc-dependency protection for both `fwht_signed_swiglu` (64/64 FFN layers) and `fwht_signed` (`MUL -> RESHAPE -> MUL_MAT(hadamard)`, 193/193 remaining Hadamards that were previously split apart by interleaved layer views/fills).
- **Phase 3 (`BONSAI_DRAFT_GPU_ARGMAX=1`, default ON, bit-exact / `TV=0, JSD=0`):**
  - Automatically enables target GPU-side sampling (`GGML_OP_ARGMAX` / `GGML_OP_TOP_K` on `ctx_tgt`) when speculative decoding is active and grammar, reasoning budget, pre-sampling `n_probs`, and TTS are inactive — eliminating `5 MB/cycle` target logit PCIe downloads and `15 MB/cycle` CPU candidate scans while preserving exact CPU fallback for grammar and reasoning-budget requests.
  - Skips full 248K CPU logit copy in `common_sampler_sample` when the backend already returned a sampled token ID without raw logits/probs.
  - Adds a `llama_context::set_sampler` reserve fast-path (`sampling.backend_reserved` + headroom in `graph_max_nodes()`), eliminating the `~18 ms/request` full 64-layer compute-scheduler re-reservation penalty on sampler switches.

## Contents

- `patches/04-rc6-to-rc7-78a6566ba.patch` — incremental patch from RC6 (`570f2387f`) to RC7 (`78a6566ba`).
- `patches/rc4-to-rc7-78a6566ba.patch` — cumulative patch from Frozen RC4 (`086933edd`) to RC7 (`78a6566ba`).
- `profiles/rc7_profiles.env` — portable `2×64K` (Hermes live default), `1×64K`, and zero-recompile fallback profiles.
- `profiles/rc7_freeze.json` — SHA-256 inventory of the 13 immutable RC7 release artifacts, model checkpoint, unified `DVM2` nested draft vocab, and rollback hierarchy.
- `MANIFEST.sha256` — SHA-256 checksums for every file in this handoff bundle.

## Clean Build Requirements

Build inside a fresh, cache-disabled Ninja directory with the Vulkan SDK `glslc` compiler on `PATH` and `-DGGML_VULKAN=ON`:

```bash
cmake -S . -B build/v4-rc7-clean -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/v4-rc7-clean --target llama-server llama-bench llama-perplexity
```

Verify checksums of this bundle with:

```bash
sha256sum -c MANIFEST.sha256
```
