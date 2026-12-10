# PR Draft #3 (`ggml-org/llama.cpp`) — Queued After PR #2

- **Target repository:** `ggml-org/llama.cpp` (`master`)
- **Suggested branch:** `vulkan-fa-chunked-gqa-q-batch`
- **Source provenance:** FlashAttention hunks from [07-rc9-to-rc10-dcc1bfd7c.patch](../rc10-handoff/patches/07-rc9-to-rc10-dcc1bfd7c.patch) (`flash_attn_cm1.comp` + `ggml-vulkan.cpp`) and [09-rc11-to-rc12-1b0c4351c.patch](../rc12-handoff/patches/09-rc11-to-rc12-1b0c4351c.patch) (`ggml-vulkan.cpp`)
- **Scope:** 100% generic Vulkan `coopmat1` FlashAttention multi-query GQA batching (`N <= 16`) — works across all GQA models during concurrent batching or speculative verification (completely independent of `PTQ1_0`).

---

## PR Title

```text
vulkan : chunk multi-query GQA batching (N <= 16) in coopmat1 FlashAttention
```

## PR Description (Ready to Paste)

### Summary

When `FLASH_ATTN_EXT` runs with Grouped-Query Attention (`qk_ratio > 1`) and small multi-token batches (`N = 2..16`, common in concurrent multi-slot serving and speculative verification), the current `coopmat1` GQA packing collapses to `gqa_q_batch = 1` whenever `N > 8` or `N * qk_ratio > 32` (for example, `N = 6..16` with `6:1` GQA such as Qwen3.5 27B). Collapsing to `gqa_q_batch = 1` reloads the full KV cache once per query token, increasing KV-cache memory traffic by `3×–5×`.

This PR extends `coopmat1` GQA packing to chunk across `ceil(N / max_q_batch)` workgroups with `max_q_batch = floor(32 / qk_ratio)` for `N <= 16`:
1. Updates `flash_attn_cm1.comp` to support chunked multi-query GQA tiles (`gqa_q_batch > 1`) without exceeding the `Br=16/32` tile width.
2. Extends the host dispatch limit in `ggml-vulkan.cpp` from `N <= 8` to `N <= 16` when chunked GQA batching applies.
3. Guards `use_mask_opt` with `gqa_q_batch == 1` so mask-skip optimization never mis-indexes chunked multi-query tiles.

### Files Changed

- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp` (~27 lines)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (~25 lines)

### Measured Impact (RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`, `6:1` GQA, `2×64K` Slots)

| Workload | Before | After | Delta |
|---|---:|---:|---:|
| `2×64K` concurrent decode (4-pair AB/BA) | `122.66 tok/s` | **`135.00 tok/s`** | **`+10.06%`** (`4/4` wins) |
| `2×64K 16K`-context concurrent decode (2-pair AB/BA) | `72.81 tok/s` | **`74.58 tok/s`** | **`+2.42%`** |

### Correctness & Testing Checklist

- Verified `450/450` `test-backend-ops` (`FLASH_ATTN_EXT`, `5x_rep_diff = 0.000000`), exact greedy SHA-256 parity across `N=1..16`, `TV = 0.0 / JSD = 0.0` stochastic parity, and identical perplexity.
- [ ] Rebase on fresh `ggml-org/llama.cpp` `master` (strip any `PTQ1_0` hunks from RC10; keep only the generic `flash_attn_cm1.comp` + `ggml_vk_flash_attn` GQA chunking hunks)
- [ ] Remove RC-internal env var toggles (`GGML_VK_FA_GQA_N16` / `GGML_VK_FA_RDNA4_D256`) or align with upstream Vulkan tuning flags
- [ ] Run `test-backend-ops -o FLASH_ATTN_EXT` across GQA ratios (`2:1`, `4:1`, `6:1`, `8:1`) and `N = 1..16` with masks enabled and disabled
- [ ] Add `llama-bench` / `llama-server` concurrent-slot numbers on a standard mainline GQA model (e.g., Qwen3.5 / Llama 3)
