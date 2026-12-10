# PR Draft #2 (`ggml-org/llama.cpp`) — Queued After PR #1

- **Target repository:** `ggml-org/llama.cpp` (`master`)
- **Suggested branch:** `vulkan-rdna4-int8-q8k-flash-attn`
- **Source provenance:** [08-rc10-to-rc11-bfcac5ab5.patch](../rc11-handoff/patches/08-rc10-to-rc11-bfcac5ab5.patch) (`5 files changed, +471/-11`)
- **Scope:** 100% generic Vulkan `FLASH_ATTN_EXT` for `q8_0` KV cache (`D=256`, RDNA 4 Wave32 INT8 `coopmat1`) — works for all models/quantizations using `-ctk q8_0` (e.g., Qwen3.5, Gemma 2/3, etc.).

---

## PR Title

```text
vulkan : add RDNA4 Wave32 INT8 Q*K^T coopmat1 FlashAttention for q8_0 KV cache (D=256)
```

## PR Description (Ready to Paste)

### Summary

On AMD RDNA 4 (`gfx1200`, Wave32, `VK_KHR_cooperative_matrix` INT8 `16×16×16`), long-context `FLASH_ATTN_EXT` prefill with `q8_0` KV cache (`HSK = HSV = 256`) currently dequantizes `K` blocks to FP16 on the fly and executes `Q × K^T` in FP16 cooperative-matrix tiles.

This PR adds a dedicated RDNA 4 Wave32 INT8 `Q × K^T` FlashAttention path (`flash_attn_cm1_flip_q8k.comp` + `dequant_q8_0_transpose_i8.comp`):
1. Quantizes/transposes `q8_0` K blocks into INT8 shared-memory tiles alongside per-block `f16` scales (`dequant_q8_0_transpose_i8.comp`) without unnecessary FP16 expansion.
2. Uses RDNA 4 Wave32 `16×16×16` INT8 `coopmat1` instructions for `Q × K^T` (`flash_attn_cm1_flip_q8k.comp`) while preserving `0` VGPR spills and `47.7 KB` LDS.
3. Gated strictly to devices supporting INT8 cooperative matrix (`coopmat_int8`) with `q8_0` K cache and `HSK == HSV == 256` on the flipped `Br=128` / Wave32 path, leaving all other GPUs, KV types, and head dimensions untouched.

### Files Changed (`5 files, +471/-11`)

- `ggml/src/ggml-vulkan/vulkan-shaders/dequant_q8_0_transpose_i8.comp` (new, 72 lines)
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1_flip_q8k.comp` (new, 345 lines)
- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` (register shader variant)
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h` (pipeline enum/slot)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (dispatch selection & capability guard)

### Measured Impact (RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`, `-ctk q8_0 -ctv q8_0`)

| Benchmark | Before (FP16 CM1) | After (INT8 `Q×K^T` V2) | Delta |
|---|---:|---:|---:|
| `FA_49K` microkernel (`D=256 q8_0`) | `269.31 ms` (`37.13 TFLOPS`) | **`224.03 ms` (`44.63 TFLOPS`)** | **`+20.2%` (`0` VGPR spills)** |
| `61K` near-capacity prefill (`60,387` tok) | `841.59 tok/s` (`71.79 s`) | **`882.80 tok/s` (`68.44 s`)** | **`+4.90%` (`-3.35 s`)** |
| `48K` cold prefill (`52,853` tok) | `862.18 tok/s` (`61.94 s`) | **`892.20 tok/s` (`59.89 s`)** | **`+3.48%` (`-2.05 s`)** |
| `48K` cached 256-tok decode | `46.72 tok/s` | **`50.75 tok/s`** | **`+8.65%`** |
| `16K` cold prefill | `1,028.09 tok/s` | **`1,039.72 tok/s`** | **`+1.13%`** |

### Correctness & Testing Checklist

- Verified `450/450` `test-backend-ops` (`FLASH_ATTN_EXT` + full GFX1200 op audit, `5x_rep_diff = 0.000000`), exact `61K` needle/SHA-256 parity, and identical WikiText-2 perplexity (`11.0366 ± 0.4723`).
- [ ] Rebase on fresh `ggml-org/llama.cpp` `master` and verify shader compilation with `glslc` (zero warnings)
- [ ] Verify `test-backend-ops -o FLASH_ATTN_EXT` passes for `q8_0` KV across all tested `D`, `N`, `KV`, `mask`, `sinks`, and `logit_softcap` combinations
- [ ] Confirm clean fallback on non-RDNA4 GPUs (NVIDIA, Intel, RDNA3, Wave64)
- [ ] Add `llama-bench` numbers (`pp512`–`pp32768`, `-fa 1 -ctk q8_0 -ctv q8_0`) on a standard mainline `D=256` model
