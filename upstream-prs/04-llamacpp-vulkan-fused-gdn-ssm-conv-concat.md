# PR Draft #4 (`ggml-org/llama.cpp`) — Queued After PR #3

- **Target repository:** `ggml-org/llama.cpp` (`master`)
- **Suggested branch:** `vulkan-fuse-gdn-ssm-conv-concat`
- **Source provenance:** GDN fusion hunks from [05-rc7-to-rc8-868a53440.patch](../rc8-handoff/patches/05-rc7-to-rc8-868a53440.patch) (`ssm_conv_concat.comp`, `ggml-vulkan*.{h,cpp}`, `src/models/delta-net-base.cpp`, `src/models/qwen35.cpp`) — excluding the `mul_mmq_cm1.comp` `PTQ1_0` hunks.
- **Scope:** 100% generic Vulkan op fusion for Gated Delta Net models (Qwen3.5, Qwen3-Next) across all standard GGUF quantizations (`Q4_K_M`, `Q8_0`, `BF16`, etc.).

---

## PR Title

```text
vulkan : fuse CONCAT+TRANSPOSE+CONT+SSM_CONV+SILU for Gated Delta Net
```

## PR Description (Ready to Paste)

### Summary

In Gated Delta Net layers (`src/models/delta-net-base.cpp` / `qwen35.cpp`, accounting for 48 of 64 layers in Qwen3.5 27B), the causal 1D depthwise convolution prepends the previous `d_conv - 1` state tokens via `CONCAT → TRANSPOSE → CONT → SSM_CONV → SILU`. On Vulkan, executing those 5 ops separately materializes 4 intermediate tensors in VRAM and incurs 5 kernel launches per GDN layer (240 extra launches per forward pass on Qwen3.5 27B).

This PR adds a fused `ssm_conv_concat.comp` Vulkan shader and graph-level fusion matching `CONCAT + TRANSPOSE + CONT + SSM_CONV (+ optional SILU)` directly from the state buffer and current projection tensor in a single pass.

### Files Changed (GDN Fusion Subset)

- `ggml/src/ggml-vulkan/vulkan-shaders/ssm_conv_concat.comp` (new, 100 lines)
- `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
- `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h`
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (fusion recognizer + dispatch)
- `src/models/delta-net-base.cpp` & `src/models/qwen35.cpp` (clean contiguous layout / fusion-friendly ordering)

### Measured Impact (RX 9060 XT 16 GiB, Vulkan RADV `gfx1200`, Qwen3.5-architecture 27B)

Combined with RC8's compute changes, eliminating 192 intermediate memory round-trips per pass contributed directly to:
- `16K` cold prefill: `+17.28%` (`-3.11 s` TTFT)
- `61K` near-capacity prefill: `-11.88 s`
- `short6_pp_gm` prefill: `+12.76%`
- Exact bit-for-bit greedy SHA-256 parity and `0.000000` `5x_rep_diff` across `450/450` op-audit tests.

*(Before opening on `ggml-org/llama.cpp`, measure the isolated GDN fusion delta standalone on a mainline Qwen3.5 `Q4_K_M` GGUF and paste the exact standalone `pp512`/`pp4096`/`pp16384`/`tg128` table.)*

### Correctness & Testing Checklist

- [ ] Extract ONLY the GDN `ssm_conv_concat` hunks from RC8 (exclude all `mul_mmq_cm1.comp` `PTQ1_0` changes)
- [ ] Rebase on fresh `ggml-org/llama.cpp` `master` and verify zero `glslc` warnings
- [ ] Run `test-backend-ops -o SSM_CONV` and end-to-end Qwen3.5 `llama-perplexity` + greedy SHA-256 parity vs. unfused baseline
- [ ] Verify multi-slot (`-np 2`) and single-token decode (`n_tokens=1`) + chunked prefill (`n_tokens=512..2048`) paths
