# Upstream PR Queue & Drafts

Planned upstream pull requests extracted from the **RC4 → RC12** optimization and Hermes hardening campaign, separated cleanly into mainline-applicable changes (no `PTQ1_0`-only downstream fork code mixed into mainline `ggml-org/llama.cpp`).

## Submission Policy & Current Queue

`ggml-org/llama.cpp` PRs are submitted strictly **one at a time**.

| Queue Pos | Target Repo | Status | Branch / Draft | Title | Headline Impact |
|---:|---|---|---|---|---|
| **0 (Active)** | `ggml-org/llama.cpp` | **Pending Review** (`#34104`) | `vulkan-iq3s-iq3xxs-load-vec-a8` | `vulkan : use LOAD_VEC_A=8 with packed16 dequant for IQ3_S and IQ3_XXS` | Active PR — wait for merge/close before opening #1 |
| **1 (Next)** | `ggml-org/llama.cpp` | **Draft Ready** | [01-llamacpp-server-skip-duplicate-checkpoint.md](01-llamacpp-server-skip-duplicate-checkpoint.md) | `server : skip redundant prompt checkpoint copy on cached turns and reuse superseded buffers` | **`-18.21%` `16K` cached TTFT**, **`-15.04%` `48K` cached TTFT** on hybrid SSM/GDN models (`~15` lines, all backends) |
| **2** | `ggml-org/llama.cpp` | **Draft Ready** | [02-llamacpp-vulkan-rdna4-int8-q8k-flash-attn.md](02-llamacpp-vulkan-rdna4-int8-q8k-flash-attn.md) | `vulkan : add RDNA4 Wave32 INT8 Q*K^T coopmat1 FlashAttention for q8_0 KV (D=256)` | **`+20.2%` `FA_49K`** (`0` VGPR spills), **`+4.90%` `61K` prefill**, **`+8.65%` `48K` cached decode** |
| **3** | `ggml-org/llama.cpp` | **Draft Ready** | [03-llamacpp-vulkan-chunked-gqa-q-batch.md](03-llamacpp-vulkan-chunked-gqa-q-batch.md) | `vulkan : chunk multi-query GQA batching (N <= 16) in coopmat1 FlashAttention` | **`+10.06%` `2×64K` concurrent decode**, **`+2.42%` `16K` concurrent decode**, `3×–5×` less KV traffic on verify |
| **4** | `ggml-org/llama.cpp` | **Draft Ready** | [04-llamacpp-vulkan-fused-gdn-ssm-conv-concat.md](04-llamacpp-vulkan-fused-gdn-ssm-conv-concat.md) | `vulkan : fuse CONCAT+TRANSPOSE+CONT+SSM_CONV+SILU for Gated Delta Net` | Eliminates 4 intermediate memory round-trips per GDN layer (`48/64` layers on Qwen3.5) |
| **Resolved Upstream** | `NousResearch/hermes-agent` | **Already Merged (`#164122`)** | [05-hermes-custom-supported-reasoning-efforts.md](05-hermes-custom-supported-reasoning-efforts.md) | No PR needed — upstream `main` already merged per-model `reasoning_efforts` + `llama-server` 400 recovery (`#164122`) | Future Hermes upgrades past `v0.23.6` natively support `bonsai-rc12` without our local clamp patch |

## Explicitly Excluded From Mainline `ggml-org/llama.cpp`

These RC4–RC12 changes are specific to the downstream Bonsai `PTQ1_0` / MTP fork and should **not** be submitted to mainline `ggml-org/llama.cpp` unless `PTQ1_0` itself is upstreamed first:
- `mul_mat_vecq_ptq1_0.comp`, `Q8_128` Hadamard (`fwht.comp`) + `mul_mmq_cm1.comp` `PTQ1_0` INT8 WMMA paths, fused `PTQ1_GATE_UP_SWIGLU` (RC6–RC10)
- Adaptive MTP draft-depth / nested `DVM2` draft-vocab map (`LLAMA_MTP_*`) (RC5–RC12)

## Pre-Submission Checklist (Per PR)

1. Confirm previous `ggml-org/llama.cpp` PR is merged or closed (1 active PR at a time).
2. Rebase onto fresh `ggml-org/llama.cpp` `master` on a dedicated branch in `anpao47/llama.cpp`.
3. Remove any RC-internal experiment env-var toggles where upstream prefers unconditional clean defaults (or expose standard `GGML_VK_*` flags where appropriate).
4. Re-run `test-backend-ops`, `llama-bench`, and `llama-perplexity` on the clean rebased branch with a standard mainline GGUF (e.g., Qwen3.5 `Q4_K_M` / `Q8_0` with `-ctk q8_0 -ctv q8_0`) so reviewers can reproduce without custom `PTQ1_0` weights.
5. Open the PR with the draft body below (paste rebased benchmark numbers into the placeholder slots).
