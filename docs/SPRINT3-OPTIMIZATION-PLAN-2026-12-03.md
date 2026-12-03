# Sprint 3 (RC6) Further Optimization Plan — Ternary Bonsai 2.5 27B on RDNA 4

- **Baseline:** Qualified & live **RC5.1 (`ab1b52a03`)** on URI (`AMD Radeon RX 9060 XT 16 GiB`, `gfx1200`, Mesa RADV)
- **Date:** 2026-12-03
- **Methodology:** All source edits and fresh Ninja builds in `neon-bonsai-lab` (`~/workspace/bonsai-optimization/`), SHA-256 verified transfer to URI, counterbalanced AB/BA runs during explicit maintenance windows (stopping live `hermes-inference-model.service`, verifying idle VRAM, and restoring afterward).

---

## 1. Where the Remaining Milliseconds Live (Measured RC5.1 Profiler Breakdown)

Before picking targets, every Sprint 3 hypothesis is grounded directly in RC5.1 `GGML_VK_PERF_LOGGER` hardware timings on URI (`gfx1200`, ~`293.6 GB/s` sustained DRAM bandwidth, ~`102 TOPS` INT8 WMMA theoretical peak):

### A. 512-Token Prefill Chunk (`n_kv = 27,392`, `Total = 939.18 ms/chunk` → `545 tok/s` at 27K; `633.6 tok/s` at 16K; `538.3 tok/s` at 61K)

| Operator Group | Dispatches | Measured Time | Share | Hardware Regime & Headroom |
|---|---:|---:|---:|---|
| **`MUL_MAT ptq1_0` (`matmul_ptq1_0_q8_1_cm1`)** | 400 | **589.31 ms** | **62.7%** | `36.9–43.8 TFLOPS` vs. `~102 TOPS` INT8 WMMA peak — **#1 prefill headroom** (`Q8_1` 32-elem rescaling fires 4× per 128-elem `PTQ1_0` block) |
| **`FLASH_ATTN_EXT` (`D = 256`, `kvsep`)** | 16 | **186.15 ms** | **19.8%** (→ ~33% at 61K) | `29.6 TFLOPS`; re-dequants entire `Q8_0` KV prefix per chunk on `use_dequant_kv` path |
| **`MUL` (unfused Hadamard sign-flip / gating)** | 159 | **25.21 ms** | **2.7%** | Pure VRAM BW (`~300 GB/s`); immediately precedes/follows `GLU` & `MUL_MAT` |
| **`GLU` (`ffn_gate * silu(ffn_up)`)** | 64 | **22.77 ms** | **2.4%** | Pure VRAM BW (`107 MB / 0.356 ms ≈ 300 GB/s`); `17408 × 512` F32 read-read-write |
| **`GATED_DELTA_NET`** | 48 | **22.41 ms** | **2.4%** | 512-token recurrence/WY chunking |
| **`MUL_MAT f32` (Hadamard 1024×1024 + small GDN/attn)** | 255 | **21.35 ms** | **2.3%** | Already `83–131 TFLOPS` on `1024×1024` (near FP16 WMMA ceiling) |
| **`ADD` (128 residual adds + 48 GDN bias)** | 176 | **12.66 ms** | **1.3%** | Pure VRAM BW; unfused after `mul_mmq_cm1` (`ffn_down`, `attn_out`, `ssm_out`) |
| **`CONT` (112) + `CONCAT` (48) + `SSM_CONV_SILU` (48)** | 208 | **25.00 ms** | **2.7%** | GDN state/conv layout copies |
| **`RMS_NORM*` + `MUL_RESHAPE_MUL_MAT` + `CPY` + `GET_ROWS` + misc** | ~1,100 | **34.32 ms** | **3.7%** | Mixed small-kernel BW & dispatch |

### B. Target Speculative Verify Decode (`M = 4..5`, short ctx `~40.1 ms` / 27K ctx `45.04 ms`)

| Operator Group | Dispatches | Measured Time | Share (short ctx) | Hardware Regime & Headroom |
|---|---:|---:|---:|---|
| **`PTQ1_0` MMVQ (`mul_mat_vecq_ptq1_0`)** | 401 | **~30.8 ms** | **~76.7%** | **~93% of `293.6 GB/s` DRAM roofline** — physically saturated |
| **`CPY` (288) + `GET_ROWS` (193) + `CONT` (112)** | 593 | **2.31–2.58 ms** | **~6.0%** | **#1 decode headroom** — GDN speculative replay (`new_state -> state_dst`, `store_inputs`, `gather`) |
| **`RMS_NORM` / `RMS_NORM_MUL`** | 305 | **1.46–1.54 ms** | **~3.7%** | Dispatch-latency bound (`~4–6 µs`/op) |
| **`GATED_DELTA_NET`** | 48 | **0.91–1.02 ms** | **~2.4%** | 48 layers × ~20 µs |
| **`MUL_MAT_VEC f32` (`m=48/96`, `k=5120`)** | 48–96 | **0.60–0.75 ms** | **~1.7%** | Small F32 alpha/beta projections |
| **`FLASH_ATTN_EXT` (`M=4`)** | 16 | **0.5 ms (short) → 6.66 ms (27K)** | 1.2% → 14.8% | Scales linearly with `n_kv` |

### C. Draft MTP Loop (`ctx_dft`, `M = 1`, `~1.66 ms/step` with `64K` vocab → `~6.6 ms` per `d = 4` verify cycle, **~14% of decode wall time**)

- `blk.64` Q4_0 matmuls (`qkv`, `attn_out`, `ffn_gate/up/down`): `0.82 ms`
- `64K` Draft LM-head (`PTQ1_0` `m=65536, k=5120`): `0.24 ms` (`0.91 ms` on `248K`)
- `FLASH_ATTN_EXT` (1 layer): `~0.03 ms` (short ctx) → `0.43 ms` (32K)
- **Host/Vulkan submit + logit download + CPU sampling round-trip + tiny ops:** **`~0.55 ms/step`** (`~2.2 ms` per `d = 4` cycle — **~4.5% of total decode wall time**!)

---

## 2. Ranked Sprint 3 (RC6) Optimization Tracks

### Track 1 (Highest Impact — Prefill): Group-128 Activation Quantization (`Q8_128`) for Hadamard-Rotated `PTQ1_0` INT8 WMMA
- **Target:** `ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp` (or new `quantize_q8_128.comp`), `mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl`, `ggml-vulkan.cpp`
- **Physics:** Every `PTQ1_0` matmul in Bonsai 2.5 is preceded by a `1024`-element Randomized Hadamard Transform (`prism.hadamard.1024`), which spreads channel outliers into near-Gaussian activations. Currently `matmul_ptq1_0_q8_1_cm1` quantizes activations into **32-element `Q8_1`** blocks, forcing the inner WMMA loop to break out of `int32` accumulation, convert `int32 → fp32`, and multiply by `scale_b` **4 times per 128-element `PTQ1_0` weight block**.
  - Matching activation quantization to **`QUANT_K_PTQ1_0 = 128`** (one `float16` scale per 128 elements) lets the shader execute **all 8 consecutive `16×16×16` INT8 WMMA instructions directly into the `int32` accumulator** before a single `int32 → fp32` rescale per 128 elements:
    - **4× fewer `int32 → fp32` conversions & `scale_b` FMA chains** inside the inner K-loop,
    - **4× smaller `buf_b_d` LDS footprint** and fewer LDS reads,
    - Eliminates the unused `s` (sum) field of `Q8_1` (ternary weights are symmetric around 0 with zero-point 0!).
- **Expected Gain:** `MUL_MAT ptq1_0` throughput `43 → 55–68 TFLOPS` → **`+12% to +22%` overall prefill** (`16K` cold `633 → ~720–770 tok/s`; **`61K` cold `112 s → ~94–100 s`**).
- **Risk & Hard Gates:**
  - *Risk:* Wider quantization group (`128` vs. `32`) slightly increases activation quantization noise if any non-Hadamard layer exists (e.g., `attn_qkv` or post-norm inputs — verify which projections are Hadamard-rotated vs. raw!).
  - *Hard Gate:* Perplexity (`c=512`, 20 chunks, `q8_0` KV) must stay **`<= 11.067`** (no worse than Frozen RC4; target `<= 11.05`), `150/150` op audit passes within strict tolerance, `61K` needle `True`, and `>= +8%` measured prefill gain on `16K`/`61K`.
  - *Kill Criterion:* If perplexity regresses `> +0.05` vs. RC4 or `16K` prefill gain is `< +5%`, restrict `Q8_128` strictly to Hadamard-rotated projections or retire cleanly.

### Track 2 (Highest Impact — Decode, Bit-Exact): GDN Speculative Replay `CPY` / `GET_ROWS` Fusion & Prefill `keep=false` Skip
- **Target:** `src/models/qwen35.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp`
- **Physics:** Every target decode step dispatches **288 `CPY`s (`1.26–1.39 ms`)**, **193 `GET_ROWS` (`0.65–0.69 ms`)**, and **112 `CONT`s (`0.46–0.50 ms`)** — totaling **`~2.5 ms/step` (~6% of short-context decode)**. The bulk comes from Qwen3.5/Bonsai GDN speculative rollback bookkeeping (`new_state → state_dst`, `store_inputs(k, v, g, b)` per layer, and `gather(spk/spv/spgb)`).
  1. **Phase 2a (Low-risk graph change):** Audit `qwen35.cpp` during chunked prefill (`n_tokens > 8` where no speculative rollback occurs): skip writing per-token speculative replay buffers (`store_inputs`) when speculative rollback is not needed, saving `192` `CPY`s + `192` `GET_ROWS` per prefill chunk.
  2. **Phase 2b (Kernel epilogue fusion):** Allow `gated_delta_net.comp` to write `new_state` directly into `state_dst` (in-place or indexed slot destination) and optionally fuse the `k/v/g/b` contiguous gather/store, eliminating **`48` to `240` `CPY`/`GET_ROWS` dispatches per decode step**.
- **Expected Gain:** **`-1.0 to -1.6 ms/step`**, translating to **`+2.5% to +4.0%` decode across all workloads** (`core5_gm` `89.5 → ~92.5 tok/s`, `2×64K` `91.2 → ~94.5 tok/s`) with **100% bit-exact parity**.
- **Hard Gates:** `100%` golden SHA-256 parity, 4-turn GDN rollback parity `True`, `T=0.8` `TV = 0.0 / JSD = 0.0`, and `>= +1.5%` counterbalanced AB/BA win.

### Track 3 (Prefill Non-MatMul Bandwidth Fusion): `mul_mmq_cm1` Residual `ADD` Epilogue + `GLU` / Hadamard Sign-Flip `MUL` Fusion
- **Target:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `mul_mmq_cm1.comp`, `glu_*.comp`
- **Physics:** Once Track 1 shrinks `MUL_MAT ptq1_0`, the non-matmul memory-bandwidth ops (`MUL` `25.2 ms` + `GLU` `22.8 ms` + `ADD` `12.7 ms` = **`60.7 ms/chunk`**, 6.5% of current prefill, ~8% after Track 1) become the largest remaining non-FA prefill sink:
  1. **Epilogue Residual `ADD` in `mul_mmq_cm1.comp`:** Fuse `MUL_MAT(ptq1_0) + ADD` (the prefill counterpart of RC5's `MUL_MAT_ADD` for MMVQ) for the 128 `ffn_down` and `attn_out`/`ssm_out` residual adds per chunk, eliminating `128 × (3 × 5120 × 512 × 4B) ≈ 4.0 GB` of redundant VRAM traffic (`~9–10 ms/chunk`).
  2. **Fused `GLU` + Hadamard Sign-Flip `MUL` (or `MUL + quantize_q8`):** Fuse the `17408 × 512` Hadamard sign-flip `MUL` directly into the `GLU` write-out (or directly into `quantize_q8` input load), eliminating `64 × (2 × 17408 × 512 × 4B) ≈ 4.6 GB` of VRAM traffic (`~14–18 ms/chunk`).
- **Expected Gain:** **`-22 to -28 ms/chunk`** (**`+2.5% to +3.5%` prefill** on top of Track 1, **bit-exact** within FP32 rounding).
- **Hard Gates:** `150/150` audit, zero perplexity regression, `>= +2%` counterbalanced AB/BA prefill gain.

### Track 4 (Decode — Draft Loop Latency): Eliminate Per-Draft-Token Host Round-Trips & Optimize `ctx_dft` Submission
- **Target:** `tools/server/server-context.cpp`, `common/speculative.cpp`, `src/llama-context.cpp`, `ggml-vulkan.cpp`
- **Physics:** Each `d = 4..5` speculative verify cycle runs `ctx_dft` sequentially `d` times (`~1.66 ms/step` = `~6.6–8.3 ms/cycle`). Approximately **`~0.55 ms/step` (`~2.2–2.7 ms/cycle`)** is pure host/Vulkan sync & tiny-op dispatch overhead from downloading logits (`64K × 4B = 256 KB` → CPU) and performing host-side `argmax`/sampling on every single draft token.
  1. **GPU-side `argmax` (`backend_sampling`) for greedy / low-`T` draft tokens:** Instead of transferring `256 KB` (`64K`) or `1 MB` (`248K`) of F32 logits back to host RAM per draft step, return only the 4-byte winning token ID (or top-K when `T > 0` / grammar-free) via Vulkan `ARGMAX`, cutting PCIe/GTT transfer and CPU scan latency.
  2. **Audit `ctx_dft` Vulkan command-buffer flush & fence overhead:** Verify `ggml_vk_graph_compute` isn't inserting unnecessary full-queue stalls or redundant `memset`/`sync` calls between `ctx_dft` steps.
- **Expected Gain:** **`-0.8 to -1.8 ms` per verify cycle** → **`+1.5% to +3.5%` decode** (`core5_gm` +`1.5–3 tok/s`), especially pronounced on grammar `d = 5` and `248K` multilingual fallback.
- **Hard Gates:** Must preserve exact `T = 0.8` stochastic parity (`TV = 0.0 / JSD = 0.0`) and grammar masking correctness (`100%` valid JSON).

### Track 5 (Long-Context `32K–61K` Prefill): `FLASH_ATTN_EXT` Incremental KV Scratch Reuse
- **Target:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_flash_attn_ext` / `use_dequant_kv`)
- **Physics:** At `61K` context (`118` chunks of 512 tokens), `FLASH_ATTN_EXT` grows to `~33%` of total prefill time. Investigate whether RADV is re-dequantizing the entire `Q8_0` KV prefix into FP16 scratch on every 512-token chunk (`O(N^2)` bandwidth across chunks) vs. maintaining an incremental/persistent FP16 slice or reading `Q8_0` directly with coopmat.
- **Expected Gain:** **`+3% to +7%` at `32K–61K` cold prefill** (`-4 to -8 s` on 61K), zero impact on short prompts.
- **Priority:** Medium — execute after Tracks 1–3, and strictly respect the 16 GiB VRAM ceiling (`<= 12.5 GiB` peak in `2×64K`).

### Track 6 (Hermes End-to-End Agentic UX — Zero Kernel Risk): Real-Trace Latency & Compaction Tuning
- **Target:** Hermes configuration & telemetry (non-destructive profiling on live `2×64K` service)
- **Hypotheses:**
  1. **Measure `--reasoning auto` thinking-token overhead on real Hermes tool loops:** In agentic tool use, an extra `400` thinking tokens costs `~4.4 s` — more than any 5% kernel speedup. Profile real Hermes turns to verify `reasoning_effort` vs. tool-call accuracy and wall-clock time-to-action.
  2. **Verify `2×64K` concurrent subagent behavior & compaction threshold:** Confirm Hermes's context compaction triggers cleanly well below `65,536` tokens (`~52K–56K`) so long sessions never hit truncation or cold re-prefill cliffs.
  3. **Audit `prompt_cache_routes` hit rate over multi-hour Hermes sessions:** Confirm tool definitions, memory injections, or Hindsight recall blocks are appended *after* the static system prefix so `> 98%` KV prefix reuse holds in real daily usage.

---

## 3. Recommended Execution Order & Stopping Rules

| Phase | Track | Primary Metric | Target Gain | Effort / Risk |
|---:|---|---|---|---|
| **1** | **Track 2 (GDN Replay `CPY`/`GET_ROWS` Fusion)** | Decode (`core5_gm`, `2×64K`) | `+2.5–4.0%` (bit-exact) | Medium / Low risk |
| **2** | **Track 1 (`Q8_128` Hadamard INT8 WMMA Prefill)** | Prefill (`16K`, `61K`) | `+12–22%` (`61K < 100 s`) | High / Medium risk (PPL gate!) |
| **3** | **Track 3 (`mul_mmq_cm1` `ADD` + `GLU`/`MUL` Fusion)** | Prefill (`16K`, `61K`) | `+2.5–3.5%` (bit-exact) | Medium / Low risk |
| **4** | **Track 4 (Draft-Loop GPU Argmax / Sync Reduction)** | Decode (`core5_gm`, `d=5`) | `+1.5–3.5%` | Medium / Medium risk |
| **5** | **Track 5 (`FLASH_ATTN_EXT` Incremental KV)** | `61K` Cold Prefill | `+3–7%` at 61K | Medium / VRAM gate |
| **Parallel** | **Track 6 (Hermes Trace & Prefix-Cache Audit)** | End-to-end wall latency | Real-world UX | Low / Zero risk |

### Explicit Non-Goals (Already Saturated or Disproven — Do Not Spend Time Here)
- **`PTQ1_0` decode MMVQ (`mul_mat_vecq_ptq1_0.comp`):** Already at `~93%` of RX 9060 XT `293.6 GB/s` sustained DRAM bandwidth; `VECB`, `NUM_ROWS=2`, and 16-lane sub-warp all regressed.
- **Hadamard `1024×1024` FP16 WMMA (`MUL_MAT f32`):** Already running at `83–131 TFLOPS` (`1.5%` of prefill).
- **Load-time GDN weight concatenation (`ssm_beta_alpha_cat`, `wqkv_z`):** Proven neutral-to-negative (`-0.2%`) while costing `94–974 MiB` VRAM.
- **`WM = 64` INT8 WMMA tile:** Proven `-10.9%` slower on RDNA 4 due to VGPR pressure.
- **Lossy `< q8_0` KV cache (`q4_0` KV) or lossy speculative rejection:** Explicitly disallowed by project quality gates.
