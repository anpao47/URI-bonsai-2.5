# Ternary Bonsai 2.5 27B (RX 9060 XT / RDNA 4 Vulkan) — Read-Only Source Handoff

This package is a **source-only, read-only handoff** for reproducing the frozen **RC4** (`086933edd`), **RC3** (`714eb02c6`), and **RC3 fix-only** (`d4473f1ec`) Vulkan inference builds for **Ternary Bonsai 2.5 27B (`PTQ1_0-MTP`)** on AMD RDNA 4 (`gfx1200`).

- **Excluded by design:** model weights, compiled binaries, secrets, personal paths, and live runtime traces.
- **Frozen releases untouched:** no rebuilds, benchmarks, pushes, or service changes were performed.

---

## 1. Source Lineage, Hashes, Patch Order & Build-Input Audit

### 1.1 Upstream & Fork Bases

| Role | Repository | Ref / Tag | Full Commit Hash | Full Tree Hash |
|---|---|---|---|---|
| **Upstream `llama.cpp` Base** | `https://github.com/ggml-org/llama.cpp.git` | `b12760` | `d9dae03443bd8cae19b2ecd75d5da316b0b238e7` | `a9d1cd708c1f142e87f125e5d872f2a8454c696e` |
| **Prism Ternary Source Base** *(rebased into Patch 0001)* | `https://github.com/PrismML-Eng/llama.cpp.git` | `prism-b12232-f702476-30-g43f31f400` | `43f31f400c66dd44ce52a044119db77c271fed06` | `3c816bd84a96b8da23573a50a70082decabd1bf9` |
| *(Earlier Phase 0 control, not in RC4 ancestry)* | `https://github.com/ggml-org/llama.cpp.git` | `b11556` | `a9d27ac693ff0a1d3cba449c912c2b891904a4c7` | `5c4bba11b7c4b2ad2769653f9a17a78cd92cb66e` |

### 1.2 Target Commits & Tree Hashes

| Target | Local Lab Ref *(not pushed publicly)* | Full Commit Hash | Full Tree Hash | Parent Commit Hash |
|---|---|---|---|---|
| **RC4 (Promoted Finalist)** | `refs/heads/exp/rc4-combined` | `086933edd77aa4d1214d9fb3c499b4e3182abc5a` | `e351ae9ce84b343ba10a77047f46e7ee22c38f3b` | `f7acf1692fd095051aaee42a0101dede97157e67` |
| **RC3 (Immutable Baseline)** | `refs/heads/exp/rc3-adaptive-mtp` | `714eb02c69ec6c309af1ef8fb5d56ee142e6eefb` | `4eda4ff1171433f2d2df8b9e26003068313dfd0b` | `029d6adcbcc1f43969f8aa9553deb1f774371817` |
| **RC3 Fix-Only (No Adaptive MTP)** | *(detached worktree `rc3-fix-only`)* | `d4473f1ecb9ad04a3caf401dbd4c15bc69686228` | `4436aacf9f6bc5b1ce8e43738d4124c62937b4cb` | `16ac4a9f9df030ebb0eb466a839e630d76da1084` |

*(Because these refs exist only on the isolated build VM and are not pushed to any public remote, this handoff provides the exact scoped source-only patch series in `patches/rc4/` and `patches/rc3-fix-only/` with zero unrelated history.)*

### 1.3 Ordered Patch Series (Apply on Upstream `b12760` = `d9dae03443bd8cae19b2ecd75d5da316b0b238e7`)

Apply `patches/rc4/0001`–`0013` to reproduce **RC3 (`714eb02c6`)**; apply `0001`–`0015` to reproduce **RC4 (`086933edd`)**; apply `0001`–`0011` + `patches/rc3-fix-only/0001` to reproduce **fix-only (`d4473f1ec`)**:

| Patch | Original Commit | Tree Hash | Purpose |
|---|---|---|---|
| `rc4/0001` | `76c350116c5d62bb34f91d0d1ec693e32fc81833` | `973bc973c7eb16f71b1e6d1f899f4891e5425d65` | Clean rebase of Prism Vulkan ternary (`PTQ1_0`/`PQ2_0`/`PQ2_0M`/`fwht_signed`) onto `b12760` |
| `rc4/0002` | `5a55de16f5f65a0ab017e14fc1d5a4ed6d52f605` | `cf003cff1090ac3bc09a10ddf5ba66f61e096a3c` | Vectorize/de-loop `PTQ1_0` `mul_mm` tile loader (`block_ptq1_0_packed32`) |
| `rc4/0003` | `03cfdcd89df840596ef9dff9d73b372f6f47a4fc` | `857f8a73b9be5cc381e32faee21bae06ace7a45c` | `PTQ1_0` `mul_mm` v3 (`LOAD_VEC_A=8` + 2-trit SWAR + bit-packed `pow3` + `fma`) |
| `rc4/0004` | `996538e354d1e6efe0c2eb2d926c413353c28944` | `92d86d20f40ed0bf3acdc9fc8e7ab1e145e3540e` | `PTQ1_0` `mul_mm` v5 (`LOAD_VEC_A=16` + shared `pow3`) *(defect fixed in 0013)* |
| `rc4/0005` | `0a6ee04904c3f139d80019eacbdbf03f94199f85` | `e1c0e3ec23eb33eb0286f00a40ea8497bc422c78` | Restore `b12760` GPU `GATED_DELTA_NET` replay support for MTP |
| `rc4/0006` | `28003e0a0d06cef5abbe2f323765be63be4c0132` | `b06461792d262222bedd9f090444d4e15efad71d` | `PTQ1_0` `MMVQ` single-pass `CG=4` + `$ORIGIN` rpath *(historical RC1)* |
| `rc4/0007` | `fdda9b630c64da488a08087941db3b8deda49225` | `a18baa79e8c480df04775972320d1bd7c464095e` | Upstream PR `#30139` (`#28841`): read recurrent states in place |
| `rc4/0008` | `ec3c305adc434357b07d916a7769687271f59a86` | `5e41518b7f8d4b455f693f8df6ea9ba0312a3575` | Multi-query GQA batching in `flash_attn_cm1` (`M=2..5` single KV pass) |
| `rc4/0009` | `b8c3c04f0a8478b171ea996229afb7c6b64d84f6` | `ee2e433061b5aa90895897f659b59242ce179200` | Signed + Wave32 subgroup-accelerated `fwht_shmem` (`n=1024`) |
| `rc4/0010` | `7423b1ed66a3b7cbd630ce65a8e6175589a11f7a` | `44e8c974178b3852409e3c428aa9aa5538dc0fca` | Extend `PTQ1_0` `MMVQ` single-pass `CG` up to `5` |
| `rc4/0011` | `16ac4a9f9df030ebb0eb466a839e630d76da1084` | `07ec2eee6918279a3badcc1aa256b144c887660a` | RDNA 4 FlashAttention `Q_IN_REGS` (`Br=32` GQA) + `split_k x4` at `KV>=16K` *(historical RC2)* |
| `rc4/0012` | `029d6adcbcc1f43969f8aa9553deb1f774371817` | `49e2084f9d4e37a39accc588df1b63de8a25a107` | Per-slot `dp.n_max` fix + Adaptive MTP v2 controller |
| `rc4/0013` | `714eb02c69ec6c309af1ef8fb5d56ee142e6eefb` | `4eda4ff1171433f2d2df8b9e26003068313dfd0b` | **Fix `PTQ1_0` `LOAD_VEC_A=16` shmem OOB write (`col >= BM`) -> RC3** |
| `rc4/0014` | `f7acf1692fd095051aaee42a0101dede97157e67` | `440d83c87060011d3bcbbb7cc247ffc7995a8da0` | Compact draft-only pruned LM-head (`LLAMA_MTP_DRAFT_VOCAB_MAP`) + `idx_m >= p.M` guard |
| `rc4/0015` | `086933edd77aa4d1214d9fb3c499b4e3182abc5a` | `e351ae9ce84b343ba10a77047f46e7ee22c38f3b` | **Adaptive MTP v3 (math/code fast-demote + symmetric `d1d1` default) -> RC4** |
| `rc3-fix-only/0001` | `d4473f1ecb9ad04a3caf401dbd4c15bc69686228` | `4436aacf9f6bc5b1ce8e43738d4124c62937b4cb` | Applies on `0001`–`0011` (`16ac4a9f9`): `col >= BM` fix only, no Adaptive MTP |

### 1.4 Uncommitted, Untracked & Generated Build Inputs Audit
- **Git worktrees (`rc4-draft-vocab`, `rc3-adaptive-mtp`, `rc3-fix-only`):** `git status --short --untracked-files=all` and `git status --ignored` (outside `build/`) are **100% clean** — **zero** uncommitted or untracked source files entered any build.
- **Generated / external build-time inputs (standard `llama.cpp` build outputs inside `build/`):**
  1. **Vulkan SPIR-V shaders:** Compiled at build time by `vulkan-shaders-gen` + `glslc` into generated C++ headers (`ggml-vulkan-shaders.cpp/.hpp`).
  2. **Build metadata:** `build/common/build-info.cpp` (generated by CMake from `git rev-parse` and compiler version).
  3. **Embedded web UI (`LLAMA_USE_PREBUILT_UI=ON`):** CMake fetched `ggml-org/llama-ui` (`latest`, stamp `ggml-org/llama-ui|latest`, `build.json`: `{"version":"b12845"}`, `dist.tar.gz` SHA-256 `4089888df005a2471d38f2f8c4af7a60833b50c0fddc36449fe0178de78d1964`) and embedded it into `libllama-ui.a` for `llama-server`. For strictly offline/API-only builds, pass `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF` (no effect on inference kernels or `/v1/chat/completions`).

---

## 2. Clean Build Recipe, Model Provenance, Draft Vocab Maps & Portable Profiles

### 2.1 Exact Toolchain Versions
- **Build environment (`x86_64`, Ubuntu 24.04.1 LTS, kernel `6.8.0`):**
  - Compiler: `gcc` / `g++` `13.3.0` (`Ubuntu 13.3.0-6ubuntu2~24.04.1`)
  - Build system: `cmake 3.28.3`, `ninja 1.11.1`
  - **Vulkan / Shader toolchain (CRITICAL):** User-local **Vulkan SDK `1.4.363`** (`VK_HEADER_VERSION 363`, `shaderc v2026.4`, `spirv-tools v2026.4`, `glslang 11.1.0-1566-ge1b562a8`) pointed to via `-DVulkan_GLSLC_EXECUTABLE=...` and `-DVulkan_INCLUDE_DIR=...`. *(Ubuntu 24.04's stock apt `glslc 2023.8` / `libvulkan-dev 1.3.275` is too old for `GL_KHR_cooperative_matrix`, `GL_EXT_bfloat16`, and `GL_EXT_integer_dot_product`!)*
  - Link-time Vulkan loader: system `/usr/lib/x86_64-linux-gnu/libvulkan.so`.
- **Target GPU runtime (RX 9060 XT 16 GiB, `gfx1200`, Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic`):**
  - `mesa-vulkan-drivers 26.0.8-1ubuntu0.3` (RADV), `libvulkan1 1.4.341.0-1`, `Python 3.14.4`.

### 2.2 Clean Source Checkout, Patch Application & CMake Build Commands

```bash
# 1. Clone upstream llama.cpp and check out exact base b12760
git clone https://github.com/ggml-org/llama.cpp.git llama-bonsai-rc4
cd llama-bonsai-rc4
git checkout -b rc4-vulkan d9dae03443bd8cae19b2ecd75d5da316b0b238e7

# 2. Apply scoped patch series (use 0001..0013 for RC3, 0001..0015 for RC4)
git am /path/to/rc4-source-handoff/patches/rc4/*.patch

# Verify exact tree hash matches frozen RC4 (e351ae9ce84b343ba10a77047f46e7ee22c38f3b)
git rev-parse HEAD^{tree}

# 3. Configure (set VULKAN_SDK to Vulkan SDK >= 1.4.x / shaderc >= 2026.4)
#    Optional offline flag: add -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_BMI2=ON -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_AVX512=OFF \
  -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_MTMD=OFF \
  -DVulkan_GLSLC_EXECUTABLE="${VULKAN_SDK}/bin/glslc" \
  -DVulkan_INCLUDE_DIR="${VULKAN_SDK}/include"

# 4. Build server, bench, and perplexity targets
cmake --build build --target llama-server llama-bench llama-perplexity -j4

# 5. Optional: Build standalone Vulkan-vs-CPU PTQ1_0 operation-level audit binary
g++ -O2 -std=c++17 \
  -I ggml/include \
  /path/to/rc4-source-handoff/tools_audit/test_ptq1_op_audit.cpp \
  -L build/bin -Wl,-rpath,'$ORIGIN' \
  -lggml -lggml-base -lggml-cpu -lggml-vulkan -lpthread -lm \
  -o build/bin/test_ptq1_op_audit
```

### 2.3 Official `PTQ1_0-MTP` Model Download Revision & Checksum

- **HuggingFace Repository:** `https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF`
- **Pinned Git Revision (`main`):** `28a7093cc25bc151cc2b284c5570f12ce343fdcf`
- **Filename:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`6,232,818,944` bytes)
- **SHA-256 (LFS OID):** `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`

```bash
curl -L --fail -o models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"

echo "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431  models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf" | sha256sum -c -
```

### 2.4 Deterministic Build Command for `draft_vocab_64k.bin` & Other Maps

```bash
MODEL_PATH=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
DRAFT_VOCAB_OUT_DIR=/path/to/config/draft_vocab \
python3 scripts/build_draft_vocab_shortlist.py
```

**Expected deterministic outputs (`DVM1` binary format) & SHA-256 checksums:**
- `draft_vocab_16k.bin` (`65,548` B): `76e80089892fb696a78ef2eed575aa9b94f27e2c62285deceb917ee4b78c276e`
- `draft_vocab_32k.bin` (`131,084` B): `ca44f2137b0f2d2d297d781def9c3b50bf27006bbe57283530eecaa6e8cd3fb8`
- **`draft_vocab_64k.bin` (`262,156` B, RC4 default, `+70.0 MiB` VRAM):** `8802d00abb0dec6a8c314e2c8078b4687cb274a318a68c2718d000fdd0567b2c`
- `draft_vocab_128k.bin` (`524,300` B, optional multilingual toggle, `+140.0 MiB` VRAM): `aa2fa8ec57b8574fecf761c17e0326c4f3c4873f02c721dd1161c79d685c4cd6`

**Clarification — Are the maps generated solely from tokenizer metadata?**
- **Almost, with one small explicit exception:** `build_draft_vocab_shortlist.py` reads `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type` directly from the GGUF header (never reads weights, never reads any held-out evaluation fixture, and never reads live traces):
  - **Tier 0 (`5,749` tokens):** Pure GGUF tokenizer metadata (all special/control/chat/tool/thinking tokens + short ASCII/digits/punctuation/operators).
  - **Tier 1 (`2,302` tokens):** Vocabulary pieces matched against a **55-line hardcoded synthetic in-script `SYNTHETIC_TRAIN_CORPUS`** (generic JSON, tool-call, Python/C++/SQL, math, FR/DE/ES snippets embedded right inside `scripts/build_draft_vocab_shortlist.py`).
  - **Tier 2 (`57,485` tokens for `64k`):** Pure GGUF tokenizer BPE merge order (ascending token ID, skipping `[PAD...]`).
- **Retired v2 maps (`32k_v2`, `48k_v2`, `64k_v2`):** Generated ad-hoc during Sprint 4 Phase N2 screening (trading ASCII merge backfill for explicit `snake_case` + non-ASCII IDs) and **retired** because all three trailed `draft_vocab_64k.bin` (`v1`). Their standalone generator was not persisted; only `v1` (`16k`/`32k`/`64k`/`128k`) is reproduced by `scripts/build_draft_vocab_shortlist.py`.

### 2.5 Upstream Licenses & Notice Sources
- **`ggml-org/llama.cpp` (`b12760`):** **MIT License** (`LICENSE`, Copyright 2023–2026 The ggml authors), plus third-party notices in `licenses/` (e.g., `LICENSE-jsonhpp` MIT).
- **`PrismML-Eng/llama.cpp` (`43f31f400`):** **MIT License** (identical `LICENSE` to upstream `llama.cpp`, plus `licenses/yukon-cudafast` notice in the Prism repository).
- **Model Weights (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`):** **Apache License 2.0** (`LICENSE` file at repo revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`; base model cited in HuggingFace card metadata as `Qwen/Qwen3.8-27B`).
- **Perplexity Corpus (not bundled):** WikiText-2 test split (`ppl_corpus.txt` on the original test host) is licensed under **CC BY-SA 3.0** and must be fetched independently if running `llama-perplexity`.

### 2.6 Portable RC4 Launch Profiles
See `profiles/rc4_profiles.env` for ready-to-source bash functions covering:
- `1×64K` default (`-np 1 -c 65536 -b 2048 -ub 512`, `LLAMA_MTP_ADAPTIVE=1`, `draft_vocab_64k.bin`)
- `2×64K` default (`-np 2 -c 131072 -b 1024 -ub 512 --slot-prompt-similarity 0.2`, `LLAMA_MTP_ASYM_MODE=d1d1`, `draft_vocab_64k.bin`) and low-latency variant (`-ub 256`)
- Full-vocabulary (`248K`, unset `LLAMA_MTP_DRAFT_VOCAB_MAP`) and `128K` fallbacks (`1×64K` and `2×64K`)
- Fixed-depth fallbacks (`1×64K`: `--spec-draft-n-max 3`; `2×64K`: `--spec-draft-n-max 1`)
- No-MTP fallbacks (`--spec-type none`, `1×64K` and `2×64K`)

---

## 3. Minimal Shareable Reproduction Suite & Reproducibility Boundaries

### 3.1 Reproduction Entry Points (Set `export BONSAI_WS=/path/to/workspace`)
1. **Operation-Level `PTQ1_0` Vulkan-vs-CPU Audit & Stock Ceilings:**
   - Source: `tools_audit/test_ptq1_op_audit.cpp`
   - Run: `LD_LIBRARY_PATH=$RC4_BIN VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json ./test_ptq1_op_audit`
   - Verifies `150/150` shapes (`N = 1..256`, narrow-matrix `N = 17..32`, partial `M`) + stock D2D bandwidth and FP16 GEMM TFLOPS.
2. **Matched Confirmatory `n = 15` Counterbalanced `AB/BA` (RC4 vs RC3):**
   - Script: `scripts/uri_sprint4_n7_confirmatory_ab.py` (imports `uri_phase1_bench.py`, `uri_sprint4_n2_draft_vocab.py`, `uri_sprint3_true_multislot.py`, `uri_sprint3_adaptive_screen.py`, `uri_sprint3_fidelity_suite.py`, `uri_vram_monitor.py`, `uri_gpu_memory.py`).
   - Run: `python3 scripts/uri_sprint4_n7_confirmatory_ab.py --pairs 15 --rc4-bin $RC4_BIN --draft-vocab-map $DRAFT_VOCAB_64K --asym-mode d1d1` (place RC3 binaries at `$BONSAI_WS/releases/rc3-vulkan-bonsai` and config at `$BONSAI_WS/config/phase1_baseline.env` + `phase3_ptq1_0.env`).
3. **Expanded Fidelity & Frozen V2 Quality/Tool Gates:**
   - Expanded deterministic + stochastic (`3 prompts × T=0.6/0.8/1.0`, `n=60` + grammar `T=0.8`, `n=40`): `scripts/uri_sprint4_n7_fidelity_expanded.py`
   - 64K 20-Needle Recall + Perplexity: `scripts/uri_quality_gates.py` with `fixtures/needle_recall_heldout_v2.json` and `fixtures/heldout_prompts_v2.jsonl`
   - Two-Turn Structured Tool Call Gates: `scripts/uri_hermes_tool_qual.py` with `fixtures/tool_call_harmless.json` and `fixtures/tool_call_hindsight_v2.json`
4. **Mandatory 4-Hour Continuous Mixed-Workload Endurance & Thermal Soak:**
   - Script: `scripts/uri_sprint4_n7_soak_4h.py`
   - Run: `python3 scripts/uri_sprint4_n7_soak_4h.py --hours 4.02 --bin-dir $RC4_BIN --draft-vocab-map $DRAFT_VOCAB_64K --asym-mode d1d1`
5. **Accepted vs. Retired Experiment Index (with RC1/RC2 Defect Labels):**
   - See `EXPERIMENT_INDEX.md`.

### 3.2 What Is Not Independently Reproducible (or Still Missing)
1. **Model weights (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, 6.23 GB):** Excluded by design; must be downloaded from HuggingFace revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf` and SHA-256 verified.
2. **WikiText-2 PPL corpus (`ppl_corpus.txt`, 1.26 MB):** Excluded to keep the handoff lightweight and avoid redistributing third-party CC BY-SA text; required only for `llama-perplexity` (`c=512`, 20 chunks).
3. **External LunarG Vulkan SDK `1.4.363` (`shaderc v2026.4`):** Required at compile time because stock Ubuntu 24.04 `glslc 2023.8` lacks required SPIR-V cooperative-matrix/FP16/BF16 extensions.
4. **Prebuilt Web UI tarball (`ggml-org/llama-ui` `b12845`):** Downloaded dynamically during CMake if `LLAMA_USE_PREBUILT_UI=ON`; disable with `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF` for fully offline reproducible builds.
5. **Local Hermes CLI launcher check (`HERMES_LAUNCHER_CMD`):** Host-specific binary outside this repo; `profiles/phase3_ptq1_0.env.example` leaves it blank so the portable two-turn OpenAI tool-call API test still runs cleanly.
6. **Hardware/driver-dependent telemetry & absolute tok/s:** Measured numbers depend on AMD RX 9060 XT (`gfx1200`, 160 W stock PPT), Linux `amdgpu` DRM `fdinfo` (`amd-evicted-vram`), and Mesa RADV `26.0.8`.
7. **Physical `gfx1201` (RX 9070 / 9070 XT) validation:** Static SPIR-V/shader portability audited, but physical `gfx1201` hardware was unavailable and remains untested.
8. **Retired `v2` draft vocab generator (`32k_v2`/`48k_v2`/`64k_v2`) & retired experimental branches (`exp/rc4-mmvq-cg5-vgpr`, `exp/rc2-phaseK-ptq1-rows2`):** Intentionally excluded from this RC4 source handoff because those experiments were retired.
9. **Public Git remote:** Commits `086933edd`, `714eb02c6`, and `d4473f1ec` were not pushed; they are delivered here via the exact scoped `patches/` series.
