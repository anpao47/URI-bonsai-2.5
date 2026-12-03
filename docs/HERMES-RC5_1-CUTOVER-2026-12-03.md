# Hermes Prefix-Cache Audit & RC5.1 (`ab1b52a03`) Cutover Summary

- **Date:** 2026-12-03
- **Release:** RC5.1 (`ab1b52a03`, immutable read-only promotion verified against [rc5.1_freeze.json](../rc5.1-handoff/profiles/rc5.1_freeze.json))
- **Target Workload:** Hermes v0.23.6 multi-turn tool loops + concurrent subagent / multi-tab inference on URI (`RX 9060 XT 16 GiB`)

---

## 1. Hermes Multi-Turn & Prefix-Cache Audit

Before promoting RC5.1 to live Hermes service, we audited Hermes v0.23.6 prompt construction and measured end-to-end multi-turn prefix reuse on URI:

1. **System prompt stability:** Verified clean — Hermes pins `Conversation started: <date>` to the session root birth date (no per-turn timestamp churn), and `prompt_cache_routes.json` already tracks `llamacpp` implicit prefix-cache hits.
2. **Context window reporting:** Both `1×64K` (`-np 1 -c 65536`) and `2×64K` (`-np 2 -c 131072`) report `n_ctx = 65536` per slot via `/props`, matching Hermes's `65,536`-token context budget.
3. **Measured `13.7K`-token Hermes tool loop + interleaved `1.8K` subagent request (RC5.1):**

| Metric | `1×64K` (`-np 1 -c 65536 --cache-ram 8192`) | **`2×64K` (`-np 2 -c 131072 --cache-ram 8192`)** |
|---|---:|---:|
| `/props` `n_ctx` reported to Hermes | `65536` | `65536` |
| Turn 1 cold (`13,684` tok, tool call) | `21.02 s` (`651.0 tok/s`) | `21.61 s` (`633.3 tok/s`) |
| Turn 2 cached (`13,710` cached + `19` new) | `296.6 ms` (`99.86%` hit) | **`297.1 ms` (`99.86%` hit)** |
| Turn 3 after interleaved `1.8K` subagent (`13,760` cached) | `428.2 ms` (RAM cache restore) | **`414.9 ms` (VRAM Slot 0 hot)** |
| Concurrent 2-slot decode throughput | Serialized | **`91.22 tok/s`** (`+12.54%` vs. RC4) |
| Peak VRAM / Junction temp (`card1`) | `9,005 MiB` / `81 °C` | **`11,607 MiB` / `89 °C`** (`> 4.4 GiB` free) |

---

## 2. Live Production Cutover Verification (Owner-Approved)

With owner approval, Hermes on URI was cut over from frozen RC4 to immutable **RC5.1 (`ab1b52a03`)** with the following portable operating profile (see [rc5.1_profiles.env](../rc5.1-handoff/profiles/rc5.1_profiles.env)):

- **Slots & Context:** `2×64K` (`-np 2 -c 131072`, `65,536` tokens per slot) so concurrent Hermes subagents or a second tab never block or evict Slot 0.
- **Reasoning Mode:** `--reasoning auto` (aligning server output parsing with Hermes's reasoning config).
- **Speculative MTP:** `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-n-min 1`, `LLAMA_MTP_ADAPTIVE=1`, `LLAMA_MTP_DRAFT_VOCAB_MAP=draft_vocab_nested_128k.bin`.
- **Cache & Stability:** `--slot-prompt-similarity 0.2 --cache-ram 8192`, `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`, persistent `MESA_SHADER_CACHE_DIR`, and `hwmon` `EBUSY` retry handling on startup.
- **Post-cutover live smoke checks (all passed):**
  - `/health` returned `ok`, `/props` reported `total_slots: 2`, `n_ctx: 65536`.
  - Steady-state VRAM: `11,484 MiB` (`> 4.5 GiB` headroom on RX 9060 XT).
  - Live reasoning (`--reasoning auto`) and strict JSON schema (`d = 5`) smoke requests completed cleanly.
  - All sibling Hermes/Hindsight services remained `active (running)`.

---

## 3. Zero-Recompile & Instant Rollback Hierarchy

Frozen RC4 (`086933edd`) and prior service configs remain preserved untouched for instant fallback:

1. **Level 0 (Default Live):** RC5.1 (`ab1b52a03`), `2×64K`, `--reasoning auto`, `--spec-draft-n-max 5`, `DVM2` nested vocab.
2. **Level 1 (Disable grammar `d=5`, zero recompile):** Set `--spec-draft-n-max 4`.
3. **Level 2 (Revert prefill matmul to FP16 `cm1`, zero recompile):** Set `GGML_VK_PTQ1_CM1_INT=0`.
4. **Level 3 (Force full 248K draft vocab, zero recompile):** Unset `LLAMA_MTP_DRAFT_VOCAB_MAP`.
5. **Level 4 (Single-slot low-VRAM mode, zero recompile):** Switch to `1×64K` (`-np 1 -c 65536`, `~9.0 GiB` VRAM).
6. **Level 5 (Full binary rollback):** Restore the pre-cutover RC4 backups and restart the inference service against immutable frozen RC4 (`086933edd`).
