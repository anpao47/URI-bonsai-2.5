# PR Draft #1 (`ggml-org/llama.cpp`) — Queued Next After `#34104`

- **Target repository:** `ggml-org/llama.cpp` (`master`)
- **Suggested branch:** `server-skip-duplicate-prompt-checkpoint`
- **Source provenance:** [09-rc11-to-rc12-1b0c4351c.patch](../rc12-handoff/patches/09-rc11-to-rc12-1b0c4351c.patch) (`tools/server/server-context.cpp`)
- **Upstream verification (Dec 10, 2026):** Confirmed both hunks still apply cleanly against current `ggml-org/llama.cpp` `master` (the duplicate checkpoint copy on cached turns is still present upstream).

---

## PR Title

```text
server : skip redundant prompt checkpoint copy on cached turns and reuse superseded buffers
```

## PR Description (Ready to Paste)

### Summary

On hybrid recurrent / SSM / Gated Delta Net models (such as Qwen3.5, Qwen3-Next, Mamba, and Jamba), each prompt checkpoint copies the full recurrent state (~170 MiB on Qwen3.5 27B). On cached multi-turn requests (e.g., agentic tool loops with `cache_prompt: true`), `server_context` currently triggers `create_checkpoint()` even when the newest checkpoint in `slot.prompt.checkpoints` already captures the exact same `(pos_max, n_tokens)` prefix boundary — causing a redundant ~170 MiB GPU→host state copy on every cached turn, and allocating a fresh `common_prompt_checkpoint` even when superseding an unshared checkpoint at the same `n_tokens`.

This PR makes two small, backend-agnostic changes in `tools/server/server-context.cpp`:
1. **Skip exact duplicate checkpoints:** When `do_checkpoint` is true at the pre-decode checkpoint hook, skip creating a new checkpoint if `!slot.prompt.checkpoints.empty()` and `slot.prompt.checkpoints.back()` already has identical `pos_max` and `n_tokens`.
2. **Reuse superseded checkpoint buffer:** In `create_checkpoint()`, when erasing an existing checkpoint with matching `n_tokens` whose `shared_ptr` has `use_count() == 1`, reuse that `common_prompt_checkpoint` instance (and its already-allocated state buffer capacity) instead of freeing and reallocating a new ~170 MiB buffer.

### Proposed Clean Upstream Diff (`tools/server/server-context.cpp`)

```cpp
// 1. In create_checkpoint(): reuse unshared superseded checkpoint buffer
        std::shared_ptr<common_prompt_checkpoint> ckpt;
        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    if (!ckpt && it->use_count() == 1) {
                        ckpt = std::const_pointer_cast<common_prompt_checkpoint>(std::move(*it));
                    }
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (!ckpt) {
            ckpt = std::make_shared<common_prompt_checkpoint>();
        }
        auto & cur = *ckpt;
```

```cpp
// 2. At main/do_checkpoint: skip exact duplicate checkpoint at identical (pos_max, n_tokens)
                    if (do_checkpoint && !slot.prompt.checkpoints.empty() &&
                        slot.prompt.checkpoints.back()->pos_max == pos_max &&
                        slot.prompt.checkpoints.back()->n_tokens == n_tokens_start) {
                        do_checkpoint = false;
                    }
```

### Measured Impact (RX 9060 XT 16 GiB, Vulkan RADV, Qwen3.5-architecture 27B Hybrid GDN)

Counterbalanced AB/BA benchmark (cached multi-turn `cache_prompt: true`, `2×64K` slots):

| Workload | Before | After | Delta |
|---|---:|---:|---:|
| `16K` cached TTFT (4-pair AB/BA) | `380.85 ms` | **`312.00 ms`** | **`-18.21%` (`-68.85 ms`, 4/4 wins)** |
| `16K` cached 256-tok TTFT (2-pair AB/BA) | `381.80 ms` | **`312.50 ms`** | **`-18.15%` (`-69.30 ms`)** |
| `48K` cached 256-tok TTFT (2-pair AB/BA) | `457.85 ms` | **`389.00 ms`** | **`-15.04%` (`-68.85 ms`)** |

*(Before opening on `ggml-org/llama.cpp`, re-measure on a standard mainline Qwen3.5 GGUF e.g. `Q4_K_M` and add those numbers alongside the table above.)*

### Correctness & Testing

- Verified **bit-exact** rollback and generation parity (`4/4` and `8/8` multi-turn GDN rollback SHA-256 parity tests, `0` divergence across prefix-cache hit, partial mismatch, and truncation rollback scenarios).
- Edge-case check: Does skipping `(pos_max, n_tokens)` match still preserve correctness when prompt tokens at `[0..n_tokens_start)` diverge? Confirm `n_tokens_start` only reaches the checkpoint hook after the common prefix `[0..n_tokens_start)` was already matched against `slot.prompt.tokens` (and verify no stale checkpoint survives if `slot.prompt.tokens` was truncated/restored).
- [ ] Rebase on fresh `ggml-org/llama.cpp` `master`
- [ ] Run `ctest` server test suite (`tests/test-server` / `tools/server/tests`)
- [ ] Verify multi-turn cached TTFT delta on standard mainline Qwen3.5 `Q4_K_M` GGUF
