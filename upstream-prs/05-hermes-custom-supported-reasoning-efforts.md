# PR Draft #5 (`NousResearch/hermes-agent`) — Already Resolved Upstream (`#164122`)

- **Target repository:** `NousResearch/hermes-agent` (`main`)
- **Status:** **No PR needed — already merged upstream in `#164122`!**
- **Verified against upstream `main` (Dec 10, 2026):**
  1. `agent/reasoning_effort.py` now includes `declared_reasoning_efforts()` / `explicit_route_efforts()`, allowing any custom provider model to declare `providers.<name>.models.<model>.reasoning_efforts: [none, low, medium, xhigh]` (or `custom_providers[].models.<model>.reasoning_efforts`) in `config.yaml` — clamping across Chat Completions, Responses/Codex, auxiliary calls, `/reasoning`, and Desktop inventory (pinned by `tests/agent/test_custom_model_reasoning_efforts_override.py`).
  2. `agent/turn_recovery.py` (`_recover_rejected_effort` + `rejection_listed_efforts`) now automatically parses `llama-server`'s `supported levels: low, medium, xhigh` HTTP 400 message and retries with the clamped level.
- **Takeaway for URI:** Our local `v0.23.6-inference-ui` patch ([01-bonsai-rc12-reasoning-effort-clamp.patch](../hermes-patches/01-bonsai-rc12-reasoning-effort-clamp.patch)) is only needed on `v0.23.6`. Once URI upgrades to a Hermes release containing `#164122`, drop the patch and declare `reasoning_efforts: [none, low, medium, xhigh]` under `providers.<name>.models.bonsai-rc12`.

---

## Original Draft Notes (Archived for Provenance)

## PR Title

```text
feat(reasoning): allow custom endpoints to declare supported_reasoning_efforts
```

## PR Description (Ready to Paste)

### Problem

When Hermes talks to an external `custom` OpenAI-compatible server (such as a standalone `llama-server` hosting Qwen3.5 or other custom Jinja chat templates), `route_supported_efforts()` falls back to the full `OPENAI_COMPAT_WIRE_EFFORTS` vocabulary (`none, minimal, low, medium, high, xhigh, max`), and `CustomProfile.build_api_kwargs_extras()` also clamps against `OPENAI_COMPAT_WIRE_EFFORTS` directly.

However, several real-world local Jinja templates accept only a strict subset — for example, `llama-server` with Qwen3.5's Jinja template accepts `none, low, medium, xhigh` and returns **HTTP 400** on `minimal`, `high`, and `max`:

```json
{"error":{"code":400,"message":"reasoning_effort \"high\" is not supported by the chat template, supported levels: low, medium, xhigh"}}
```

Because `custom` endpoints are external (not registered in `managed_reasoning_efforts`), users currently hit HTTP 400 whenever `high`, `minimal`, `max`, or `ultra` is requested via `/reasoning`, delegation, or auxiliary defaults.

### Proposed Solution

1. **Optional YAML declaration (`model.supported_reasoning_efforts`):** Allow `custom` endpoints to declare their wire-supported effort tuple in `config.yaml`, e.g.:
   ```yaml
   model:
     provider: custom
     default: my-local-qwen35
     base_url: http://127.0.0.1:18180/v1
     supported_reasoning_efforts: [none, low, medium, xhigh]
   ```
2. **Unified clamping via `route_supported_efforts()` (`agent/reasoning_effort.py`):** Consult the configured `supported_reasoning_efforts` (filtered against `EFFORT_LADDER`) for matching `custom` routes before falling back to `OPENAI_COMPAT_WIRE_EFFORTS`. Main chat transport, auxiliary calls, gateway/UI pickers, and `effort_display_label()` automatically inherit the clamp (`high (sends medium on this route)`, `minimal → low`, `max/ultra → xhigh`).
3. **Delegate `CustomProfile` to `chat_endpoint_efforts()` (`plugins/model-providers/custom/__init__.py`):**
   - `CustomProfile.supported_reasoning_efforts(model)` calls `chat_endpoint_efforts(model, self.base_url)`.
   - `CustomProfile.build_api_kwargs_extras(...)` clamps against `chat_endpoint_efforts(ctx.get("model"), ctx.get("base_url"))` instead of hardcoding `OPENAI_COMPAT_WIRE_EFFORTS`.
4. **Backward compatibility:** When `supported_reasoning_efforts` is omitted, behavior is 100% unchanged (`OPENAI_COMPAT_WIRE_EFFORTS`).

### Testing Plan

- Unit tests in `tests/agent/test_reasoning_effort.py`:
  - Custom endpoint with `supported_reasoning_efforts: ["none", "low", "medium", "xhigh"]` clamps all 8 `EFFORT_LADDER` levels monotonically (`minimal → low`, `high → medium`, `max/ultra → xhigh`, `none/low/medium/xhigh` verbatim).
  - Custom endpoint without `supported_reasoning_efforts` preserves full `OPENAI_COMPAT_WIRE_EFFORTS`.
  - Both `ChatCompletionsTransport.build_kwargs` and `auxiliary_client._build_call_kwargs` produce identical clamped wire values.
- Live verification against `llama-server` Qwen3.5 template: `8/8` effort levels return `HTTP 200` (`0` HTTP 400 errors).
