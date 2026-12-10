# Hermes Patches for Local `bonsai-rc12` Serving

Portable, minimal patches for the Hermes inference UI runtime (`v0.23.6-inference-ui`, re-applicable across future Hermes upgrades) to eliminate wire-compatibility traps against immutable **RC12 (`1b0c4351c`, `bonsai-rc12`)**.

## Included Patch & Plugin

- **`01-bonsai-rc12-reasoning-effort-clamp.patch`**
  - **SHA-256:** `e17521546e027bc17bd22adf41db5328fcec6b2bdb56929f6616a26c886eee80`
  - **Scope:** `2 files changed (+17/-3)` — `agent/reasoning_effort.py` and `plugins/model-providers/custom/__init__.py`
  - **Upstream Note:** Only needed for `v0.23.6-inference-ui`. Upstream `NousResearch/hermes-agent` `main` (`#164122`) subsequently added per-model `providers.<name>.models.<model>.reasoning_efforts: [none, low, medium, xhigh]` plus automatic `llama-server` `supported levels:` 400 recovery — so on future Hermes upgrades containing `#164122`, you can drop this patch and configure `reasoning_efforts` directly in YAML.
  - **Problem Fixed:** `bonsai-rc12`'s Qwen3.5 Jinja chat template accepts `("none", "low", "medium", "xhigh")` and rejects `"minimal"`, `"high"`, and `"max"` with HTTP 400. Because `bonsai-rc12` runs as an external `custom` OpenAI-compatible server, Hermes previously fell back to `OPENAI_COMPAT_WIRE_EFFORTS` and emitted `"high"` / `"minimal"` / `"max"` verbatim.
  - **Behavior After Patch:** Clamps `bonsai-rc12` (and `bonsai-rc12-*`) onto `("none", "low", "medium", "xhigh")` across main chat transport, auxiliary tasks, gateway/UI pickers, and `/reasoning` labels (`minimal → low`, `high → medium`, `max/ultra → xhigh`; `8/8` effort levels verified `HTTP 200` with `0` HTTP 400 errors). All other `custom` models keep full `OPENAI_COMPAT_WIRE_EFFORTS`.
- **`bonsai-delegation-tiers/` (Native Hermes Delegation Backend Plugin — zero core patches)**
  - **Backend name:** `bonsai_tiers` (`delegation.backend: bonsai_tiers`)
  - **Purpose:** Exposes a deterministic per-task `tier` enum on `delegate_task` (`fast` `B=0` / `none`, `tools` `B=256` / `low`, `code` `B=2560` / `medium`, `standard` `B=4096` / `medium` [default], and **`deep` `B=12288` / `xhigh` / `max_tokens=14336`** for Olympiad/graduate STEM and hard algorithms).
  - **Install:** Copy `bonsai-delegation-tiers/` into `$HERMES_HOME/plugins/bonsai-delegation-tiers/`, run `hermes plugins enable bonsai-delegation-tiers`, and set `delegation.backend: bonsai_tiers` in `$HERMES_HOME/config.yaml`. Survives Hermes upgrades untouched.

## Re-Applying After a Hermes Upgrade

From the root of the new Hermes source tree (after backing up the two target files):

```bash
cp -p agent/reasoning_effort.py agent/reasoning_effort.py.pre-hardening.bak
cp -p plugins/model-providers/custom/__init__.py plugins/model-providers/custom/__init__.py.pre-hardening.bak

# Verify clean application first
patch -p1 --dry-run < /path/to/repo/hermes-patches/01-bonsai-rc12-reasoning-effort-clamp.patch

# Apply
patch -p1 < /path/to/repo/hermes-patches/01-bonsai-rc12-reasoning-effort-clamp.patch
```

Then restart only the Hermes UI and dashboard services (does **not** touch `hermes-inference-model.service` or the GPU):

```bash
systemctl --user restart hermes-inference-ui.service hermes-inference-dashboard.service
```

## Quick Verification

```bash
.venv/bin/python -c '
from agent.reasoning_effort import EFFORT_LADDER, route_supported_efforts, clamp_effort
sup = route_supported_efforts("custom", "bonsai-rc12", "chat_completions", "http://127.0.0.1:18180/v1")
assert sup == ("none", "low", "medium", "xhigh"), sup
for e in EFFORT_LADDER:
    w = clamp_effort(e, sup)
    assert w in sup
    print(f"{e:8s} -> {w}")
'
```
