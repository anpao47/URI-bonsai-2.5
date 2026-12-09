"""Per-task reasoning-budget delegation tiers for local bonsai-rc12.

Exposes a deterministic ``tier`` enum parameter on ``delegate_task`` so the parent agent
can choose the measured RC12 Pareto budget per subtask:
  - fast     : reasoning_effort=none  (B=0)     — quick lookups, summaries, simple edits
  - tools    : reasoning_effort=low   (B=256)   — dense parallel multi-tool dispatch
  - code     : reasoning_effort=medium (B=2560) — coding, debugging, refactoring
  - standard : reasoning_effort=medium (B=4096) — default general analysis & synthesis
  - deep     : reasoning_effort=xhigh (B=12288) — Olympiad/grad STEM, hard algorithms, proofs
"""

from __future__ import annotations

from typing import Any, Mapping

from agent.delegation_provider import DelegationProvider, DelegationRouteError

DEFAULT_BUDGET_MESSAGE = "\n\nThinking budget reached. Write the final answer cleanly now."

DEFAULT_TIERS: tuple[dict[str, Any], ...] = (
    {
        "name": "fast",
        "description": "Fast non-thinking turn (B=0); quick lookups, formatting, summaries, simple edits.",
        "reasoning_effort": "none",
        "reasoning_budget_tokens": 0,
    },
    {
        "name": "tools",
        "description": "Compact tool-planning budget (B=256); dense parallel multi-tool dispatch with irrelevance restraint.",
        "reasoning_effort": "low",
        "reasoning_budget_tokens": 256,
    },
    {
        "name": "code",
        "description": "Coding and debugging budget (B=2560); patch generation, refactoring, and unit tests.",
        "reasoning_effort": "medium",
        "reasoning_budget_tokens": 2560,
        "max_tokens": 4608,
    },
    {
        "name": "standard",
        "description": "Default balanced analysis budget (B=4096); general multi-step reasoning and synthesis.",
        "reasoning_effort": "medium",
        "reasoning_budget_tokens": 4096,
        "max_tokens": 6144,
    },
    {
        "name": "deep",
        "description": "Deep Olympiad/graduate STEM and hard-algorithm budget (B=12288); use for difficult math, formal proofs, or complex architecture analysis.",
        "reasoning_effort": "xhigh",
        "reasoning_budget_tokens": 12288,
        "max_tokens": 14336,
    },
)


def _tiers_from_config(settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = settings.get("tiers")
    if isinstance(raw, list) and raw:
        return [dict(item) for item in raw if isinstance(item, Mapping) and item.get("name")]
    return [dict(item) for item in DEFAULT_TIERS]


def _build_route(tier: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    route: dict[str, Any] = {}
    for key in ("provider", "model", "base_url", "api_key", "api_mode", "fallback_providers"):
        if key in tier and tier[key] is not None:
            route[key] = tier[key]
        elif key in config and config[key] is not None:
            route[key] = config[key]

    if tier.get("reasoning_effort") is not None:
        route["reasoning_effort"] = tier["reasoning_effort"]
    elif config.get("reasoning_effort") is not None:
        route["reasoning_effort"] = config["reasoning_effort"]

    req_overrides: dict[str, Any] = {}
    if isinstance(config.get("request_overrides"), Mapping):
        req_overrides.update(config["request_overrides"])
    if isinstance(tier.get("request_overrides"), Mapping):
        req_overrides.update(tier["request_overrides"])

    extra_body: dict[str, Any] = {}
    if isinstance(req_overrides.get("extra_body"), Mapping):
        extra_body.update(req_overrides["extra_body"])
    if "reasoning_budget_tokens" in tier and tier["reasoning_budget_tokens"] is not None:
        budget = int(tier["reasoning_budget_tokens"])
        extra_body["reasoning_budget_tokens"] = budget
        if budget > 0:
            extra_body["reasoning_budget_message"] = str(
                tier.get("reasoning_budget_message") or DEFAULT_BUDGET_MESSAGE
            )
        else:
            extra_body.pop("reasoning_budget_message", None)
    if extra_body:
        req_overrides["extra_body"] = extra_body

    if tier.get("max_tokens") is not None:
        req_overrides["max_tokens"] = int(tier["max_tokens"])

    if req_overrides:
        route["request_overrides"] = req_overrides

    route["label"] = str(tier["name"])
    return route


class BonsaiTiersDelegationProvider(DelegationProvider):
    """Route each delegated subtask to a named bonsai-rc12 reasoning-budget tier."""

    @property
    def name(self) -> str:
        return "bonsai_tiers"

    @property
    def display_name(self) -> str:
        return "Bonsai Reasoning Tiers"

    @property
    def summary(self) -> str:
        return "Pick a bonsai-rc12 reasoning budget per subagent (fast, tools, code, standard, deep B=12288)."

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        tiers = _tiers_from_config(self.settings(config))
        names = [str(t["name"]) for t in tiers]
        desc = "; ".join(f"{t['name']}: {t.get('description', '')}" for t in tiers)
        return {
            "tier": {
                "type": "string",
                "enum": names,
                "description": f"Reasoning budget tier for this subtask. {desc}",
            }
        }

    def description(self, config: Mapping[str, Any]) -> str:
        settings = self.settings(config)
        default_name = str(settings.get("default") or "standard")
        return (
            f"Optional per-task `tier` selects the bonsai-rc12 reasoning budget "
            f"(default when omitted: `{default_name}`). Use `deep` (B=12288) for hard math, "
            f"graduate STEM, formal proofs, or complex algorithmic problems."
        )

    def route_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
        settings = self.settings(config)
        tiers = _tiers_from_config(settings)
        by_name = {str(t["name"]): t for t in tiers}
        requested = task.get("tier")
        if requested:
            if str(requested) not in by_name:
                raise DelegationRouteError(
                    f"Unknown tier {requested!r}. Choose one of: {', '.join(by_name)}."
                )
            return _build_route(by_name[str(requested)], config)
        default_name = str(settings.get("default") or "standard")
        if default_name in by_name:
            return _build_route(by_name[default_name], config)
        return {k: v for k, v in config.items() if k != "service_tier"}


def register(ctx: Any) -> None:
    ctx.register_delegation_provider(BonsaiTiersDelegationProvider())
