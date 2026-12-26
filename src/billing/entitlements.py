"""Entitlement lookups over config.ENTITLEMENTS. Framework-free: no FastAPI, no DB.

Gating code asks "does this plan allow X", never "is this the pro plan".
"""

from __future__ import annotations

from typing import Any, Callable

from src import config

PLANS = config.PLAN_ORDER  # lowest to highest
PLAN_RANK = {plan: rank for rank, plan in enumerate(PLANS)}


def entitlements_for(plan: str) -> dict[str, Any]:
    """The entitlements of `plan`. An unknown plan name gets free's, never more."""
    return dict(config.ENTITLEMENTS.get(plan, config.ENTITLEMENTS["free"]))


def lowest_plan_with(allows: Callable[[dict[str, Any]], bool]) -> str | None:
    """The cheapest plan whose entitlements satisfy `allows`, or None if none do."""
    for plan in PLANS:
        if allows(config.ENTITLEMENTS[plan]):
            return plan
    return None


def required_plan_for(league: str | None) -> str | None:
    """The cheapest plan that covers `league` in full."""
    return lowest_plan_with(
        lambda e: e["leagues"] == "all"
        or (isinstance(e["leagues"], tuple) and league in e["leagues"])
    )
