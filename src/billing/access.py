"""What one caller may see: their entitlements plus the per-user facts gating needs.

Built once per request (src/api/deps.py:get_access) and handed to the serializers, so
no router ever branches on a plan name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.billing.entitlements import required_plan_for


@dataclass(frozen=True)
class UserContext:
    # The one league a free-plan user picked (an Odds API sport key); None until chosen.
    # API-key callers have no user, so it is always None for them.
    free_league: str | None = None
    # Match ids open to a caller whose entitlements say leagues == "sample".
    sample: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Access:
    plan: str
    entitlements: dict[str, Any]
    user_context: UserContext


def league_unlocked(
    entitlements: dict[str, Any],
    user_context: UserContext,
    league: str | None,
    match_id: str | None = None,
) -> bool:
    """May this caller see the prediction for this match of `league`?"""
    leagues = entitlements["leagues"]
    if leagues == "all":
        return True
    if leagues == "sample":
        return match_id in user_context.sample
    if leagues == "one":
        return league is not None and league == user_context.free_league
    return league in leagues


def locked_required_plan(league: str | None) -> str | None:
    """The cheapest plan that opens all of `league` (what a locked row sells)."""
    return required_plan_for(league)


def needs_league_choice(
    entitlements: dict[str, Any], user_context: UserContext
) -> bool:
    return entitlements["leagues"] == "one" and user_context.free_league is None
