"""What one caller may see: their entitlements plus the per-user facts gating needs.

Built once per request (src/api/deps.py:get_access) and handed to the serializers, so
no router ever branches on a plan name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.billing.entitlements import required_plan_for_all_leagues


@dataclass(frozen=True)
class UserContext:
    # The one league a free-plan user picked (an Odds API sport key); None until chosen.
    # API-key callers have no user, so it is always None for them.
    free_league: str | None = None


@dataclass(frozen=True)
class Access:
    plan: str
    entitlements: dict[str, Any]
    user_context: UserContext


def league_unlocked(
    entitlements: dict[str, Any], user_context: UserContext, league: str | None
) -> bool:
    """May this caller see predictions for `league`?"""
    if entitlements["leagues"] == "all":
        return True
    return league is not None and league == user_context.free_league


def locked_required_plan() -> str | None:
    """The plan that unlocks every league (what a locked row tells the UI to sell)."""
    return required_plan_for_all_leagues()


def needs_league_choice(
    entitlements: dict[str, Any], user_context: UserContext
) -> bool:
    return entitlements["leagues"] == "one" and user_context.free_league is None
