"""The free plan's league choice: when it can change, and who still has to choose.

First choice: always allowed, and it does NOT start the clock. That leaves one free
correction right after onboarding. Every change after the first one is limited to once
per 7 days, counted from the previous change (users.free_league_changed_at).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

COOLDOWN = timedelta(days=7)


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def changeable_at(user: Any, now: datetime) -> datetime | None:
    """When `user` may change their free league; None = they may do so right now."""
    if user.free_league is None or user.free_league_changed_at is None:
        return None
    available = _utc(user.free_league_changed_at) + COOLDOWN
    return available if available > now else None


def needs_league_choice(entitlements: dict[str, Any], user: Any | None) -> bool:
    """A plan limited to one league, and no league chosen yet (API keys have no user)."""
    return entitlements["leagues"] == "one" and (
        user is None or user.free_league is None
    )
