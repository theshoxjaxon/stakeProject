"""The free plan's league choice: who still has to choose, and when it can change.

First choice: always allowed, and it does NOT start the clock — that leaves one free
correction right after onboarding. Every change after the first one is limited to once
per 7 days, counted from the previous change (users.free_league_changed_at).

The change is one conditional UPDATE, so two concurrent requests cannot both get past
the cooldown.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import or_, update
from sqlalchemy.orm import Session

from src.models import User

COOLDOWN = timedelta(days=7)


class UnknownLeague(ValueError):
    """The league has no predictions, so it cannot be chosen."""


class ChangeTooSoon(Exception):
    def __init__(self, available_at: datetime) -> None:
        super().__init__("free league changed too recently")
        self.available_at = available_at


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def changeable_at(user: Any, now: datetime) -> datetime | None:
    """When `user` may change their free league; None = they may do so right now."""
    if user.free_league is None or user.free_league_changed_at is None:
        return None
    available = _utc(user.free_league_changed_at) + COOLDOWN
    return available if available > now else None


def set_free_league(
    db: Session,
    user_id: uuid.UUID,
    org_id: uuid.UUID,
    league: str,
    valid_leagues: set[str],
    now: datetime,
) -> User:
    """Choose or change a user's free league; the caller commits.

    Raises UnknownLeague, or ChangeTooSoon (with the date it becomes possible).
    Re-choosing the current league is a no-op that never touches the clock.
    """
    if league not in valid_leagues:
        raise UnknownLeague(league)
    own = (User.id == user_id, User.org_id == org_id)  # tenant filter on every write

    user = db.get(User, user_id)
    if user is None or user.org_id != org_id:
        raise UnknownLeague(league)
    if user.free_league == league:
        return user

    if user.free_league is None:
        # First choice: no clock. Guarded so a concurrent first choice cannot be lost.
        done = db.execute(
            update(User)
            .where(*own, User.free_league.is_(None))
            .values(free_league=league)
            .execution_options(synchronize_session=False)
        ).rowcount
    else:
        done = db.execute(
            update(User)
            .where(
                *own,
                User.free_league.is_not(None),
                or_(
                    User.free_league_changed_at.is_(None),
                    User.free_league_changed_at <= now - COOLDOWN,
                ),
            )
            .values(free_league=league, free_league_changed_at=now)
            .execution_options(synchronize_session=False)
        ).rowcount
    db.expire(user)
    user = db.get(User, user_id)
    if not done:
        # Lost a race, or the cooldown is running: re-read and report from the fresh row.
        available = changeable_at(user, now)
        if available is not None:
            raise ChangeTooSoon(available)
        if user.free_league != league:  # a concurrent change landed first: retry once
            return set_free_league(db, user_id, org_id, league, valid_leagues, now)
    return user
