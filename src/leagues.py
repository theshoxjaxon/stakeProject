"""Leagues as the API shows them: the predictions' sport keys plus display names.

A league is identified by its Odds API sport key (predictions.league, matches.sport_key).
The key is for code; the UI only ever shows `display_name`.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import Prediction
from src.tournaments import TOURNAMENT_TITLES


def display_name(key: str) -> str:
    """'soccer_epl' -> 'Premier League'. An unlisted key gets a readable fallback
    ('soccer_netherlands_eredivisie' -> 'Netherlands Eredivisie'), never the raw key."""
    if key in TOURNAMENT_TITLES:
        return TOURNAMENT_TITLES[key]
    words = key.removeprefix("soccer_").replace("_", " ").strip()
    return words.title() or key


def available_leagues(db: Session) -> list[dict[str, str]]:
    """Every league that has predictions, as {key, display_name}, by display name."""
    keys = db.execute(
        select(Prediction.league).where(Prediction.league.is_not(None)).distinct()
    ).scalars()
    leagues = [{"key": k, "display_name": display_name(k)} for k in keys]
    return sorted(leagues, key=lambda league: league["display_name"])
