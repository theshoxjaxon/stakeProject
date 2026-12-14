"""How much completed-match history each team has: the data-sufficiency rule for serving."""

from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import Match

COMPLETED_STATUSES = ("completed", "finished")


def completed_match_counts(session: Session) -> Counter:
    """Completed matches with a final score, per team name (every source: Odds API, football-data)."""
    counts: Counter = Counter()
    rows = session.execute(
        select(Match.home_team, Match.away_team).where(
            Match.status.in_(COMPLETED_STATUSES),
            Match.home_score.is_not(None),
            Match.away_score.is_not(None),
        )
    )
    for home, away in rows:
        counts[home] += 1
        counts[away] += 1
    return counts
