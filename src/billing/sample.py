"""The free plan's sample: the first FREE_MATCHES matches of each 48-hour window.

Windows are fixed (counted from the Unix epoch, UTC), so everyone on the free plan sees
the same matches and nobody collects more by coming back often. A window opens when it
starts: later ones stay locked. Past samples stay open, with their results.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from src import config
from src.models import Prediction

WINDOW_SECONDS = 48 * 3600


def window_of(moment: datetime) -> int:
    if moment.tzinfo is None:  # stored datetimes are naive UTC
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp() // WINDOW_SECONDS)


def free_sample(
    db: Session, now: datetime | None = None, *, settled_only: bool = False
) -> frozenset[str]:
    """Match ids the free plan opens. `settled_only`: just the finished ones (visitors)."""
    # ponytail: reads every core-league prediction (~1,000 a season) per free request;
    # keep the ids in Redis if that ever shows up.
    current = window_of(now or datetime.now(timezone.utc))
    rows = db.execute(
        select(Prediction.match_id, Prediction.kickoff, Prediction.result_settled)
        .where(
            Prediction.league.in_(config.CORE_LEAGUES),
            Prediction.kickoff.is_not(None),
            Prediction.home_prob.is_not(None),
        )
        .order_by(Prediction.kickoff, Prediction.id)
    )
    taken: Counter[int] = Counter()
    sample = set()
    for match_id, kickoff, settled in rows:
        window = window_of(kickoff)
        if window > current:
            break
        if taken[window] < config.FREE_MATCHES:
            taken[window] += 1
            if settled or not settled_only:
                sample.add(match_id)
    return frozenset(sample)
