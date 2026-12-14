"""Fetch the last days' final scores, then settle predictions — one daily step.

Run as ``python -m src.settle_cycle`` (a daily cron is enough) or as the step
``main.py`` runs before it refits and predicts.

Credit use (The Odds API): the scores endpoint costs 2 credits per sport per call
(``daysFrom`` is set). Scores are only fetched for sports that have a prediction
which should be finished by now and isn't settled yet, so an idle day costs 0.
The API only looks back SCORES_DAYS_FROM (<= 3) days: a prediction older than that
cannot be settled from The Odds API and is reported, not silently skipped.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.config import DATABASE_URL, SCORES_DAYS_FROM
from src.database import get_engine, init_db
from src.models import Match, Prediction
from src.settle_bets import settle_pending

logger = logging.getLogger(__name__)

# A football match is over about two hours after kickoff: don't spend credits
# asking for the score of a game that is still being played.
_MATCH_DURATION = timedelta(hours=2)
_FINISHED_STATUSES = ("completed", "finished")


def _naive_utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def sports_needing_scores(session: Session, now: datetime | None = None) -> list[str]:
    """Sport keys with an unsettled prediction whose match should be over and can still be fetched."""
    now = now or _naive_utc_now()
    stmt = (
        select(Match.sport_key)
        .join(Prediction, Prediction.match_id == Match.id)
        .where(
            Prediction.result_settled.is_(False),
            Match.status.notin_(_FINISHED_STATUSES),
            Match.sport_key.isnot(None),
            Prediction.kickoff <= now - _MATCH_DURATION,
            Prediction.kickoff >= now - timedelta(days=SCORES_DAYS_FROM),
        )
        .distinct()
        .order_by(Match.sport_key)
    )
    return [row[0] for row in session.execute(stmt).all()]


def _count_beyond_lookback(session: Session, now: datetime) -> int:
    """Unsettled predictions with no final score whose kickoff is past the scores window."""
    stmt = (
        select(func.count(Prediction.id))
        .join(Match, Prediction.match_id == Match.id)
        .where(
            Prediction.result_settled.is_(False),
            Match.status.notin_(_FINISHED_STATUSES),
            Prediction.kickoff < now - timedelta(days=SCORES_DAYS_FROM),
        )
    )
    return int(session.execute(stmt).scalar_one())


def run_settle_cycle(fetch: bool = True) -> dict:
    """
    Fetch recent scores for the sports that need them (when ``fetch``), then settle.

    A failed fetch is logged and reported in ``fetch_error``; settlement still runs
    on whatever scores are already stored. Returns
    {"sports_fetched": [...], "matches_updated": N, "settled": N, "elo_teams": N,
     "beyond_lookback": N, "fetch_error": str | None}. Elo ratings are rebuilt from all
    completed matches afterwards, so the served model sees the new results.
    """
    init_db(DATABASE_URL)
    engine = get_engine(DATABASE_URL)
    now = _naive_utc_now()
    result = {
        "sports_fetched": [],
        "matches_updated": 0,
        "settled": 0,
        "elo_teams": 0,
        "beyond_lookback": 0,
        "fetch_error": None,
    }

    with Session(engine) as session:
        sports = sports_needing_scores(session, now) if fetch else []
        result["beyond_lookback"] = _count_beyond_lookback(session, now)

    if sports:
        from src.fetch_data import fetch_historical_scores

        try:
            fetched = fetch_historical_scores(sports)
            result["sports_fetched"] = sports
            result["matches_updated"] = fetched["matches_updated"]
        except Exception as exc:  # noqa: BLE001 — still settle what is already stored
            result["fetch_error"] = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Score fetch failed (%s); settling stored results only.",
                type(exc).__name__,
            )
    elif fetch:
        logger.info(
            "No finished-looking unsettled predictions: no scores fetched (0 credits)."
        )

    from src.backfill import rebuild_elo_ratings

    with Session(engine) as session:
        result["settled"] = settle_pending(session)
        # New final scores change the ratings the Elo model serves from.
        result["elo_teams"] = rebuild_elo_ratings(session)
        session.commit()

    if result["beyond_lookback"]:
        logger.warning(
            "%d unsettled prediction(s) kicked off more than %d days ago and have no final "
            "score: The Odds API cannot return them any more.",
            result["beyond_lookback"],
            SCORES_DAYS_FROM,
        )
    logger.info(
        "Settle cycle: fetched %s, %d match(es) updated, %d prediction(s) settled.",
        result["sports_fetched"] or "no sports",
        result["matches_updated"],
        result["settled"],
    )
    return result


def main() -> int:
    """CLI entry point. Exit 1 when the score fetch failed (cron should notice)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    result = run_settle_cycle()
    return 1 if result["fetch_error"] else 0


if __name__ == "__main__":
    sys.exit(main())
