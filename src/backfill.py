"""Historical backfill for matches and Elo ratings.

NOTE: The Odds API scores endpoint only supports a small look-back window
via ``daysFrom`` (1–3). Fully backfilling 2023–2025 seasons for EPL, La Liga,
and Bundesliga would require an external results data source. This module
is structured to support that, and currently uses the scores endpoint to
prime the database with recent results before running Elo updates.
"""

from __future__ import annotations

import logging
from datetime import datetime

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import ODDS_API_BASE_URL, ODDS_API_KEY, SCORES_DAYS_FROM
from src.database import get_engine, init_db
from src.models import Match, TeamRating
from src.elo import EloEngine

logger = logging.getLogger(__name__)


def _fetch_scores_for_sport(
    sport_key: str, days_from: int = SCORES_DAYS_FROM
) -> list[dict]:
    """Fetch recent scores for a sport from The Odds API scores endpoint."""
    if not ODDS_API_KEY:
        raise ValueError("ODDS_API_KEY is not set in the environment/.env.")

    url = f"{ODDS_API_BASE_URL}/sports/{sport_key}/scores"
    resp = requests.get(
        url,
        params={"apiKey": ODDS_API_KEY, "daysFrom": days_from},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _upsert_match_from_event(session: Session, event: dict) -> bool:
    """Upsert a Match row from a scores event; return True if written."""
    if not event.get("completed") or not event.get("scores"):
        return False

    match_id = event.get("id")
    home_team = event.get("home_team") or ""
    away_team = event.get("away_team") or ""
    if not match_id or not home_team or not away_team:
        return False

    home_score = away_score = None
    for s in event["scores"]:
        name = s.get("name")
        raw = s.get("score")
        if name is None or raw is None:
            continue
        try:
            val = int(raw)
        except (TypeError, ValueError):
            continue
        if name == home_team:
            home_score = val
        elif name == away_team:
            away_score = val

    if home_score is None or away_score is None:
        return False

    match = session.get(Match, match_id)
    if not match:
        commence_str = event.get("commence_time", "")
        try:
            dt = datetime.fromisoformat(commence_str.replace("Z", "+00:00"))
        except Exception:
            dt = datetime.utcnow()
        match = Match(
            id=match_id,
            date=dt,
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            status="completed",
        )
        session.add(match)
        return True

    match.home_score = home_score
    match.away_score = away_score
    match.status = "completed"
    return True


def rebuild_elo_ratings(session: Session) -> int:
    """Replay EloEngine over ALL completed matches (oldest first, ties by id) and persist team_ratings.

    A pure function of the completed matches: running it twice gives identical ratings.
    Returns the number of teams rated (0 when there are no completed matches).
    """
    stmt = (
        select(Match)
        .where(
            Match.status.in_(["completed", "finished"]),
            Match.home_score.isnot(None),
            Match.away_score.isnot(None),
        )
        .order_by(Match.date.asc(), Match.id.asc())
    )
    matches = list(session.execute(stmt).scalars().all())
    if not matches:
        return 0

    engine = EloEngine()
    for m in matches:
        engine.update_ratings(
            m.home_team,
            m.away_team,
            (int(m.home_score), int(m.away_score)),
        )

    # Persist final Elo ratings into team_ratings table
    for team_name, rating in engine.ratings.items():
        tr = (
            session.execute(select(TeamRating).where(TeamRating.team_name == team_name))
            .scalars()
            .first()
        )
        if tr is None:
            tr = TeamRating(team_name=team_name, elo_rating=rating)
            session.add(tr)
        else:
            tr.elo_rating = rating
    return len(engine.ratings)


def run_backfill() -> int:
    """
    Backfill historical results (within API limits) and rebuild Elo ratings.

    Returns
    -------
    int
        Number of matches updated or created.
    """
    from src.tournaments import resolve_sport_keys

    init_db()
    engine = get_engine()

    updated = 0
    with Session(engine) as session:
        for sport in resolve_sport_keys():
            try:
                events = _fetch_scores_for_sport(sport, days_from=SCORES_DAYS_FROM)
            except requests.RequestException as exc:
                logger.warning("Backfill: skipping %s — scores fetch failed: %s", sport, exc)
                continue
            for ev in events:
                if _upsert_match_from_event(session, ev):
                    updated += 1

        rebuild_elo_ratings(session)
        session.commit()

    return updated
