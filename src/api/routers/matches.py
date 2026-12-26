"""The web app's feed: upcoming predictions, settled history, leagues, model accuracy.

Mounted at /v1/matches. Readable signed out (deps.get_viewer): a visitor gets upcoming
rows locked (the fixture only). Lists of finished matches hold open rows only. Field gating stays entirely in
serialize_prediction. Each row also carries `league_name` for display.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import redis as redis_lib
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select, true
from sqlalchemy.orm import Session, selectinload

from src.api.deps import Viewer, get_db, get_redis, get_viewer
from src.api.serializers import (
    _as_utc,
    _probabilities_usable,
    list_page,
    serialize_prediction,
)
from src.leagues import available_leagues, display_name
from src.match_info import match_info
from src.match_queries import get_bet_history
from src.models import Match, Prediction
from src.outcomes import normalize_outcome, outcome_from_scores

router = APIRouter()

_LIVE_FOR = timedelta(hours=2)  # a started match stays in the list while it is played
_CONFIDENCE = ((0.6, "high"), (0.45, "medium"), (0.0, "low"))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # columns are naive UTC


def web_row(prediction: Any, viewer: Viewer, *, own_pick: bool = False) -> dict:
    row = serialize_prediction(
        prediction,
        viewer.access.entitlements,
        viewer.access.user_context,
        own_pick=own_pick,
    )
    row["league_name"] = display_name(prediction.league) if prediction.league else None
    return row


def _open_to(viewer: Viewer) -> Any:
    """league_unlocked (src/billing/access.py) as a WHERE clause, so pages stay full."""
    leagues, context = viewer.access.entitlements["leagues"], viewer.access.user_context
    if leagues == "all":
        return true()
    if leagues == "sample":
        return Prediction.match_id.in_(context.sample)
    if leagues == "one":
        return Prediction.league == context.free_league
    return Prediction.league.in_(leagues)


@router.get("")
def upcoming(
    days: int = Query(7, ge=1, le=14),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Predictions in progress or kicking off within `days`, soonest first."""
    now = _utcnow()
    rows = db.execute(
        select(Prediction)
        .options(selectinload(Prediction.match))
        .where(
            Prediction.kickoff > now - _LIVE_FOR,
            Prediction.kickoff <= now + timedelta(days=days),
            Prediction.result_settled.is_(False),
        )
        .order_by(Prediction.kickoff, Prediction.id)
    ).scalars()
    return list_page(
        [web_row(p, viewer) for p in rows],
        viewer.access.entitlements,
        viewer.access.user_context,
    )


@router.get("/day")
def day(
    start: datetime = Query(..., description="With an offset; the caller's midnight"),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Every prediction kicking off in the 24 hours from `start`, finished or not. The
    caller sends its own midnight, because a calendar day depends on the time zone."""
    if start.tzinfo is None:
        raise HTTPException(status_code=422, detail={"error": "start_needs_offset"})
    try:
        begin = start.astimezone(timezone.utc).replace(tzinfo=None)
        end = begin + timedelta(days=1)
    except OverflowError:
        raise HTTPException(status_code=422, detail={"error": "start_out_of_range"})
    rows = db.execute(
        select(Prediction)
        .options(selectinload(Prediction.match))
        .where(Prediction.kickoff >= begin, Prediction.kickoff < end)
        .order_by(Prediction.kickoff, Prediction.id)
    ).scalars()
    return list_page(
        [web_row(p, viewer) for p in rows],
        viewer.access.entitlements,
        viewer.access.user_context,
    )


@router.get("/history")
def history(
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
    league: str | None = Query(None, max_length=50),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Settled predictions this caller's plan opens, newest first."""
    stmt = get_bet_history(settled_only=True).where(_open_to(viewer))
    if league:
        stmt = stmt.where(Prediction.league == league)
    rows = db.execute(stmt.limit(limit + 1).offset(offset)).scalars().all()
    return list_page(
        [web_row(p, viewer) for p in rows[:limit]],
        viewer.access.entitlements,
        viewer.access.user_context,
        offset + limit if len(rows) > limit else None,
    )


@router.get("/leagues", dependencies=[Depends(get_viewer)])
def leagues(db: Session = Depends(get_db)) -> list[dict[str, str]]:
    return available_leagues(db)


def _periods(now: datetime) -> list[dict]:
    """The accuracy windows, each cut into equal bars, oldest first."""
    season = datetime(now.year - (now.month < 7), 7, 1)  # European seasons turn in July
    windows = (("7d", now - timedelta(days=7), 7), ("30d", now - timedelta(days=30), 8),
               ("season", season, 8))  # fmt: skip
    return [
        {"key": key, "start": start, "step": (now - start) / n,
         "settled": 0, "correct": 0,
         "bars": [{"settled": 0, "correct": 0} for _ in range(n)]}
        for key, start, n in windows
    ]  # fmt: skip


@router.get("/stats", dependencies=[Depends(get_viewer)])
def stats(db: Session = Depends(get_db)) -> dict:
    """How often the model's most likely outcome was right: overall, by league and by how
    sure it was. Aggregates over settled matches only, so nothing locked is revealed."""
    return accuracy(db)


def accuracy(db: Session, since: datetime | None = None) -> dict:
    # ponytail: scans every settled row (~1,000 a season); cache it if that ever shows up.
    rows = db.execute(
        select(
            Prediction.league, Prediction.home_prob, Prediction.draw_prob,
            Prediction.away_prob, Prediction.actual_outcome, Prediction.kickoff,
        ).where(
            Prediction.result_settled.is_(True),
            Prediction.kickoff >= since if since else true(),
        )
    ).all()  # fmt: skip
    total = {"settled": 0, "correct": 0}
    now = _utcnow()
    periods = _periods(now)
    by_league: dict[str, dict] = {}
    by_confidence = {name: {"settled": 0, "correct": 0} for _, name in _CONFIDENCE}
    for r in rows:
        actual = normalize_outcome(r.actual_outcome)
        if actual is None or not _probabilities_usable(r):
            continue
        # same tie order as the serializer: home, draw, away
        probs = {"H": r.home_prob, "D": r.draw_prob, "A": r.away_prob}
        pick = max(probs, key=probs.get)
        level = next(name for floor, name in _CONFIDENCE if probs[pick] >= floor)
        buckets = [total, by_confidence[level]]
        if r.league:
            buckets.append(
                by_league.setdefault(
                    r.league,
                    {"key": r.league, "display_name": display_name(r.league),
                     "settled": 0, "correct": 0},
                )
            )  # fmt: skip
        for p in periods:
            if r.kickoff and p["start"] <= r.kickoff < now:
                bar = int((r.kickoff - p["start"]) / p["step"])
                buckets += [p, p["bars"][min(bar, len(p["bars"]) - 1)]]
        for bucket in buckets:
            bucket["settled"] += 1
            bucket["correct"] += pick == actual
    return {
        **total,
        "by_league": sorted(by_league.values(), key=lambda b: b["display_name"]),
        "by_confidence": [{"level": k, **v} for k, v in by_confidence.items()],
        "periods": [
            {k: p[k] for k in ("key", "settled", "correct", "bars")} for p in periods
        ],
    }


def _form(db: Session, team: str, before: datetime) -> list[str]:
    """W/D/L of the team's last five finished matches before `before`, oldest first."""
    rows = db.execute(
        select(Match.home_team, Match.home_score, Match.away_score)
        .where(
            or_(Match.home_team == team, Match.away_team == team),
            Match.date < before,
            Match.home_score.is_not(None),
            Match.away_score.is_not(None),
        )
        .order_by(Match.date.desc())
        .limit(5)
    ).all()
    won = {
        True: "H",
        False: "A",
    }  # the outcome that is a win, by whether they were home
    form = []
    for r in reversed(rows):
        outcome = outcome_from_scores(r.home_score, r.away_score)
        form.append(
            "D"
            if outcome == "D"
            else "W" if outcome == won[r.home_team == team] else "L"
        )
    return form


def _find(db: Session, prediction_id: int) -> Prediction:
    prediction = db.execute(
        select(Prediction)
        .options(selectinload(Prediction.match))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if prediction is None:
        raise HTTPException(status_code=404, detail={"error": "not_found"})
    return prediction


@router.get("/{prediction_id}/info")
def info(
    prediction_id: int,
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict | None:
    """Squads, scorers and each side's last five matches (src/match_info.py), or null when
    the source has nothing. 402 on a locked match: scores are part of what a plan opens.
    """
    prediction = _find(db, prediction_id)
    serialize_prediction(
        prediction,
        viewer.access.entitlements,
        viewer.access.user_context,
        raise_if_locked=True,
    )
    match = prediction.match
    wanted = (match.id, prediction.league, prediction.kickoff or match.date,
              match.home_team, match.away_team)  # fmt: skip
    db.close()  # give the connection back before waiting on the network
    return match_info(redis_client, *wanted)


@router.get("/{prediction_id}")
def one(
    prediction_id: int,
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """One prediction; an open one also has both teams' recent form. Locked rows are
    returned locked (unlike /v1/predictions/{id}'s 402) so the match page can show the
    fixture and offer the way to open it."""
    prediction = _find(db, prediction_id)
    row = web_row(prediction, viewer)
    if row["locked"]:
        return row
    before = prediction.kickoff or prediction.match.date
    row["form"] = {
        side: _form(db, team, before) for side, team in row["fixture"].items()
    }
    # Settling writes the row too, so afterwards this is no longer the model's time.
    row["updated_at"] = (
        None if prediction.result_settled else _as_utc(prediction.updated_at)
    )
    return row
