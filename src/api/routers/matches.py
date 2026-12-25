"""The web app's feed: upcoming predictions, settled history, leagues, model accuracy.

Mounted at /v1/matches. Readable signed out (deps.get_viewer): a visitor gets every row
locked, i.e. the match info plus the public track record. Field gating stays entirely in
serialize_prediction. Each row also carries `league_name` for display.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from src.api.deps import Viewer, get_db, get_viewer
from src.api.serializers import _probabilities_usable, list_page, serialize_prediction
from src.leagues import available_leagues, display_name
from src.match_queries import get_bet_history
from src.models import Prediction
from src.outcomes import normalize_outcome

router = APIRouter()

_LIVE_FOR = timedelta(hours=2)  # a started match stays in the list while it is played
_CONFIDENCE = ((0.6, "high"), (0.45, "medium"), (0.0, "low"))


def web_row(prediction: Any, viewer: Viewer) -> dict:
    row = serialize_prediction(
        prediction, viewer.access.entitlements, viewer.access.user_context
    )
    row["league_name"] = display_name(prediction.league) if prediction.league else None
    return row


@router.get("")
def upcoming(
    days: int = Query(7, ge=1, le=14),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Predictions in progress or kicking off within `days`, soonest first."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # kickoff is naive UTC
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


@router.get("/history")
def history(
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
    league: str | None = Query(None, max_length=50),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Settled predictions, newest first."""
    stmt = get_bet_history(settled_only=True)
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


@router.get("/stats", dependencies=[Depends(get_viewer)])
def stats(db: Session = Depends(get_db)) -> dict:
    """How often the model's most likely outcome was right: overall, by league and by how
    sure it was. Aggregates over settled matches only, so nothing locked is revealed."""
    # ponytail: scans every settled row (~1,000 a season); cache it if that ever shows up.
    rows = db.execute(
        select(
            Prediction.league, Prediction.home_prob, Prediction.draw_prob,
            Prediction.away_prob, Prediction.actual_outcome,
        ).where(Prediction.result_settled.is_(True))
    ).all()  # fmt: skip
    total = {"settled": 0, "correct": 0}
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
        for bucket in buckets:
            bucket["settled"] += 1
            bucket["correct"] += pick == actual
    return {
        **total,
        "by_league": sorted(by_league.values(), key=lambda b: b["display_name"]),
        "by_confidence": [{"level": k, **v} for k, v in by_confidence.items()],
    }


@router.get("/{prediction_id}")
def one(
    prediction_id: int,
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """One prediction. Locked rows are returned locked (unlike /v1/predictions/{id}'s 402)
    so the match page can show the fixture and offer the way to open it."""
    prediction = db.execute(
        select(Prediction)
        .options(selectinload(Prediction.match))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if prediction is None:
        raise HTTPException(status_code=404, detail={"error": "not_found"})
    return web_row(prediction, viewer)
