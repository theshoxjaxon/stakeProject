"""A user's own 1X2 picks, and the public leaderboard built from them.

A pick is accepted only before kickoff and only on a prediction the user can see (the
points it would pay reveal the probability). A correct pick scores 1000 / probability in
percent, so a bold pick pays more. Probabilities are frozen at kickoff by the pipeline.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from src.api.deps import Viewer, get_db, get_viewer, require_viewer
from src.api.routers.matches import web_row
from src.api.serializers import _probabilities_usable, serialize_prediction
from src.models import Identity, Match, Organization, Prediction, User, UserPick
from src.outcomes import normalize_outcome

router = APIRouter()


class PickRequest(BaseModel):
    outcome: Literal["H", "D", "A"]


def points(prediction: Any, outcome: str) -> int | None:
    """1000 / the outcome's probability in whole percent (as the UI shows it)."""
    if not _probabilities_usable(prediction):
        return None
    p = {
        "H": prediction.home_prob,
        "D": prediction.draw_prob,
        "A": prediction.away_prob,
    }
    # Half-up, like the UI's Math.round (Python's round() would make 62.5 -> 62).
    percent = max(1, math.floor(p[outcome] * 100 + 0.5))
    return math.floor(1000 / percent + 0.5)


def score(picks: list[tuple[str, Any]]) -> dict:
    """Points, accuracy and current streak for (outcome, prediction) pairs in kickoff order."""
    settled = correct = total = streak = 0
    for outcome, prediction in picks:
        actual = (
            normalize_outcome(prediction.actual_outcome)
            if prediction.result_settled
            else None
        )
        worth = points(prediction, outcome)
        if actual is None or worth is None:
            continue
        settled += 1
        if outcome == actual:
            correct, total, streak = correct + 1, total + worth, streak + 1
        else:
            streak = 0
    return {
        "points": total,
        "settled": settled,
        "correct": correct,
        "accuracy": correct / settled if settled else None,
        "streak": streak,
    }


@router.get("/me/picks")
def my_picks(
    viewer: Viewer = Depends(require_viewer), db: Session = Depends(get_db)
) -> dict:
    rows = db.execute(
        select(UserPick, Prediction)
        .join(Prediction, UserPick.prediction_id == Prediction.id)
        .options(selectinload(Prediction.match))
        .where(UserPick.user_id == viewer.user_id)
        .order_by(Prediction.kickoff, Prediction.id)
    ).all()
    return {
        "items": [
            {
                "prediction_id": pick.prediction_id,
                "outcome": pick.outcome,
                "points": points(prediction, pick.outcome),
                "match": web_row(prediction, viewer, own_pick=True),
            }
            for pick, prediction in rows
        ],
        "summary": score([(pick.outcome, prediction) for pick, prediction in rows]),
    }


@router.put("/me/picks/{prediction_id}")
def put_pick(
    prediction_id: int,
    body: PickRequest,
    viewer: Viewer = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    prediction = db.execute(
        select(Prediction)
        .options(selectinload(Prediction.match))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if prediction is None:
        raise HTTPException(status_code=404, detail={"error": "not_found"})
    serialize_prediction(  # raises PredictionLocked (402) outside the caller's leagues
        prediction,
        viewer.access.entitlements,
        viewer.access.user_context,
        raise_if_locked=True,
    )
    _refuse_if_started(prediction)
    if points(prediction, body.outcome) is None:
        raise HTTPException(status_code=409, detail={"error": "no_prediction"})

    own = (UserPick.user_id == viewer.user_id, UserPick.prediction_id == prediction_id)
    change = update(UserPick).where(*own).values(outcome=body.outcome)
    if not db.execute(change).rowcount:
        try:
            with db.begin_nested():
                db.add(
                    UserPick(
                        user_id=viewer.user_id,
                        prediction_id=prediction_id,
                        outcome=body.outcome,
                    )
                )
        except IntegrityError:  # a double tap: the other request inserted it first
            db.execute(change)
    db.commit()
    return {
        "prediction_id": prediction_id,
        "outcome": body.outcome,
        "points": points(prediction, body.outcome),
    }


@router.delete("/me/picks/{prediction_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pick(
    prediction_id: int,
    viewer: Viewer = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> None:
    """Withdraw a pick. Idempotent, but a started match keeps its pick (409)."""
    pick = db.execute(
        select(UserPick).where(
            UserPick.user_id == viewer.user_id, UserPick.prediction_id == prediction_id
        )
    ).scalar_one_or_none()
    if pick is None:
        return
    _refuse_if_started(db.get(Prediction, prediction_id))
    db.execute(delete(UserPick).where(UserPick.id == pick.id))
    db.commit()


def _refuse_if_started(prediction: Prediction) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    kickoff = prediction.kickoff
    if prediction.result_settled or kickoff is None or kickoff <= now:
        raise HTTPException(status_code=409, detail={"error": "match_started"})


@router.get("/leaderboard")
def leaderboard(
    limit: int = Query(50, ge=1, le=100),
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Players with at least one settled pick, most points first. Shows a display name only
    (the Telegram first name, else the name chosen at sign-up): never an id or an e-mail.
    """
    # ponytail: scores every settled pick per request; a stored total if picks reach ~100k.
    rows = db.execute(
        select(UserPick.user_id, UserPick.outcome, Prediction)
        .join(Prediction, UserPick.prediction_id == Prediction.id)
        .join(Match, Prediction.match_id == Match.id)
        .join(User, UserPick.user_id == User.id)
        .where(Prediction.result_settled.is_(True), User.is_active.is_(True))
        .order_by(Prediction.kickoff, Prediction.id)
    ).all()
    picks: dict[uuid.UUID, list[tuple[str, Any]]] = {}
    for user_id, outcome, prediction in rows:
        picks.setdefault(user_id, []).append((outcome, prediction))
    table = [(user_id, score(p)) for user_id, p in picks.items()]
    table = [row for row in table if row[1]["settled"]]
    table.sort(key=lambda r: (-r[1]["points"], -r[1]["accuracy"], str(r[0])))

    shown = [
        (rank, user_id, s)
        for rank, (user_id, s) in enumerate(table, 1)
        if rank <= limit or user_id == viewer.user_id
    ]
    names = dict(
        db.execute(
            select(User.id, Organization.name)
            .join(Organization, User.org_id == Organization.id)
            .where(User.id.in_([user_id for _, user_id, _ in shown]))
        ).all()
    )
    names.update(
        db.execute(
            select(Identity.user_id, Identity.first_name).where(
                Identity.user_id.in_(list(names)), Identity.first_name.is_not(None)
            )
        ).all()
    )
    return {
        "items": [
            {"rank": rank, "name": names[uid], "you": uid == viewer.user_id, **s}
            for rank, uid, s in shown
        ],
        "players": len(table),
    }
