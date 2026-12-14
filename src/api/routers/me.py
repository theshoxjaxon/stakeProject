"""The signed-in user's own settings. Mounted at /v1/me by src/api/__init__.py.

PUT /v1/me/free-league — choose the one league a free plan sees in full. Any plan may
set it (it only matters while the plan's entitlements say leagues == "one").
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.deps import Principal, enforce_daily_rate_limit, get_db
from src.billing.access import UserContext, needs_league_choice
from src.billing.entitlements import entitlements_for
from src.billing.free_league import (
    ChangeTooSoon,
    UnknownLeague,
    changeable_at,
    set_free_league,
)
from src.billing.plans import plan_state
from src.leagues import available_leagues, display_name

router = APIRouter()


class FreeLeagueRequest(BaseModel):
    league: str = Field(..., min_length=1, max_length=50)


class FreeLeagueResponse(BaseModel):
    free_league: str
    free_league_display_name: str
    free_league_changeable_at: datetime | None
    needs_league_choice: bool


@router.put("/free-league", response_model=FreeLeagueResponse)
def put_free_league(
    body: FreeLeagueRequest,
    principal: Principal = Depends(enforce_daily_rate_limit),
    db: Session = Depends(get_db),
) -> FreeLeagueResponse:
    if principal.user_id is None:
        raise HTTPException(
            status_code=403, detail={"error": "not_available_for_api_keys"}
        )
    now = datetime.now(timezone.utc)
    leagues = available_leagues(db)
    try:
        user = set_free_league(
            db,
            uuid.UUID(principal.user_id),
            uuid.UUID(principal.org_id),
            body.league,
            {league["key"] for league in leagues},
            now,
        )
    except UnknownLeague:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail={"error": "unknown_league", "available_leagues": leagues},
        )
    except ChangeTooSoon as exc:
        db.rollback()
        retry_after = max(1, int((exc.available_at - now).total_seconds()))
        raise HTTPException(
            status_code=429,
            detail={
                "error": "free_league_cooldown",
                "available_at": exc.available_at.isoformat(),
            },
            headers={"Retry-After": str(retry_after)},
        )
    db.commit()
    entitlements = entitlements_for(
        plan_state(db, uuid.UUID(principal.org_id), now).plan
    )
    return FreeLeagueResponse(
        free_league=user.free_league,
        free_league_display_name=display_name(user.free_league),
        free_league_changeable_at=changeable_at(user, now),
        needs_league_choice=needs_league_choice(
            entitlements, UserContext(free_league=user.free_league)
        ),
    )
