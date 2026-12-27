"""The signed-in user's own settings. Mounted at /v1/me by src/api/__init__.py.

PUT /v1/me/free-league — choose the one league a free plan sees in full. Any plan may
set it (it only matters while the plan's entitlements say leagues == "one").
GET /v1/me/referral    — the caller's invite link and how many friends used it.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src import config
from src.api.deps import (
    Principal,
    Viewer,
    enforce_daily_rate_limit,
    get_db,
    require_viewer,
)
from src.billing import referrals
from src.billing.access import UserContext, needs_league_choice
from src.billing.entitlements import entitlements_for
from src.billing.free_league import (
    ChangeTooSoon,
    UnknownLeague,
    changeable_at,
    set_free_league,
)
from src.billing.plans import plan_state
from src.core import telegram_bot
from src.leagues import available_leagues, display_name
from src.models import User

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


@lru_cache(maxsize=1)  # a failure raises, so only a real answer is kept
def _bot_username() -> str:
    return telegram_bot.call("getMe")["username"]


class ReferralResponse(BaseModel):
    link: str | None  # None: no paid monthly plan or Max right now
    joined: int
    paid: int


@router.get("/referral", response_model=ReferralResponse)
def my_referral(
    viewer: Viewer = Depends(require_viewer), db: Session = Depends(get_db)
) -> ReferralResponse:
    user = db.get(User, viewer.user_id)
    link = None
    if config.TELEGRAM_BOT_TOKEN and referrals.can_invite(
        db, user.org_id, datetime.now(timezone.utc)
    ):
        try:
            link = f"https://t.me/{_bot_username()}?start={referrals.code(user.id)}"
        except telegram_bot.TelegramSendError as exc:
            raise HTTPException(
                status_code=502, detail={"error": "telegram_unreachable"}
            ) from exc
    joined, paid = referrals.counts(db, user.id)
    return ReferralResponse(link=link, joined=joined, paid=paid)
