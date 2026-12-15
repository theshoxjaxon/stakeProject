"""Platform-operator routes. Mounted at /v1/admin by src/api/__init__.py.

Every route here requires require_platform_admin: an owner/admin of the
organization named by PLATFORM_ADMIN_ORG_ID. Nobody else, on any plan.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Literal

import redis as redis_lib
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src import config
from src.api.deps import (
    Principal,
    client_ip,
    forwarded_chain,
    get_db,
    get_redis,
    require_platform_admin,
)
from src.billing.plans import UnknownOrganization, plan_state
from src.billing.service import grant_and_commit

logger = logging.getLogger(__name__)
router = APIRouter()


class GrantRequest(BaseModel):
    org_id: uuid.UUID
    plan: Literal["pro", "max"]
    days: int = Field(..., ge=1, le=366)
    reason: str = Field(..., min_length=3, max_length=500)


class GrantedPeriod(BaseModel):
    plan: str
    starts_at: datetime
    ends_at: datetime
    source: str


class GrantResponse(BaseModel):
    org_id: str
    plan: str  # the org's plan right now, after the grant
    ends_at: datetime | None
    granted: list[GrantedPeriod]


@router.post("/billing/grant", response_model=GrantResponse)
def grant_plan(
    body: GrantRequest,
    principal: Principal = Depends(require_platform_admin),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> GrantResponse:
    """Give an org `days` days of a plan by hand (the beta, before any payment provider).

    Goes through the same grant_subscription as every future source, so stacking and the
    pro→max upgrade credit apply. The admin's id and the reason are stored on the rows
    and logged.
    """
    try:
        created = grant_and_commit(
            db,
            redis_client,
            body.org_id,
            body.plan,
            body.days,
            "manual",
            granted_by=uuid.UUID(principal.user_id),
            reason=body.reason,
        )
    except UnknownOrganization:
        raise HTTPException(status_code=404, detail={"error": "unknown_organization"})
    logger.info(
        "admin grant: admin=%s org=%s plan=%s days=%s reason=%r",
        principal.user_id, body.org_id, body.plan, body.days, body.reason,
    )  # fmt: skip
    state = plan_state(db, body.org_id, datetime.now(timezone.utc))
    return GrantResponse(
        org_id=str(body.org_id),
        plan=state.plan,
        ends_at=state.ends_at,
        granted=[
            GrantedPeriod(
                plan=s.plan, starts_at=s.starts_at, ends_at=s.ends_at, source=s.source
            )
            for s in created
        ],
    )


@router.get("/debug/client-ip")
def debug_client_ip(
    request: Request,
    principal: Principal = Depends(require_platform_admin),
) -> dict:
    """What the rate limiters will key on for THIS request.

    One-off deploy check for TRUSTED_PROXY_HOPS: call it with a spoofed
    `X-Forwarded-For: 1.2.3.4` and compare. If `client_ip` is your real address,
    the setting is right; if it is 1.2.3.4 or a proxy's address, adjust it.
    Returns the hop count and the chosen address only — no other headers.
    Delete this module once the value is verified.
    """
    return {
        "x_forwarded_for_hops": len(forwarded_chain(request)),
        "trusted_proxy_hops": config.TRUSTED_PROXY_HOPS,
        "client_ip": client_ip(request),
    }
