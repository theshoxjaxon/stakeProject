"""grant_and_commit: the transaction around grant_subscription, plus cache invalidation.

The API plan cache (Redis, 60s) is dropped AFTER the commit, so the next request reads
the new plan immediately. If Redis is down the delete is skipped with a warning: the
cache TTL (60s, shortened to the next plan change) bounds how stale it can get.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

import redis as redis_lib
from sqlalchemy.orm import Session

from src.billing.plans import grant_subscription
from src.models import Order, Subscription

logger = logging.getLogger(__name__)


def plan_cache_key(org_id: uuid.UUID | str) -> str:
    return f"org_plan:{org_id}"


def invalidate_plan_cache(
    redis_client: redis_lib.Redis, org_id: uuid.UUID | str
) -> None:
    try:
        redis_client.delete(plan_cache_key(org_id))
    except redis_lib.RedisError as exc:
        logger.warning(
            "plan cache delete failed (%s); it expires on its own", type(exc).__name__
        )


def grant_and_commit(
    session: Session,
    redis_client: redis_lib.Redis,
    org_id: uuid.UUID,
    plan: str,
    days: int,
    source: str,
    order: Order | None = None,
    now: datetime | None = None,
    *,
    granted_by: uuid.UUID | None = None,
    reason: str | None = None,
) -> list[Subscription]:
    try:
        created = grant_subscription(
            session, org_id, plan, days, source, order, now,
            granted_by=granted_by, reason=reason,
        )  # fmt: skip
        session.commit()
    except Exception:
        session.rollback()
        raise
    invalidate_plan_cache(redis_client, org_id)
    return created
