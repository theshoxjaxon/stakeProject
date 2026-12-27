"""Billing read endpoints. Mounted at /v1/billing by src/api/__init__.py.

GET /plans         the public catalog: what each plan includes and what it costs
GET /subscription  the caller's own org: current plan, when it ends, and its history

Buying a plan is in payments.py; an admin can also grant one by hand
(POST /v1/admin/billing/grant).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import config
from src.api.deps import Principal, current_principal, get_db
from src.billing.catalog import active_prices, format_amount
from src.billing.plans import plan_state
from src.models import Subscription

router = APIRouter()

# Not advertised: early_hours is not enforced yet, and no AI-preview data exists to
# serve. They stay in /me and in ENTITLEMENTS; they join the catalog when they are real.
_NOT_ADVERTISED = {"early_hours", "ai_preview"}
_HISTORY_LIMIT = 50


class PriceOut(BaseModel):
    id: int
    period: str
    days: int
    currency: str
    amount_minor: int  # integer, in the currency's minor unit (UZS: tiyin)
    display: str  # e.g. "67 000 UZS"


class PlanOut(BaseModel):
    plan: str
    entitlements: dict
    prices: list[PriceOut]


class CatalogOut(BaseModel):
    plans: list[PlanOut]


class SubscriptionOut(BaseModel):
    id: str
    plan: str
    starts_at: datetime
    ends_at: datetime
    source: str
    order_id: str | None


class CurrentSubscriptionOut(BaseModel):
    plan: str
    ends_at: datetime | None
    history: list[SubscriptionOut]


@router.get("/plans", response_model=CatalogOut)
def list_plans(db: Session = Depends(get_db)) -> CatalogOut:
    """Public: no credential needed, so the pricing screen works before sign-in."""
    prices_by_plan: dict[str, list[PriceOut]] = {}
    for price in active_prices(db):
        prices_by_plan.setdefault(price.plan, []).append(
            PriceOut(
                id=price.id,
                period=price.period,
                days=price.days,
                currency=price.currency,
                amount_minor=int(price.amount_minor),
                display=format_amount(int(price.amount_minor), price.currency),
            )
        )
    return CatalogOut(
        plans=[
            PlanOut(
                plan=plan,
                entitlements={
                    key: value
                    for key, value in config.ENTITLEMENTS[plan].items()
                    if key not in _NOT_ADVERTISED
                },
                prices=prices_by_plan.get(plan, []),
            )
            for plan in config.PLAN_ORDER
        ]
    )


@router.get("/subscription", response_model=CurrentSubscriptionOut)
def my_subscription(
    principal: Principal = Depends(current_principal),
    db: Session = Depends(get_db),
) -> CurrentSubscriptionOut:
    org_id = uuid.UUID(principal.org_id)
    state = plan_state(db, org_id, datetime.now(timezone.utc))
    rows = (
        db.execute(
            select(Subscription)
            .where(
                Subscription.org_id == org_id,
                Subscription.ends_at > Subscription.starts_at,
            )
            .order_by(Subscription.starts_at.desc(), Subscription.created_at.desc())
            .limit(_HISTORY_LIMIT)
        )
        .scalars()
        .all()
    )
    return CurrentSubscriptionOut(
        plan=state.plan,
        ends_at=state.ends_at,
        history=[
            SubscriptionOut(
                id=str(r.id),
                plan=r.plan,
                starts_at=r.starts_at,
                ends_at=r.ends_at,
                source=r.source,
                # a free week's order may be the friend's, not this org's
                order_id=(
                    str(r.source_order)
                    if r.source_order and r.source != "invite"
                    else None
                ),
            )
            for r in rows
        ],
    )
