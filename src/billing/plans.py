"""The subscription rules. Framework-free: a SQLAlchemy session in, plain values out.

An org's plan is COMPUTED from its `subscriptions` rows, never stored and never expired
by a job: the highest plan whose [starts_at, ends_at) contains `now`, else "free".
Every way of getting a plan (admin grant now; Stars/Payme webhooks later) goes through
grant_subscription, so the stacking and upgrade rules live in exactly one place.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.billing.catalog import active_price
from src.billing.entitlements import PLAN_RANK
from src.models import Order, Organization, PlanPrice, Subscription

PAID_PLANS = ("pro", "max")
SOURCES = ("purchase", "upgrade_credit", "manual", "invite")


class BillingError(ValueError):
    """A grant that cannot be applied (bad plan/days/source, unknown org, wrong order)."""


class UnknownOrganization(BillingError):
    """The org to grant to does not exist."""


@dataclass(frozen=True)
class PlanState:
    plan: str
    # End of the uninterrupted run of `plan` (stacked rows included); None on free.
    ends_at: datetime | None
    # The next instant anything about this org's plan can change; None if never.
    valid_until: datetime | None


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc(dt: datetime) -> datetime:
    """Aware UTC. SQLite hands back naive datetimes; Postgres timestamptz is aware."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _org_rows(session: Session, org_id: uuid.UUID) -> list[Subscription]:
    return list(
        session.execute(
            select(Subscription).where(Subscription.org_id == org_id)
        ).scalars()
    )


def plan_state(
    session: Session, org_id: uuid.UUID, now: datetime | None = None
) -> PlanState:
    now = _utc(now) if now is not None else utcnow()
    rows = _org_rows(session, org_id)
    active = [r for r in rows if _utc(r.starts_at) <= now < _utc(r.ends_at)]

    boundaries = [_utc(r.ends_at) for r in active] + [
        _utc(r.starts_at) for r in rows if _utc(r.starts_at) > now
    ]
    valid_until = min(boundaries) if boundaries else None

    if not active:
        return PlanState("free", None, valid_until)

    plan = max((r.plan for r in active), key=lambda p: PLAN_RANK.get(p, 0))
    same = [r for r in rows if r.plan == plan]
    run_end = max(_utc(r.ends_at) for r in active if r.plan == plan)
    while True:  # follow rows that start at or before the run's end
        extended = max(
            (
                _utc(r.ends_at)
                for r in same
                if _utc(r.starts_at) <= run_end < _utc(r.ends_at)
            ),
            default=None,
        )
        if extended is None:
            break
        run_end = extended
    return PlanState(plan, run_end, valid_until)


def effective_plan(
    session: Session, org_id: uuid.UUID, now: datetime | None = None
) -> str:
    return plan_state(session, org_id, now).plan


# --- granting -------------------------------------------------------------------------


def _price_basis(
    session: Session, plan: str, order: Order | None
) -> tuple[int, int, str]:
    """(amount_minor, days, currency) that `plan` cost: the order's own price when it has
    one for this plan, otherwise the catalog's monthly UZS price."""
    if order is not None:
        price = session.get(PlanPrice, order.plan_price_id)
        if price is not None and price.plan == plan:
            return int(order.amount_minor), price.days, order.currency
    catalog = active_price(session, plan, "month", "UZS")
    if catalog is None:
        raise BillingError(f"no active monthly UZS price for {plan}")
    return int(catalog.amount_minor), catalog.days, catalog.currency


def _upgrade_bonus_days(
    session: Session,
    pro_rows: list[Subscription],
    now: datetime,
    max_order: Order | None,
) -> int:
    """Whole max days a pro→max upgrade earns for the pro time still unused.

    value of the unused pro time ÷ the daily price of max, rounded DOWN. Exact integer
    (Fraction) arithmetic; money never touches a float.
    """
    max_amount, max_days, max_currency = _price_basis(session, "max", max_order)
    bases = []
    for row in pro_rows:
        order = session.get(Order, row.source_order) if row.source_order else None
        bases.append((row, _price_basis(session, "pro", order)))
    if any(basis[2] != max_currency for _, basis in bases):
        # Orders in different currencies can't be compared: price both from the catalog.
        max_amount, max_days, _ = _price_basis(session, "max", None)
        bases = [(row, _price_basis(session, "pro", None)) for row, _ in bases]

    value = Fraction(0)  # in the currency's minor unit
    for row, (amount, days, _) in bases:
        remaining = int(
            (_utc(row.ends_at) - max(_utc(row.starts_at), now)).total_seconds()
        )
        if remaining > 0:
            value += Fraction(amount * remaining, days * 86400)
    return math.floor(value * max_days / max_amount)


def grant_subscription(
    session: Session,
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
    """Give `org_id` `days` days of `plan`. The one function every source uses.

    - Same plan: stacks. The new period starts when the latest period of that plan (or a
      higher one) ends, or now if nothing is running.
    - Downgrade (pro while max is active) never shortens access: pro starts after max.
    - Upgrade pro→max with pro time left: the pro rows end now and their unused value
      becomes extra max days (a separate `upgrade_credit` row after the paid days).
    - Stacking a higher plan pushes already-queued lower-plan rows back by the same days,
      so time paid for is never swallowed.

    Runs in the caller's transaction and does NOT commit (see service.grant_and_commit,
    which also drops the plan cache). The org row is locked first so two concurrent
    grants for one org cannot both read the same "latest end".
    """
    if plan not in PAID_PLANS:
        raise BillingError(f"cannot grant plan {plan!r}")
    if source not in SOURCES:
        raise BillingError(f"unknown source {source!r}")
    if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
        raise BillingError("days must be a positive integer")
    if order is not None and order.org_id != org_id:
        raise BillingError("order belongs to another organization")
    now = _utc(now) if now is not None else utcnow()

    locked = session.execute(
        select(Organization.id).where(Organization.id == org_id).with_for_update()
    ).scalar_one_or_none()
    if locked is None:
        raise UnknownOrganization(f"unknown organization {org_id}")

    rows = [r for r in _org_rows(session, org_id) if _utc(r.ends_at) > now]
    rank = PLAN_RANK[plan]
    common = dict(
        org_id=org_id,
        source_order=order.id if order is not None else None,
        granted_by=granted_by,
        reason=reason,
    )

    pro_active = any(
        r.plan == "pro" and _utc(r.starts_at) <= now < _utc(r.ends_at) for r in rows
    )
    max_exists = any(r.plan == "max" for r in rows)
    created: list[Subscription] = []

    if plan == "max" and pro_active and not max_exists:
        pro_rows = [r for r in rows if r.plan == "pro"]
        bonus = _upgrade_bonus_days(session, pro_rows, now, order)
        for row in pro_rows:  # the pro time is spent: converted into `bonus` max days
            if _utc(row.starts_at) <= now:
                row.ends_at = now
            else:
                row.starts_at = row.ends_at = now
        paid_end = now + timedelta(days=days)
        created.append(
            Subscription(
                plan="max", starts_at=now, ends_at=paid_end, source=source, **common
            )
        )
        if bonus > 0:
            created.append(
                Subscription(
                    plan="max",
                    starts_at=paid_end,
                    ends_at=paid_end + timedelta(days=bonus),
                    source="upgrade_credit",
                    **common,
                )
            )
    else:
        latest = max(
            (_utc(r.ends_at) for r in rows if PLAN_RANK.get(r.plan, 0) >= rank),
            default=now,
        )
        start = max(now, latest)
        shift = timedelta(days=days)
        for row in rows:  # queued lower-plan time moves back; it is not lost
            if PLAN_RANK.get(row.plan, 0) < rank and _utc(row.starts_at) >= start:
                row.starts_at = _utc(row.starts_at) + shift
                row.ends_at = _utc(row.ends_at) + shift
        created.append(
            Subscription(
                plan=plan,
                starts_at=start,
                ends_at=start + shift,
                source=source,
                **common,
            )
        )

    session.add_all(created)
    session.flush()
    return created
