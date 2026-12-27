"""Invite a friend: when the friend first pays, both get a free week.

- The inviter must have a paid monthly plan or paid Max running at that moment.
- Any first purchase of the friend counts, one week included.
- The friend's week is on the plan they bought; the inviter's is on the lower of the two
  plans. Otherwise a cheap Pro week on a second account would earn a Max week.

Both weeks carry the friend's order as `source_order`, so refunding it closes them too.
Framework-free: nothing here commits, except `remember`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.billing.entitlements import PLAN_RANK
from src.billing.plans import _utc, effective_plan, grant_subscription
from src.models import Identity, Order, PlanPrice, Referral, Subscription, User

FREE_DAYS = 7
PREFIX = "ref_"  # t.me/<bot>?start=ref_<user id>


@dataclass(frozen=True)
class Gift:
    org_id: uuid.UUID
    user_id: uuid.UUID
    plan: str
    until: datetime


def code(user_id: uuid.UUID) -> str:
    return PREFIX + user_id.hex


def remember(db: Session, friend_telegram_id: int, payload: str) -> None:
    """Keep who invited this person. The caller checks that they have no account yet."""
    if not payload.startswith(PREFIX):
        return
    try:
        inviter_id = uuid.UUID(hex=payload.removeprefix(PREFIX))
    except ValueError:
        return
    friend = str(friend_telegram_id)
    if db.get(User, inviter_id) is None or db.get(Referral, friend) is not None:
        return
    db.add(Referral(friend_telegram_id=friend, inviter_id=inviter_id))
    try:
        db.commit()
    except IntegrityError:  # two taps at once: the first one stays
        db.rollback()


def can_invite(db: Session, org_id: uuid.UUID, now: datetime) -> bool:
    """A monthly plan or Max, paid for and running now. Gifts do not count."""
    rows = db.execute(
        select(Subscription, PlanPrice.period)
        .join(Order, Order.id == Subscription.source_order)
        .join(PlanPrice, PlanPrice.id == Order.plan_price_id)
        .where(Subscription.org_id == org_id, Subscription.source != "invite")
    )
    return any(
        (sub.plan == "max" or period == "month")
        and _utc(sub.starts_at) <= now < _utc(sub.ends_at)
        for sub, period in rows
    )


def reward(db: Session, order: Order, plan: str, now: datetime) -> list[Gift]:
    """Call right after a purchase of `plan` was granted, in the same transaction.
    The gifts for the friend and the inviter, or [] when there is nothing to give."""
    referral = db.execute(
        select(Referral)
        .join(Identity, Identity.provider_subject == Referral.friend_telegram_id)
        .where(Identity.provider == "telegram", Identity.user_id == order.user_id)
        .with_for_update(of=Referral)
    ).scalar_one_or_none()
    if referral is None or referral.order_id is not None:
        return []
    paid_before = db.execute(
        select(Order.id).where(
            Order.org_id == order.org_id, Order.id != order.id, Order.paid_at.isnot(None)
        )
    ).first()
    inviter = db.get(User, referral.inviter_id)
    if paid_before or not inviter.is_active or not can_invite(db, inviter.org_id, now):
        return []

    lower = min(plan, effective_plan(db, inviter.org_id, now), key=PLAN_RANK.__getitem__)
    gifts = []
    for org_id, user_id, gift_plan in (
        (order.org_id, order.user_id, plan),
        (inviter.org_id, inviter.id, lower),
    ):
        rows = grant_subscription(
            db, org_id, gift_plan, FREE_DAYS, "invite", now=now, reason="friend invited"
        )
        for row in rows:
            row.source_order = order.id
        gifts.append(Gift(org_id, user_id, gift_plan, max(_utc(r.ends_at) for r in rows)))
    referral.order_id = order.id
    db.flush()
    return gifts


def counts(db: Session, inviter_id: uuid.UUID) -> tuple[int, int]:
    """(friends who opened an account, friends whose payment earned the free weeks)"""
    joined, paid = db.execute(
        select(func.count(), func.count(Referral.order_id))
        .select_from(Referral)
        .join(Identity, Identity.provider_subject == Referral.friend_telegram_id)
        .where(Identity.provider == "telegram", Referral.inviter_id == inviter_id)
    ).one()
    return joined, paid
