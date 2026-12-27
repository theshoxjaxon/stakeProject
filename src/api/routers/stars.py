"""Telegram Stars: the only payment Telegram allows for digital services inside a bot or
Mini App (telegram.org/tos/bot-developers, 6.2). Mounted at /v1 by src/api/__init__.py.

1. POST /v1/billing/stars   a pending order and an invoice link, opened by the Mini App
2. pre_checkout_query       Telegram asks "may this person pay?" (answer within 10 s)
3. successful_payment       the Stars arrived: only this opens the plan
4. /stars                    the owner's command: balance and paid orders
5. /refund <charge id>      the owner's command: Stars back, plan closed

The webhook in payments.py calls 2-5. On sale only while `plan_prices` has XTR rows.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

import redis as redis_lib
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src import config
from src.api import health
from src.api.deps import Viewer, get_db, get_redis, rate_limit, require_viewer
from src.api.serializers import _as_utc
from src.billing import referrals
from src.billing.orders import create_order
from src.billing.plans import grant_subscription
from src.billing.service import invalidate_plan_cache
from src.core import telegram_bot
from src.models import Order, Payment, PlanPrice, Subscription, User

logger = logging.getLogger(__name__)
router = APIRouter()

PROVIDER = "stars"
CURRENCY = "XTR"


class StarsRequest(BaseModel):
    price_id: int


@router.post("/billing/stars", status_code=status.HTTP_201_CREATED)
def star_invoice(
    body: StarsRequest,
    viewer: Viewer = Depends(require_viewer),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    if not config.TELEGRAM_BOT_TOKEN:
        raise HTTPException(status_code=503, detail={"error": "payments_closed"})
    price = db.get(PlanPrice, body.price_id)
    if price is None or not price.active or price.currency != CURRENCY:
        raise HTTPException(status_code=422, detail={"error": "unknown_price"})
    # Opening an invoice is not a purchase: allow more tries than for payment claims.
    rate_limit(
        redis_client, "stars", str(viewer.user_id), config.ORDER_RATE_LIMIT * 4, 86400
    )
    order = create_order(
        db, org_id=db.get(User, viewer.user_id).org_id, user_id=viewer.user_id, plan_price_id=price.id, provider=PROVIDER
    )  # fmt: skip
    plan = price.plan.capitalize()
    try:
        link = telegram_bot.call(
            "createInvoiceLink",
            title=f"EdgeAI {plan}",
            description=f"EdgeAI {plan}, {price.days} days",
            payload=str(order.id),
            currency=CURRENCY,
            prices=[{"label": f"{plan}, {price.days} days", "amount": int(order.amount_minor)}],
        )  # fmt: skip
    except telegram_bot.TelegramSendError as exc:
        db.rollback()
        logger.error("star invoice not created: %s", exc)
        health.bump(redis_client, "bot_error")
        raise HTTPException(status_code=502, detail={"error": "telegram_unreachable"})
    db.commit()
    return {"link": link}


def _locked_order(db: Session, payload: str | None) -> Order | None:
    try:
        order_id = uuid.UUID(payload or "")
    except ValueError:
        return None
    return db.execute(
        select(Order)
        .where(Order.id == order_id, Order.provider == PROVIDER)
        .with_for_update()
    ).scalar_one_or_none()


def may_pay(event: dict, db: Session) -> bool:
    order = _locked_order(db, event.get("invoice_payload"))
    return (
        order is not None
        and order.status == "pending"
        and event.get("currency") == CURRENCY
        and event.get("total_amount") == order.amount_minor
    )


def paid(event: dict, payer: int, db: Session, redis_client: redis_lib.Redis):
    """Open the plan. (plan, until, charge, gifts), or None when there is nothing new to say.

    Telegram repeats an update until it gets a 200, so the charge id is applied once and
    an unexpected error is left to surface: the next delivery tries again."""
    charge = event["telegram_payment_charge_id"]
    order = _locked_order(db, event.get("invoice_payload"))
    if db.execute(
        select(Payment.id).where(
            Payment.provider == PROVIDER, Payment.provider_txn_id == charge
        )
    ).first():
        return None
    if order is None or order.status != "pending":
        # One invoice paid twice at the same moment: give the second payment back.
        logger.error("star payment %s has no open order: refunding", charge)
        telegram_bot.call(
            "refundStarPayment", user_id=payer, telegram_payment_charge_id=charge
        )
        return None
    now = datetime.now(timezone.utc)
    price = db.get(PlanPrice, order.plan_price_id)
    order.status, order.paid_at = "paid", now
    db.add(
        Payment(
            order_id=order.id, provider=PROVIDER, provider_txn_id=charge, state="paid",
            amount_minor=event["total_amount"], raw_event={"payer": payer},
        )
    )  # fmt: skip
    created = grant_subscription(
        db, order.org_id, price.plan, price.days, "purchase", order, now
    )
    until = max(_as_utc(s.ends_at) for s in created)
    org_id, plan = order.org_id, price.plan
    gifts = referrals.reward(db, order, plan, now)
    db.commit()
    invalidate_plan_cache(redis_client, org_id)
    logger.info("star payment %s: %s until %s", charge, plan, until)
    return plan, until, charge, gifts


def refund(charge: str, db: Session, redis_client: redis_lib.Redis) -> str:
    """Give the Stars back and close what they opened. Returns the answer for the owner."""
    payment = db.execute(
        select(Payment)
        .where(Payment.provider == PROVIDER, Payment.provider_txn_id == charge)
        .with_for_update()
    ).scalar_one_or_none()
    if payment is None:
        return "No Stars payment with this id."
    if payment.state == "refunded":
        return "Already refunded."
    try:
        telegram_bot.call(
            "refundStarPayment",
            user_id=payment.raw_event["payer"],
            telegram_payment_charge_id=charge,
        )
    except telegram_bot.TelegramSendError as exc:
        if "ALREADY_REFUNDED" not in str(exc):  # else: finish what an earlier try began
            db.rollback()
            return f"Not refunded: {exc}"
    now = datetime.now(timezone.utc)
    order = db.get(Order, payment.order_id)
    payment.state = order.status = "refunded"
    # ponytail: Pro time that an upgrade turned into Max days is not given back, and later
    # periods do not move forward. Grant days by hand in the panel if it ever matters.
    # The free weeks of an invited friend's payment carry its order too, so they close here.
    org_ids = {order.org_id}
    for sub in db.execute(
        select(Subscription).where(Subscription.source_order == order.id)
    ).scalars():
        org_ids.add(sub.org_id)
        if _as_utc(sub.ends_at) > now:
            sub.starts_at = min(_as_utc(sub.starts_at), now)
            sub.ends_at = now
    db.commit()
    for org_id in org_ids:
        invalidate_plan_cache(redis_client, org_id)
    return "Refunded. The plan is closed."


def report(db: Session) -> str:
    """/stars: what Telegram holds for the bot next to what our own records say was paid."""
    count, total = db.execute(
        select(func.count(), func.coalesce(func.sum(Payment.amount_minor), 0)).where(
            Payment.provider == PROVIDER, Payment.state == "paid"
        )
    ).one()
    try:
        balance = telegram_bot.call("getMyStarBalance")["amount"]
    except telegram_bot.TelegramSendError as exc:
        balance = f"unknown ({exc})"
    return f"Bot balance: {balance} ⭐\nPaid orders, refunds not counted: {count}, {total} ⭐"
