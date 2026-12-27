"""Payment by transfer, approved by hand. Mounted at /v1 by src/api/__init__.py.

1. GET  /v1/billing/checkout   where to pay, and the caller's latest order
2. POST /v1/billing/orders     "I have paid": a pending order; the bot messages the admin
3. POST /v1/telegram/webhook   the admin taps Approve or Reject under that message

Nothing here proves a payment: the admin checks the bank app before approving. An order
is decided once, under a row lock, so a double tap or a redelivered update cannot grant
twice. Only ADMIN_TELEGRAM_ID can decide.
"""

from __future__ import annotations

import hmac
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import redis as redis_lib
from fastapi import APIRouter, Body, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import activity, config
from src.api import health
from src.api.deps import Viewer, get_db, get_redis, rate_limit, require_viewer
from src.api.serializers import _as_utc
from src.billing.catalog import format_amount
from src.billing.orders import create_order
from src.billing.plans import grant_subscription
from src.billing.service import invalidate_plan_cache
from src.core import telegram_bot
from src.models import Identity, Order, Organization, Payment, PlanPrice, User

logger = logging.getLogger(__name__)
router = APIRouter()

PROVIDER = "transfer"
_TEXT = {
    "approved": {
        "uz": "✅ Toʻlov tasdiqlandi. {plan} ochildi, {until} gacha amal qiladi.",
        "ru": "✅ Оплата подтверждена. {plan} открыт до {until}.",
        "en": "✅ Payment approved. {plan} is open until {until}.",
    },
    "rejected": {
        "uz": "❌ {amount} toʻlov topilmadi. Toʻlagan boʻlsangiz, ilovada qayta yuboring.",
        "ru": "❌ Платёж {amount} не найден. Если вы платили, отправьте заявку ещё раз.",
        "en": "❌ Your {amount} payment was not found. If you did pay, send it again in the app.",
    },
    "start": {
        "uz": "⚽ <b>EdgeAI</b>\n\nHar bir oʻyin uchun uchta ehtimol: mezbon gʻalabasi, durang, mehmon gʻalabasi. Oʻtgan prognozlarning hammasi ochiq.\n\nIlovani oching:",
        "ru": "⚽ <b>EdgeAI</b>\n\nТри вероятности на каждый матч: победа хозяев, ничья, победа гостей. Все прошлые прогнозы открыты.\n\nОткройте приложение:",
        "en": "⚽ <b>EdgeAI</b>\n\nThree probabilities for every match: home win, draw, away win. Every past call is open to see.\n\nOpen the app:",
    },
    "help": {
        "uz": "<b>Qanday ishlaydi</b>\n\n1. Ilovani oching. Bepul rejada har 48 soatda 4 ta oʻyin ochiq.\n2. Oʻyinni bosing: ehtimollar va jamoalarning soʻnggi oʻyinlari chiqadi.\n3. Oʻz prognozingizni bering. Yutgan va yutqazganlaringiz “Tarix” boʻlimida.\n\nPro va Max — “Rejalar” boʻlimida. Toʻlovni qoʻlda tekshiramiz, odatda 10–20 daqiqa.\n\nBu ehtimol, kafolat emas. 18+",
        "ru": "<b>Как это работает</b>\n\n1. Откройте приложение. Бесплатно открыты 4 матча каждые 48 часов.\n2. Нажмите на матч: там вероятности и форма команд.\n3. Делайте свои прогнозы. Верные и неверные собраны в разделе «История».\n\nPro и Max — в разделе тарифов. Платежи проверяем вручную, обычно 10–20 минут.\n\nЭто вероятности, а не гарантии. 18+",
        "en": "<b>How it works</b>\n\n1. Open the app. The free plan opens 4 matches every 48 hours.\n2. Tap a match to see its probabilities and team form.\n3. Make your own picks. Your wins and losses are under Record.\n\nPro and Max are under Plans. Payments are checked by hand, usually within 10–20 minutes.\n\nThese are probabilities, not guarantees. 18+",
    },
}


def _text(key: str, lang: str | None, **values: str) -> str:
    options = _TEXT[key]
    return options.get((lang or "")[:2], options["en"]).format(**values)


def is_owner(telegram_id: Any) -> bool:
    return bool(config.ADMIN_TELEGRAM_ID) and telegram_id == config.ADMIN_TELEGRAM_ID


def _open() -> bool:
    return bool(
        config.TELEGRAM_BOT_TOKEN
        and config.ADMIN_TELEGRAM_ID
        and (config.PAYMENT_CARD or config.PAYMENT_CLICK_URL)
    )


def _order_out(order: Order, price: PlanPrice) -> dict:
    return {
        "id": str(order.id),
        "plan": price.plan,
        "period": price.period,
        "amount": format_amount(int(order.amount_minor), order.currency),
        "status": order.status,
        "created_at": _as_utc(order.created_at),
    }


@router.get("/billing/checkout")
def checkout(
    viewer: Viewer = Depends(require_viewer), db: Session = Depends(get_db)
) -> dict:
    row = db.execute(
        select(Order, PlanPrice)
        .join(PlanPrice, Order.plan_price_id == PlanPrice.id)
        .where(Order.user_id == viewer.user_id, Order.provider == PROVIDER)
        .order_by(Order.created_at.desc())
        .limit(1)
    ).first()
    is_open = _open()
    return {
        "open": is_open,
        "card": config.PAYMENT_CARD if is_open else None,
        "click_url": config.PAYMENT_CLICK_URL if is_open else None,
        "order": _order_out(*row) if row else None,
    }


class OrderRequest(BaseModel):
    price_id: int
    method: Literal["card", "click", "qr"]
    # Two customers can pay the same amount in the same minute: this tells them apart.
    payer: str = Field(..., max_length=40)

    @field_validator("payer")
    @classmethod
    def _one_line(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 2:
            raise ValueError("too short")
        return value


@router.post("/billing/orders", status_code=status.HTTP_201_CREATED)
def claim_payment(
    body: OrderRequest,
    viewer: Viewer = Depends(require_viewer),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    if not _open():
        raise HTTPException(status_code=503, detail={"error": "payments_closed"})
    user = db.get(User, viewer.user_id)
    # Serializes two taps, so one org never has two pending orders.
    db.execute(
        select(Organization.id).where(Organization.id == user.org_id).with_for_update()
    )
    if db.execute(
        select(Order.id).where(
            Order.org_id == user.org_id,
            Order.provider == PROVIDER,
            Order.status == "pending",
        )
    ).first():
        raise HTTPException(status_code=409, detail={"error": "order_pending"})
    price = db.get(PlanPrice, body.price_id)
    if price is None or not price.active or price.currency != "UZS":
        raise HTTPException(status_code=422, detail={"error": "unknown_price"})
    rate_limit(
        redis_client, "order", str(user.id), config.ORDER_RATE_LIMIT, 86400
    )  # fmt: skip
    order = create_order(
        db, org_id=user.org_id, user_id=user.id, plan_price_id=price.id, provider=PROVIDER
    )  # fmt: skip
    db.add(
        Payment(
            order_id=order.id, provider=PROVIDER, provider_txn_id=str(order.id),
            state="claimed", amount_minor=order.amount_minor,
            raw_event={"method": body.method, "payer": body.payer},
        )  # fmt: skip
    )
    db.flush()
    who = _identity(db, user.id)
    name = who.first_name if who else user.email
    try:
        telegram_bot.call(
            "sendMessage",
            chat_id=config.ADMIN_TELEGRAM_ID,
            text=(
                f"💳 {format_amount(int(order.amount_minor), order.currency)}\n"
                f"{price.plan.capitalize()} · {price.days} days · {body.method}\n"
                f"Paid by: {body.payer}\n"
                f"User: {name} (id {who.provider_subject if who else '-'})\n\n"
                "Check that the money arrived, then:"
            ),
            reply_markup={
                "inline_keyboard": [[
                    {"text": "✅ Approve", "callback_data": f"ok:{order.id}"},
                    {"text": "❌ Reject", "callback_data": f"no:{order.id}"},
                ]]
            },
        )  # fmt: skip
    except telegram_bot.TelegramSendError as exc:
        # Nobody would ever see this order, so do not keep it: the customer can retry.
        db.rollback()
        logger.error("payment claim not delivered to the admin: %s", exc)
        health.bump(redis_client, "bot_error")
        raise HTTPException(status_code=502, detail={"error": "admin_unreachable"})
    out = _order_out(order, price)
    db.commit()
    return out


def _identity(db: Session, user_id: uuid.UUID | None) -> Identity | None:
    return db.execute(
        select(Identity).where(
            Identity.user_id == user_id, Identity.provider == "telegram"
        )
    ).scalar_one_or_none()


def _tell(redis_client: redis_lib.Redis, method: str, **params: Any) -> None:
    """A message that may fail without undoing what was already saved."""
    try:
        telegram_bot.call(method, **params)
    except telegram_bot.TelegramSendError as exc:
        logger.warning("telegram: %s", exc)
        health.bump(redis_client, "bot_error")


@router.post("/telegram/webhook", include_in_schema=False)
def webhook(
    update: dict = Body(...),
    x_telegram_bot_api_secret_token: str = Header(""),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    # compare bytes: compare_digest refuses non-ASCII strings
    if not config.TELEGRAM_BOT_TOKEN or not hmac.compare_digest(
        x_telegram_bot_api_secret_token.encode(), telegram_bot.webhook_secret().encode()
    ):
        raise HTTPException(status_code=403, detail={"error": "forbidden"})
    if query := update.get("callback_query"):
        _on_button(query, db, redis_client)
    elif message := update.get("message"):
        _on_message(message, db, redis_client)
    return {"ok": True}


def _on_message(message: dict, db: Session, redis_client: redis_lib.Redis) -> None:
    chat, sender = message.get("chat", {}), message.get("from", {})
    if chat.get("type") != "private":
        return
    command = (message.get("text") or "").split(maxsplit=1)[:1]
    if command == ["/id"]:  # how the owner finds the value for ADMIN_TELEGRAM_ID
        _tell(
            redis_client, "sendMessage", chat_id=chat["id"], text=str(sender.get("id"))
        )
    elif not config.MINI_APP_URL:
        return
    elif command == ["/admin"] and is_owner(sender.get("id")):
        url = f"{config.MINI_APP_URL.rstrip('/')}/?panel=1"
        button = {"text": "Admin", "web_app": {"url": url}}
        _tell(
            redis_client, "sendMessage", chat_id=chat["id"], text="Admin panel",
            reply_markup={"inline_keyboard": [[button]]},
        )  # fmt: skip
    else:  # anything else, /admin from a stranger included, gets the ordinary welcome
        if command == ["/start"]:
            activity.record(db, "bot", "start", f"tg:{sender.get('id')}")
        button = {"text": "⚽ EdgeAI", "web_app": {"url": config.MINI_APP_URL}}
        _tell(
            redis_client, "sendMessage", chat_id=chat["id"], parse_mode="HTML",
            text=_text("help" if command == ["/help"] else "start", sender.get("language_code")),
            reply_markup={"inline_keyboard": [[button]]},
        )  # fmt: skip


def _on_button(query: dict, db: Session, redis_client: redis_lib.Redis) -> None:
    def answer(text: str) -> None:
        _tell(
            redis_client,
            "answerCallbackQuery",
            callback_query_id=query["id"],
            text=text,
        )

    if not is_owner(query.get("from", {}).get("id")):
        return answer("Not allowed")
    action, _, raw_id = (query.get("data") or "").partition(":")
    try:
        order_id = uuid.UUID(raw_id)
    except ValueError:
        return answer("Unknown button")
    if action not in ("ok", "no"):
        return answer("Unknown button")
    order = db.execute(
        select(Order).where(Order.id == order_id).with_for_update()
    ).scalar_one_or_none()
    if order is None:
        return answer("Order not found")
    if order.status != "pending":
        db.rollback()
        return answer(f"Already decided: {order.status}")

    price = db.get(PlanPrice, order.plan_price_id)
    payment = db.execute(
        select(Payment).where(Payment.order_id == order.id)
    ).scalar_one()
    amount = format_amount(int(order.amount_minor), order.currency)
    who = _identity(db, order.user_id)
    lang = who.language_code if who else None
    if action == "ok":
        now = datetime.now(timezone.utc)
        order.status, order.paid_at, payment.state = "paid", now, "approved"
        created = grant_subscription(
            db, order.org_id, price.plan, price.days, "purchase", order, now
        )
        until = max(_as_utc(s.ends_at) for s in created).strftime("%d.%m.%Y")
        note = _text("approved", lang, plan=price.plan.capitalize(), until=until)
        verdict = f"✅ Approved, until {until}"
    else:
        order.status, payment.state = "cancelled", "rejected"
        note, verdict = _text("rejected", lang, amount=amount), "❌ Rejected"
    org_id = order.org_id
    db.commit()
    invalidate_plan_cache(redis_client, org_id)
    logger.info("order %s: %s", order_id, verdict)

    answer(verdict)
    if message := query.get("message"):  # drop the buttons, keep the record
        _tell(
            redis_client, "editMessageText", chat_id=message["chat"]["id"],
            message_id=message["message_id"],
            text=f"{message.get('text', amount)}\n\n{verdict}",
        )  # fmt: skip
    if who:
        _tell(redis_client, "sendMessage", chat_id=int(who.provider_subject), text=note)
