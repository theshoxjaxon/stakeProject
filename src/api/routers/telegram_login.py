"""Website sign-in through a separate Telegram bot. Mounted at /v1 by src/api/__init__.py.

1. POST /v1/auth/telegram/start     the website gets a one-time attempt and a link to the bot
2. POST /v1/telegram/login-webhook  the person opens the link, says "yes, it's me", shares
                                    their own number (once) and gets a 6-digit code
3. POST /v1/auth/telegram/status    the page asks whether the code is out, for its countdown
4. POST /v1/auth/telegram/verify    attempt + code -> a session, and an account the first time

A code opens only the attempt it was made for, so guessing across everybody's codes is
impossible. It lives 4 minutes and works once; 3 wrong tries end the whole attempt.
"""

from __future__ import annotations

import hmac
import html
import json
import logging
import re
import secrets
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import redis as redis_lib
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import activity, config
from src.api import health
from src.api.deps import client_ip, get_db, get_redis, login_ip_ceiling, rate_limit
from src.api.routers.auth import TokenPair, sign_in_telegram
from src.core import telegram_bot
from src.core.telegram import TelegramUser
from src.models import Identity

logger = logging.getLogger(__name__)
router = APIRouter()

CODE_SECONDS = 4 * 60
ATTEMPT_SECONDS = 10 * 60  # time to open the bot and share the number
MAX_TRIES = 3
BLOCKED = "blocked"  # stored in place of the attempt when the person says "not me"
MAX_CODES = 5  # per Telegram account per ATTEMPT_SECONDS

_TEXT = {
    "confirm": {
        "uz": "<b>Salom, {name}.</b> Kimdir EdgeAI saytiga kirmoqda:\n\n{agent}\nBugun, {time}\n\nBu sizmisiz?",
        "ru": "<b>Здравствуйте, {name}.</b> Кто-то входит на сайт EdgeAI:\n\n{agent}\nСегодня, {time}\n\nЭто вы?",
        "en": "<b>Hi {name}.</b> Someone is signing in to EdgeAI:\n\n{agent}\nToday, {time}\n\nWas this you?",
    },
    "yes": {"uz": "✅ Ha, bu men", "ru": "✅ Да, это я", "en": "✅ Yes, it's me"},
    "no": {"uz": "🚫 Yoʻq, bloklash", "ru": "🚫 Нет, заблокировать", "en": "🚫 No, block it"},
    "blocked": {
        "uz": "Bu kirish bloklandi. Hech kim hisobingizga kira olmadi.",
        "ru": "Этот вход заблокирован. В ваш аккаунт никто не вошёл.",
        "en": "This sign-in is blocked. Nobody got into your account.",
    },
    "share": {
        "uz": "EdgeAI hisobingiz uchun Telegramdan quyidagilar olinadi:\n\n· Ism va username\n· Profil rasmi\n· Telegram ID\n· Telefon raqami (keyingi qadam)\n\nPastdagi <b>Raqamimni yuborish</b> tugmasini bosing. Uni boshqa foydalanuvchilarga koʻrsatmaymiz.",
        "ru": "Для аккаунта EdgeAI мы возьмём из Telegram:\n\n· Имя и username\n· Фото профиля\n· Telegram ID\n· Номер телефона (следующий шаг)\n\nНажмите <b>Отправить мой номер</b> ниже. Другим пользователям мы его не показываем.",
        "en": "Your EdgeAI account will use these from Telegram:\n\n· Name and @username\n· Profile photo\n· Telegram user id\n· Phone number (next step)\n\nTap <b>Share my phone number</b> below. We never show it to other users.",
    },
    "button": {
        "uz": "📱 Raqamimni yuborish",
        "ru": "📱 Отправить мой номер",
        "en": "📱 Share my phone number",
    },
    "cancel": {"uz": "Bekor qilish", "ru": "Отмена", "en": "Cancel"},
    "cancelled": {
        "uz": "Bekor qilindi. Hisob ochilmadi.",
        "ru": "Отменено. Аккаунт не создан.",
        "en": "Cancelled. No account was created.",
    },
    "phone_ok": {
        "uz": "✅ Raqam tasdiqlandi. U Telegram hisobingizga mos.",
        "ru": "✅ Номер подтверждён. Он совпадает с вашим аккаунтом Telegram.",
        "en": "✅ Phone confirmed. It matches your Telegram account.",
    },
    "code": {
        "uz": "EdgeAI kodingiz:\n\n<code>{code}</code>\n\n· 4 daqiqa amal qiladi\n· Bir marta, faqat soʻragan brauzerda ishlaydi\n· 3 marta xato kiritilsa, kirish yopiladi\n\n⚠️ Kodni hech kimga yubormang. EdgeAI uni hech qachon soʻramaydi.",
        "ru": "Ваш код EdgeAI:\n\n<code>{code}</code>\n\n· Действует 4 минуты\n· Один раз и только в том браузере, где начат вход\n· После 3 ошибок вход блокируется\n\n⚠️ Никому не отправляйте этот код. EdgeAI никогда его не спросит.",
        "en": "Your EdgeAI code:\n\n<code>{code}</code>\n\n· Valid for 4 minutes\n· Works once, only in the browser that asked\n· 3 wrong tries locks this sign-in\n\n⚠️ Never send this code to anyone. EdgeAI will never ask you for it.",
    },
    "copy": {"uz": "Nusxa olish", "ru": "Скопировать", "en": "Copy code"},
    "new": {"uz": "Yangi kod", "ru": "Новый код", "en": "New code"},
    "not_yours": {
        "uz": "Bu sizning raqamingiz emas. Pastdagi tugmani bosing.",
        "ru": "Это не ваш номер. Нажмите кнопку ниже.",
        "en": "That is not your own number. Use the button below.",
    },
    "no_attempt": {
        "uz": "Kirishni EdgeAI saytidan boshlang: “Telegram orqali davom etish” tugmasini bosing.",
        "ru": "Начните вход на сайте EdgeAI: нажмите «Продолжить через Telegram».",
        "en": "Start on the EdgeAI website: press “Continue with Telegram” there.",
    },
    "wait": {
        "uz": "Juda koʻp urinish. 10 daqiqadan keyin qayta urinib koʻring.",
        "ru": "Слишком много попыток. Попробуйте через 10 минут.",
        "en": "Too many attempts. Try again in 10 minutes.",
    },
}

_BROWSERS = (
    ("Edg", "Edge"), ("OPR/", "Opera"), ("YaBrowser", "Yandex Browser"),
    ("SamsungBrowser", "Samsung Internet"), ("Firefox", "Firefox"), ("FxiOS", "Firefox"),
    ("CriOS", "Chrome"), ("Chrome", "Chrome"), ("Safari", "Safari"),
)  # fmt: skip
_SYSTEMS = (
    ("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
    ("Windows", "Windows"), ("Mac OS X", "macOS"), ("Linux", "Linux"),
)  # fmt: skip


def _device(user_agent: str) -> str:
    """ "Chrome · macOS". A hint for the person, never a check: a browser can claim anything.
    Only names from the lists above come out, so nothing of the header reaches the chat."""
    found = (
        next((name for mark, name in names if mark in user_agent), None)
        for names in (_BROWSERS, _SYSTEMS)
    )
    return " · ".join(filter(None, found)) or "?"


@lru_cache(maxsize=1)  # a failure raises, so only a real answer is kept
def _bot_username() -> str:
    return telegram_bot.call("getMe", token=config.LOGIN_BOT_TOKEN)["username"]


class StartResponse(BaseModel):
    attempt: str
    bot: str
    bot_url: str


@router.post(
    "/auth/telegram/start",
    response_model=StartResponse,
    dependencies=[Depends(login_ip_ceiling)],
)
def start(
    request: Request, redis_client: redis_lib.Redis = Depends(get_redis)
) -> StartResponse:
    if not config.LOGIN_BOT_TOKEN:
        raise HTTPException(
            status_code=503, detail={"error": "telegram_login_not_configured"}
        )
    try:
        username = _bot_username()
    except telegram_bot.TelegramSendError as exc:
        logger.error("login bot: %s", exc)
        raise HTTPException(status_code=502, detail={"error": "telegram_unreachable"})
    attempt = secrets.token_urlsafe(24)
    asked = {
        "agent": _device(request.headers.get("user-agent", "")),
        "time": datetime.now(timezone.utc).astimezone(activity.LOCAL).strftime("%H:%M"),
    }
    redis_client.set(f"tglogin:{attempt}", json.dumps(asked), ex=ATTEMPT_SECONDS)
    return StartResponse(
        attempt=attempt,
        bot=username,
        bot_url=f"https://t.me/{username}?start={attempt}",
    )


class Attempt(BaseModel):
    attempt: str = Field(..., pattern=r"^[A-Za-z0-9_-]{32}$")


class StatusResponse(BaseModel):
    state: Literal["waiting", "sent", "blocked", "gone"]
    seconds_left: int = 0  # of the code


@router.post("/auth/telegram/status", response_model=StatusResponse)
def attempt_status(
    body: Attempt,
    request: Request,
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> StatusResponse:
    rate_limit(
        redis_client, "tgstatus", client_ip(request),
        config.WEB_RATE_LIMIT, config.WEB_RATE_WINDOW_SECONDS,
    )  # fmt: skip
    left = redis_client.ttl(f"tgcode:{body.attempt}")
    if left > 0:
        return StatusResponse(state="sent", seconds_left=left)
    asked = redis_client.get(f"tglogin:{body.attempt}")
    if asked is None:
        return StatusResponse(state="gone")
    return StatusResponse(state="blocked" if asked == BLOCKED else "waiting")


class VerifyRequest(Attempt):
    code: str = Field(..., pattern=r"^[0-9]{6}$")


@router.post(
    "/auth/telegram/verify",
    response_model=TokenPair,
    dependencies=[Depends(login_ip_ceiling)],
)
def verify(
    body: VerifyRequest,
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> TokenPair:
    key, tries = f"tgcode:{body.attempt}", f"tgtries:{body.attempt}"
    raw = redis_client.get(key)
    if raw is None:
        raise HTTPException(status_code=401, detail={"error": "code_expired"})
    # Counted before comparing, so parallel guesses cannot slip through; and per attempt,
    # not per code, so asking for a new code buys no extra guesses.
    tried = redis_client.incr(tries)
    redis_client.expire(tries, ATTEMPT_SECONDS + CODE_SECONDS)
    person = json.loads(raw)
    right = hmac.compare_digest(person.pop("code"), body.code)
    if tried > MAX_TRIES or (not right and tried == MAX_TRIES):
        redis_client.delete(key, f"tglogin:{body.attempt}")
        raise HTTPException(status_code=401, detail={"error": "code_locked"})
    if not right:
        raise HTTPException(
            status_code=401,
            detail={"error": "code_wrong", "tries_left": MAX_TRIES - tried},
        )
    if not redis_client.delete(key):  # another request used it a moment ago
        raise HTTPException(status_code=401, detail={"error": "code_expired"})
    redis_client.delete(f"tglogin:{body.attempt}")

    tg = TelegramUser(person.pop("id"), person.pop("first_name"), person.pop("lang"))
    person["photo"] = telegram_bot.profile_photo(tg.id, config.LOGIN_BOT_TOKEN)
    return sign_in_telegram(db, tg, person)


@router.post("/telegram/login-webhook", include_in_schema=False)
def webhook(
    update: dict = Body(...),
    x_telegram_bot_api_secret_token: str = Header(""),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    token = config.LOGIN_BOT_TOKEN
    if not token or not hmac.compare_digest(
        x_telegram_bot_api_secret_token.encode(),
        telegram_bot.webhook_secret(token).encode(),
    ):
        raise HTTPException(status_code=403, detail={"error": "forbidden"})
    query = update.get("callback_query") or {}
    message = query.get("message") or update.get("message") or {}
    sender = query.get("from") or message.get("from")
    if message.get("chat", {}).get("type") == "private" and sender:
        chat = _Chat(message["chat"]["id"], sender, redis_client)
        if query:
            _on_button(chat, query, db)
        else:
            _on_message(chat, message, db)
    return {"ok": True}


class _Chat:
    """One person talking to the login bot, in their language."""

    def __init__(self, chat_id: int, sender: dict, redis_client: redis_lib.Redis):
        self.id, self.sender, self.redis = chat_id, sender, redis_client
        self.lang = (sender.get("language_code") or "")[:2]
        self.waiting = f"tgwait:{sender['id']}"  # the attempt this person said yes to

    def text(self, key: str, **values: str) -> str:
        return _TEXT[key].get(self.lang, _TEXT[key]["en"]).format(**values)

    def call(self, method: str, **params) -> None:
        try:
            telegram_bot.call(method, token=config.LOGIN_BOT_TOKEN, **params)
        except telegram_bot.TelegramSendError as exc:
            logger.warning("login bot: %s", exc)
            health.bump(self.redis, "bot_error")

    def say(self, body: str, markup: dict | None = None) -> None:
        self.call(
            "sendMessage", chat_id=self.id, text=body, parse_mode="HTML",
            reply_markup=markup or {"remove_keyboard": True},
        )  # fmt: skip

    def ask_number(self, key: str) -> None:
        share = {"text": self.text("button"), "request_contact": True}
        self.say(
            self.text(key),
            {"keyboard": [[share], [{"text": self.text("cancel")}]], "resize_keyboard": True},
        )  # fmt: skip

    def attempt(self, name: str | None) -> dict | None:
        """The live attempt called `name`: which browser asked, and when."""
        raw = self.redis.get(f"tglogin:{name}") if name else None
        return json.loads(raw) if raw and raw != BLOCKED else None


def _on_message(chat: _Chat, message: dict, db: Session) -> None:
    body = message.get("text") or ""
    command, _, payload = body.partition(" ")
    if command == "/start" and payload:
        attempt = payload.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{32}", attempt) or not (
            asked := chat.attempt(attempt)
        ):
            return chat.say(chat.text("no_attempt"))
        name = html.escape(chat.sender.get("first_name") or "")
        buttons = [
            {"text": chat.text(key), "callback_data": f"{key}:{attempt}"}
            for key in ("yes", "no")
        ]
        return chat.say(
            chat.text("confirm", name=name, **asked), {"inline_keyboard": [buttons]}
        )

    attempt = chat.redis.get(chat.waiting)
    if not chat.attempt(attempt):
        return chat.say(chat.text("no_attempt"))
    if body in _TEXT["cancel"].values():
        chat.redis.delete(chat.waiting, f"tglogin:{attempt}", f"tgcode:{attempt}")
        return chat.say(chat.text("cancelled"))
    contact = message.get("contact")
    if not contact:
        return _next_step(chat, attempt, db)
    # A contact card of somebody else carries another user_id, or none.
    digits = "".join(c for c in str(contact.get("phone_number")) if c.isdigit())
    if contact.get("user_id") != chat.sender["id"] or not digits:
        return chat.ask_number("not_yours")
    phone = f"+{digits[:15]}"
    chat.redis.set(f"tgphone:{chat.sender['id']}", phone, ex=ATTEMPT_SECONDS)
    chat.say(chat.text("phone_ok"))  # also takes the share button away
    _send_code(chat, attempt, phone)


def _on_button(chat: _Chat, query: dict, db: Session) -> None:
    chat.call("answerCallbackQuery", callback_query_id=query["id"])
    action, _, attempt = (query.get("data") or "").partition(":")
    if action in ("yes", "no"):  # decided once: the question loses its buttons
        chat.call(
            "editMessageReplyMarkup", chat_id=chat.id,
            message_id=query["message"]["message_id"],
        )  # fmt: skip
    if not chat.attempt(attempt):
        return chat.say(chat.text("no_attempt"))
    if action == "no":
        chat.redis.set(f"tglogin:{attempt}", BLOCKED, ex=ATTEMPT_SECONDS)
        chat.redis.delete(f"tgcode:{attempt}")
        chat.say(chat.text("blocked"))
    elif action == "yes":
        chat.redis.set(chat.waiting, attempt, ex=ATTEMPT_SECONDS)
        _next_step(chat, attempt, db)
    elif action == "new" and chat.redis.get(chat.waiting) == attempt:
        _next_step(chat, attempt, db)


def _next_step(chat: _Chat, attempt: str, db: Session) -> None:
    """The code, or first the phone number if we do not have it."""
    phone = chat.redis.get(f"tgphone:{chat.sender['id']}") or db.scalar(
        select(Identity.phone).where(
            Identity.provider == "telegram",
            Identity.provider_subject == str(chat.sender["id"]),
        )
    )
    if phone:
        _send_code(chat, attempt, phone)
    else:
        chat.ask_number("share")


def _send_code(chat: _Chat, attempt: str, phone: str) -> None:
    sender = chat.sender
    try:
        rate_limit(chat.redis, "tgsend", str(sender["id"]), MAX_CODES, ATTEMPT_SECONDS)
    except HTTPException:  # raising would only make Telegram deliver this again
        return chat.say(chat.text("wait"))
    code = f"{secrets.randbelow(10**6):06d}"
    person = {
        "code": code,
        "id": sender["id"],
        "first_name": (sender.get("first_name") or "")[:64] or None,
        "last_name": (sender.get("last_name") or "")[:64] or None,
        "username": (sender.get("username") or "")[:32] or None,
        "lang": (sender.get("language_code") or "")[:16] or None,
        "phone": phone,
    }
    chat.redis.set(f"tgcode:{attempt}", json.dumps(person), ex=CODE_SECONDS)
    buttons = [
        {"text": chat.text("copy"), "copy_text": {"text": code}},
        {"text": chat.text("new"), "callback_data": f"new:{attempt}"},
    ]
    chat.say(chat.text("code", code=code), {"inline_keyboard": [buttons]})
