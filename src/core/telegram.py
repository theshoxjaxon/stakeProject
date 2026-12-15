"""Validation of Telegram Mini App `initData` (the signed payload of a WebApp session).

https://core.telegram.org/bots/webapps#validating-data-received-via-the-mini-app

The client sends the query string Telegram gave the page. It carries `hash`, an HMAC-SHA256
over the other fields, keyed with HMAC-SHA256("WebAppData", bot_token). Anyone who does
not hold the bot token cannot produce a payload that verifies.

There is deliberately no single-use (replay) record: a captured payload is only good for
`MAX_AGE_SECONDS` after Telegram signed it, the client exchanges it once for a token pair
and then lives on /refresh, and the per-Telegram-id rate limit bounds abuse in that window.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from urllib.parse import parse_qsl

MAX_AGE_SECONDS = 3600  # older than this: expired
MAX_FUTURE_SKEW_SECONDS = (
    300  # a clock this far ahead is tolerated, more is forged/broken
)
MAX_INIT_DATA_BYTES = 4096


class TelegramAuthError(Exception):
    """The payload cannot be trusted. `code` is the API error name."""

    code = "invalid_telegram_data"


class TelegramAuthExpired(TelegramAuthError):
    code = "telegram_auth_expired"


@dataclass(frozen=True)
class TelegramUser:
    id: int
    first_name: str | None
    language_code: str | None


def _parse(init_data: str) -> dict[str, str]:
    if not init_data or len(init_data.encode()) > MAX_INIT_DATA_BYTES:
        raise TelegramAuthError("empty or oversized initData")
    try:
        pairs = parse_qsl(init_data, keep_blank_values=True, strict_parsing=True)
    except ValueError as exc:
        raise TelegramAuthError("malformed initData") from exc
    fields = dict(pairs)
    if len(fields) != len(pairs):  # a repeated key: which value is signed is ambiguous
        raise TelegramAuthError("duplicate field in initData")
    return fields


def validate_init_data(init_data: str, bot_token: str, now: float) -> TelegramUser:
    """Return the verified user, or raise TelegramAuthError / TelegramAuthExpired.

    Order matters: the signature is checked first, so nothing inside an unsigned payload
    (including its auth_date) is believed or even reported back.
    """
    fields = _parse(init_data)
    received = fields.pop("hash", "")

    data_check_string = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, data_check_string.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received.lower()):
        raise TelegramAuthError("bad signature")

    try:
        auth_date = int(fields["auth_date"])
    except (KeyError, ValueError) as exc:
        raise TelegramAuthError("missing or invalid auth_date") from exc
    if now - auth_date > MAX_AGE_SECONDS:
        raise TelegramAuthExpired("auth_date is too old")
    if auth_date - now > MAX_FUTURE_SKEW_SECONDS:
        raise TelegramAuthError("auth_date is in the future")

    try:
        user = json.loads(fields["user"])
        user_id = user["id"]
    except (KeyError, TypeError, ValueError) as exc:
        raise TelegramAuthError("missing or invalid user") from exc
    if type(user_id) is not int or user_id <= 0:
        raise TelegramAuthError("invalid user id")

    def _text(key: str, limit: int) -> str | None:
        value = user.get(key)
        return value[:limit] if isinstance(value, str) and value else None

    # Only these are kept; username, last name, photo, ... are dropped on purpose.
    return TelegramUser(
        id=user_id,
        first_name=_text("first_name", 64),
        language_code=_text("language_code", 16),
    )
