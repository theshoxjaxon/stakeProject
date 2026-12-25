"""Calls to the Telegram Bot API. The token is part of every URL, so exceptions from
`requests` (which quote the URL) are never logged or re-raised as they are."""

from __future__ import annotations

import hashlib
import hmac

import requests

from src import config


class TelegramSendError(Exception):
    """Telegram did not accept the call. The message is safe to log."""


def call(method: str, **params):
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/{method}",
            json=params, timeout=10,
        )  # fmt: skip
        body = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise TelegramSendError(f"{method}: {type(exc).__name__}") from None
    if not body.get("ok"):
        raise TelegramSendError(f"{method}: {body.get('description')}")
    return body["result"]


def webhook_secret() -> str:
    """What Telegram must send back with every update; derived, so nothing else to store."""
    key = config.TELEGRAM_BOT_TOKEN.encode()
    return hmac.new(key, b"edgeai-webhook", hashlib.sha256).hexdigest()
