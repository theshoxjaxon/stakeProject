"""Calls to the Telegram Bot API. The token is part of every URL, so exceptions from
`requests` (which quote the URL) are never logged or re-raised as they are."""

from __future__ import annotations

import hashlib
import hmac

import requests

from src import config


class TelegramSendError(Exception):
    """Telegram did not accept the call. The message is safe to log."""


MAX_PHOTO_BYTES = 64 * 1024


def call(method: str, *, token: str | None = None, **params):
    """`token`: which bot; the main one when not given."""
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token or config.TELEGRAM_BOT_TOKEN}/{method}",
            json=params, timeout=10,
        )  # fmt: skip
        body = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise TelegramSendError(f"{method}: {type(exc).__name__}") from None
    if not body.get("ok"):
        raise TelegramSendError(f"{method}: {body.get('description')}")
    return body["result"]


def profile_photo(user_id: int, token: str) -> bytes | None:
    """The smallest version of a person's current photo. None if hidden, missing or failed:
    a picture never blocks a sign-in."""
    try:
        photos = call("getUserProfilePhotos", token=token, user_id=user_id, limit=1)
        if not photos["photos"]:
            return None
        smallest = min(photos["photos"][0], key=lambda size: size["width"])
        path = call("getFile", token=token, file_id=smallest["file_id"])["file_path"]
        r = requests.get(
            f"https://api.telegram.org/file/bot{token}/{path}", timeout=10
        )
        ok = r.ok and r.content[:3] == b"\xff\xd8\xff" and len(r.content) <= MAX_PHOTO_BYTES
        return r.content if ok else None
    except (TelegramSendError, requests.RequestException, KeyError):
        return None


def webhook_secret(token: str | None = None) -> str:
    """What Telegram must send back with every update; derived, so nothing else to store."""
    key = (token or config.TELEGRAM_BOT_TOKEN).encode()
    return hmac.new(key, b"edgeai-webhook", hashlib.sha256).hexdigest()
