"""Point the bot's webhook at the API (once, and again if the API's address or the bot
token changes):  railway run --service api venv/bin/python scripts/telegram_webhook.py <api url>

Refuses to replace a webhook that belongs to something else. Prints no secret.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.telegram_bot import call, webhook_secret  # noqa: E402

PATH = "/v1/telegram/webhook"

if __name__ == "__main__":
    url = sys.argv[1].rstrip("/") + PATH
    current = call("getWebhookInfo")["url"]
    if current and not current.endswith(PATH):
        sys.exit(f"This bot already has another webhook: {current}")
    call(
        "setWebhook", url=url, secret_token=webhook_secret(),
        allowed_updates=["message", "callback_query", "pre_checkout_query"],
    )  # fmt: skip
    print(f"@{call('getMe')['username']} -> {url}")
