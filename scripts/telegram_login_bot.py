"""Set up the website's sign-in bot: webhook, texts and picture. Safe to run again:
railway run --service api venv/bin/python scripts/telegram_login_bot.py <api url> [avatar.jpg]

Refuses to replace a webhook that belongs to something else. Prints no secret.
"""

import json
import sys
from functools import partial
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.core import telegram_bot  # noqa: E402

PATH = "/v1/telegram/login-webhook"
# language ("" = everyone else): about (120 max), description (512 max)
TEXT = {
    "": ("Sign in to the EdgeAI website with a 6-digit code.",
         "Sends the code that signs you in to the EdgeAI website.\n\n"
         "Start on the website: press Sign in. The code lives 4 minutes."),
    "uz": ("EdgeAI saytiga 6 xonali kod bilan kirish.",
           "EdgeAI saytiga kirish kodini yuboradi.\n\n"
           "Saytda “Kirish” tugmasini bosing. Kod 4 daqiqa amal qiladi."),
    "ru": ("Вход на сайт EdgeAI по 6-значному коду.",
           "Присылает код для входа на сайт EdgeAI.\n\n"
           "Начните на сайте: нажмите «Войти». Код действует 4 минуты."),
}  # fmt: skip

if __name__ == "__main__":
    token = config.LOGIN_BOT_TOKEN
    if not token or token == config.TELEGRAM_BOT_TOKEN:
        sys.exit("LOGIN_BOT_TOKEN must be set, and must be a different bot")
    call = partial(telegram_bot.call, token=token)
    url = sys.argv[1].rstrip("/") + PATH
    current = call("getWebhookInfo")["url"]
    if current and not current.endswith(PATH):
        sys.exit(f"This bot already has another webhook: {current}")
    call(
        "setWebhook", url=url, secret_token=telegram_bot.webhook_secret(token),
        allowed_updates=["message", "callback_query"],
    )  # fmt: skip
    for lang, (about, description) in TEXT.items():
        call("setMyShortDescription", short_description=about, language_code=lang)
        call("setMyDescription", description=description, language_code=lang)
    print(f"@{call('getMe')['username']} -> {url}")
    if len(sys.argv) > 2:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/setMyProfilePhoto",
                data={"photo": json.dumps({"type": "static", "photo": "attach://f"})},
                files={"f": Path(sys.argv[2]).read_bytes()}, timeout=30,
            ).json()  # fmt: skip
            print("picture:", "set" if r.get("ok") else r.get("description"))
        except requests.RequestException as exc:  # its text would show the token
            print("picture:", type(exc).__name__)
