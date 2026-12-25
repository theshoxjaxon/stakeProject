"""The bot's public profile: texts, commands, menu button and picture. Safe to run again:
railway run --service api venv/bin/python scripts/telegram_profile.py [avatar.jpg]"""

import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.core.telegram_bot import call  # noqa: E402

NAME = "EdgeAI"
# language ("" = everyone else): about (120 max), description (512 max), /start, /help
TEXT = {
    "": (
        "Football match probabilities: home win, draw, away win. An open track record. 18+",
        "EdgeAI shows how likely each football result is: home win, draw or away win.\n\n"
        "• Today's and upcoming matches\n• Every past call, right or wrong\n"
        "• Make your own picks and collect points\n\n"
        "Probabilities, not promises. 18+\n\nTap Start.",
        "Open EdgeAI", "How it works",
    ),
    "uz": (
        "Futbol oʻyinlari ehtimollari: gʻalaba, durang, magʻlubiyat. Natijalar ochiq. 18+",
        "EdgeAI har bir futbol oʻyini natijasi ehtimolini koʻrsatadi: mezbon gʻalabasi, "
        "durang yoki mehmon gʻalabasi.\n\n• Bugungi va yaqin oʻyinlar\n"
        "• Oʻtgan barcha prognozlar: toʻgʻrisi ham, xatosi ham\n"
        "• Oʻz prognozingizni bering va ochko yigʻing\n\n"
        "Bu ehtimol, kafolat emas. 18+\n\nBoshlash tugmasini bosing.",
        "EdgeAI ni ochish", "Qanday ishlaydi",
    ),
    "ru": (
        "Вероятности футбольных матчей: победа, ничья, поражение. Открытая статистика. 18+",
        "EdgeAI показывает вероятность каждого исхода матча: победа хозяев, ничья или "
        "победа гостей.\n\n• Матчи на сегодня и ближайшие дни\n"
        "• Все прошлые прогнозы: и верные, и ошибочные\n"
        "• Делайте свои прогнозы и набирайте очки\n\n"
        "Это вероятности, а не гарантии. 18+\n\nНажмите «Старт».",
        "Открыть EdgeAI", "Как это работает",
    ),
}  # fmt: skip

if __name__ == "__main__":
    call("setMyName", name=NAME)
    for lang, (about, description, start, help_) in TEXT.items():
        call("setMyShortDescription", short_description=about, language_code=lang)
        call("setMyDescription", description=description, language_code=lang)
        call(
            "setMyCommands", language_code=lang,
            commands=[{"command": "start", "description": start},
                      {"command": "help", "description": help_}],
        )  # fmt: skip
    call(
        "setChatMenuButton",
        menu_button={"type": "web_app", "text": "EdgeAI", "web_app": {"url": config.MINI_APP_URL}},
    )  # fmt: skip
    print("texts, commands and menu button: set")
    if len(sys.argv) > 1:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/setMyProfilePhoto",
                data={"photo": json.dumps({"type": "static", "photo": "attach://f"})},
                files={"f": Path(sys.argv[1]).read_bytes()}, timeout=30,
            ).json()  # fmt: skip
            print("picture:", "set" if r.get("ok") else r.get("description"))
        except requests.RequestException as exc:  # its text would show the token
            print("picture:", type(exc).__name__)
