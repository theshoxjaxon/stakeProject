"""The public Telegram channel: new people join it before they use the bot, and the daily
job posts there (``python -m src.channel``): every finished prediction, right or wrong, and
the fixtures that have a new one. Percentages of matches still to be played are not posted.

The bot must be an admin of the channel: only then may it post and see who joined.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from sqlalchemy import exists, select
from sqlalchemy.orm import Session, joinedload

from src import config
from src.core import telegram_bot
from src.models import ChannelPost, Match, Prediction
from src.outcomes import normalize_outcome

logger = logging.getLogger(__name__)

TASHKENT = timezone(timedelta(hours=5))
LINES = 40  # per message: Telegram takes 4096 characters
_JOINED = ("creator", "administrator", "member")
_STRANGER = ("user not found", "member not found", "participant_id_invalid")


@lru_cache(maxsize=1)  # a failure raises, so only a real answer is kept
def link() -> str:
    chat = telegram_bot.call("getChat", chat_id=config.CHANNEL_ID)
    if chat.get("username"):
        return f"https://t.me/{chat['username']}"
    return chat.get("invite_link") or telegram_bot.call(
        "exportChatInviteLink", chat_id=config.CHANNEL_ID
    )


def must_join(user_id: int) -> str | None:
    """The channel's link if this person still has to join, else None.

    When Telegram cannot say (the bot is no admin there, or Telegram is down) people are
    let in: a broken check must not lock out every new user."""
    if not config.CHANNEL_ID:
        return None
    try:
        try:
            member = telegram_bot.call(
                "getChatMember", chat_id=config.CHANNEL_ID, user_id=user_id
            )
        except telegram_bot.TelegramSendError as exc:
            if not any(s in str(exc).lower() for s in _STRANGER):
                raise
            member = {"status": "left"}
        joined = member["status"] in _JOINED or bool(member.get("is_member"))
        return None if joined else link()
    except telegram_bot.TelegramSendError as exc:
        logger.error("channel check skipped, is the bot an admin there? %s", exc)
        return None


def _call(p: Prediction) -> tuple[str, str]:
    """The model's pick ("H") and how the post names it ("Arsenal 62%")."""
    probs = {"H": p.home_prob, "D": p.draw_prob, "A": p.away_prob}
    pick = max(probs, key=probs.get)
    name = {"H": p.match.home_team, "D": "durang", "A": p.match.away_team}[pick]
    return pick, f"{name} {probs[pick]:.0%}"


def _unposted(kind: str):
    return ~exists().where(
        ChannelPost.prediction_id == Prediction.id, ChannelPost.kind == kind
    )


def post(session: Session, now: datetime) -> int:
    """Post what is new and remember it. Returns the number of messages sent."""
    query = (
        select(Prediction).join(Match).options(joinedload(Prediction.match))
        .order_by(Prediction.kickoff, Prediction.id)
    )  # fmt: skip
    results = session.scalars(
        query.where(
            Prediction.result_settled.is_(True),
            Prediction.kickoff >= now - timedelta(days=7),
            Match.home_score.isnot(None),
            Match.away_score.isnot(None),
            _unposted("result"),
        )
    ).all()
    fixtures = session.scalars(
        query.where(
            Prediction.kickoff > now,
            Prediction.kickoff <= now + timedelta(days=1),
            _unposted("fixture"),
        )
    ).all()
    parts = [("result", results[i : i + LINES]) for i in range(0, len(results), LINES)]
    parts += [
        ("fixture", fixtures[i : i + LINES]) for i in range(0, len(fixtures), LINES)
    ]
    if not parts:
        return 0
    bot = telegram_bot.call("getMe")["username"]
    button = {"text": "⚽ EdgeAI", "url": f"https://t.me/{bot}"}
    for kind, rows in parts:
        if kind == "result":
            lines, right = [], 0
            for p in rows:
                pick, text = _call(p)
                ok = pick == normalize_outcome(p.actual_outcome)
                right += ok
                m = p.match
                lines.append(
                    f"{'✅' if ok else '❌'} {m.home_team} {m.home_score}–{m.away_score} "
                    f"{m.away_team} · {text}"
                )
            head = f"📊 Natijalar: {len(rows)} tadan {right} tasi toʻgʻri"
        else:
            head = "🔮 Yangi prognozlar tayyor (Toshkent vaqti)"
            lines = [
                f"{p.kickoff.replace(tzinfo=timezone.utc).astimezone(TASHKENT):%d.%m %H:%M} "
                f"{p.match.home_team} – {p.match.away_team}"
                for p in rows
            ]
        telegram_bot.call(
            "sendMessage",
            chat_id=config.CHANNEL_ID,
            text="\n".join([head, "", *lines, "", "Bu ehtimol, kafolat emas. 18+"]),
            reply_markup={"inline_keyboard": [[button]]},
        )
        session.add_all(ChannelPost(prediction_id=p.id, kind=kind) for p in rows)
        session.commit()  # after each message: a later failure must not repeat this one
    return len(parts)


def main() -> int:
    from src.database import get_engine

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not (config.CHANNEL_ID and config.TELEGRAM_BOT_TOKEN):
        logger.warning("channel: skipped, CHANNEL_ID or TELEGRAM_BOT_TOKEN is not set")
        return 0
    try:
        with Session(get_engine(config.DATABASE_URL)) as session:
            sent = post(session, datetime.now(timezone.utc).replace(tzinfo=None))
    except telegram_bot.TelegramSendError as exc:
        logger.error("channel: not posted: %s", exc)
        return 1
    logger.info("channel: %d message(s) posted", sent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
