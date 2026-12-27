"""The channel: joining before the first use, and the daily post."""

from datetime import datetime, timedelta

import pytest

from src import channel, config
from src.core import telegram_bot
from src.models import Match, Prediction, User
from tests.test_payments import shop  # noqa: F401  (a fixture)
from tests.test_stars import _message, _update
from tests.test_telegram_auth import init_data, telegram  # noqa: F401  (a fixture)

CHANNEL = -100123
NOW = datetime(2026, 12, 27, 7)


@pytest.fixture()
def tg(monkeypatch):
    """Telegram with a public channel that nobody has joined yet."""
    state = {"status": "left", "sent": []}

    def call(method, **p):
        if method == "getChatMember":
            if isinstance(state["status"], Exception):
                raise state["status"]
            return {"status": state["status"]}
        if method in ("getChat", "getMe"):
            return {"username": "edge"}
        state["sent"].append((method, p))

    monkeypatch.setattr(config, "CHANNEL_ID", CHANNEL)
    monkeypatch.setattr(telegram_bot, "call", call)
    channel.link.cache_clear()
    yield state
    channel.link.cache_clear()


def test_a_new_person_must_join_first_and_an_old_one_need_not(
    client, telegram, tg
):  # noqa: F811
    r = telegram(init_data())
    assert r.status_code == 403
    assert r.json()["detail"] == {
        "error": "subscribe_first",
        "url": "https://t.me/edge",
    }
    with client.test_sessionmaker() as s:
        assert s.query(User).count() == 0
    tg["status"] = "member"
    assert telegram(init_data()).status_code == 200
    tg["status"] = "left"  # already has an account: not asked again
    assert telegram(init_data()).status_code == 200


def test_unknown_people_are_strangers_but_a_broken_check_lets_people_in(tg):
    tg["status"] = telegram_bot.TelegramSendError(
        "getChatMember: Bad Request: user not found"
    )
    assert channel.must_join(5) == "https://t.me/edge"
    tg["status"] = telegram_bot.TelegramSendError(
        "getChatMember: Bad Request: chat not found"
    )
    assert channel.must_join(5) is None


def test_start_asks_a_new_person_to_join_and_the_button_checks(
    shop, tg, monkeypatch
):  # noqa: F811
    monkeypatch.setattr(config, "MINI_APP_URL", "https://app")
    _message(shop, sender=77, text="/start")  # has an account
    assert "web_app" in str(tg["sent"][-1])
    _message(shop, sender=88, text="/start")
    assert "https://t.me/edge" in str(tg["sent"][-1]) and "web_app" not in str(
        tg["sent"][-1]
    )

    def tap():
        chat = {"id": 88, "type": "private"}
        _update(shop, callback_query={"id": "q", "from": {"id": 88}, "data": "joined",
                                      "message": {"chat": chat}})  # fmt: skip

    tap()
    assert (
        tg["sent"][-1][0] == "answerCallbackQuery" and tg["sent"][-1][1]["show_alert"]
    )
    tg["status"] = "member"
    tap()
    assert "web_app" in str(tg["sent"][-1])


def test_the_post_has_hits_and_misses_no_open_percentages_and_is_sent_once(client, tg):
    def add(s, i, hours, score=None, outcome=None):
        at = NOW + timedelta(hours=hours)
        s.add(Match(id=f"m{i}", date=at, home_team=f"Home{i}", away_team=f"Away{i}",
                    status="completed" if score else "scheduled",
                    home_score=score and score[0], away_score=score and score[1]))  # fmt: skip
        s.add(Prediction(match_id=f"m{i}", kickoff=at, home_prob=0.62, draw_prob=0.2,
                         away_prob=0.18, result_settled=bool(score),
                         actual_outcome=outcome))  # fmt: skip

    with client.test_sessionmaker() as s:
        add(s, 1, -20, (2, 0), "H")
        add(s, 2, -19, (0, 1), "A")
        add(s, 3, 5)
        add(s, 4, 60)  # not within a day
        add(s, 5, -24 * 30, (1, 0), "H")  # long ago
        s.commit()
        before = [p.updated_at for p in s.query(Prediction)]
        assert channel.post(s, NOW) == 2
        assert channel.post(s, NOW) == 0
        s.expire_all()
        assert [p.updated_at for p in s.query(Prediction)] == before
    results, fixtures = (p["text"] for _, p in tg["sent"])
    assert "2 tadan 1 tasi" in results
    assert (
        "✅ Home1 2–0 Away1 · Home1 62%" in results and "❌ Home2 0–1 Away2" in results
    )
    assert "Home5" not in results
    assert "27.12 17:00 Home3 – Away3" in fixtures
    assert "%" not in fixtures and "Home4" not in fixtures
