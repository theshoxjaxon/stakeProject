"""Website sign-in: attempt -> bot -> 6-digit code -> session. Telegram itself is faked."""

from __future__ import annotations

import re

import pytest

from src import config
from src.api.routers import telegram_login
from src.core import telegram_bot
from src.models import Identity, User

TOKEN = "222:login-TEST"
CHROME = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/140.0 Safari/537.36 <b>"
JPEG = b"\xff\xd8\xff" + b"x" * 10
ANN = {"id": 77, "first_name": "Ann", "last_name": "Lee", "username": "annlee",
       "language_code": "en"}  # fmt: skip


@pytest.fixture()
def bot(client, monkeypatch):
    monkeypatch.setattr(config, "LOGIN_BOT_TOKEN", TOKEN)
    monkeypatch.setattr(config, "LOGIN_IP_RATE_LIMIT", 1000)
    telegram_login._bot_username.cache_clear()
    sent = []

    def call(method, *, token=None, **params):
        assert token == TOKEN  # never the main bot
        if method == "getMe":
            return {"username": "edge_login_bot"}
        if method == "sendMessage":
            sent.append(params)

    monkeypatch.setattr(telegram_bot, "call", call)
    monkeypatch.setattr(telegram_bot, "profile_photo", lambda *_: JPEG)

    class Bot:
        messages = sent

        def start(self):
            r = client.post("/v1/auth/telegram/start", headers={"User-Agent": CHROME})
            assert r.status_code == 200
            assert r.json()["bot_url"].endswith("?start=" + r.json()["attempt"])
            return r.json()["attempt"]

        def send(self, sender=ANN, chat="private", secret=None, **message):
            return client.post(
                "/v1/telegram/login-webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token":
                         secret or telegram_bot.webhook_secret(TOKEN)},
                json={"message": {"chat": {"id": sender["id"], "type": chat},
                                  "from": sender, **message}},
            )  # fmt: skip

        def press(self, action, attempt, sender=ANN):
            return client.post(
                "/v1/telegram/login-webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": telegram_bot.webhook_secret(TOKEN)},
                json={"callback_query": {
                    "id": "q", "from": sender, "data": f"{action}:{attempt}",
                    "message": {"message_id": 5, "chat": {"id": sender["id"], "type": "private"}}}},
            )  # fmt: skip

        def status(self, attempt):
            return client.post(
                "/v1/auth/telegram/status", json={"attempt": attempt}
            ).json()

        def code(self, attempt, sender=ANN, phone="998 90 123-45-67"):
            self.send(sender, text=f"/start {attempt}")
            self.press("yes", attempt, sender)
            if "keyboard" in sent[-1]["reply_markup"]:
                self.send(sender, contact={"user_id": sender["id"], "phone_number": phone})
            return re.search(r"<code>(\d{6})</code>", sent[-1]["text"])[1]

        def verify(self, attempt, code):
            return client.post(
                "/v1/auth/telegram/verify", json={"attempt": attempt, "code": code}
            )

    yield Bot()
    telegram_login._bot_username.cache_clear()


def wrong(code):
    return f"{(int(code) + 1) % 10**6:06d}"


def error(r):
    return r.status_code, r.json()["detail"]["error"]


def test_a_code_creates_the_account_with_the_telegram_profile(client, bot):
    attempt = bot.start()
    r = bot.verify(attempt, bot.code(attempt))
    assert r.status_code == 200
    me = client.get(
        "/v1/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"}
    ).json()
    assert (me["name"], me["username"], me["phone"]) == ("Ann Lee", "annlee", "+998901234567")
    assert me["photo"].startswith("data:image/jpeg;base64,") and me["email"] is None

    # the second time: same account, and the number is not asked for again
    attempt = bot.start()
    client.fake_redis.delete("tgphone:77")
    bot.send(text=f"/start {attempt}")
    bot.press("yes", attempt)
    assert "<code>" in bot.messages[-1]["text"]
    assert bot.verify(attempt, bot.code(attempt)).status_code == 200
    with client.test_sessionmaker() as db:
        assert db.query(User).count() == db.query(Identity).count() == 1


def test_a_wrong_code_makes_no_account_and_three_tries_lock_the_attempt(client, bot):
    attempt = bot.start()
    code = bot.code(attempt)
    for left in (2, 1):
        r = bot.verify(attempt, wrong(code))
        assert error(r) == (401, "code_wrong") and r.json()["detail"]["tries_left"] == left
        if left == 2:
            code = bot.code(attempt)  # a new code does not give the tries back
    assert error(bot.verify(attempt, wrong(code))) == (401, "code_locked")
    assert error(bot.verify(attempt, code)) == (401, "code_expired")  # the right one, too late
    assert bot.status(attempt)["state"] == "gone"
    with client.test_sessionmaker() as db:
        assert db.query(User).count() == 0


def test_the_bot_says_who_is_asking_and_no_code_comes_before_yes(client, bot):
    attempt = bot.start()
    bot.send({**ANN, "first_name": "<i>Ann"}, text=f"/start {attempt}")
    question = bot.messages[-1]["text"]
    assert "Hi &lt;i&gt;Ann" in question and "Chrome · macOS\n" in question
    assert not client.fake_redis.keys("tgcode:*")
    assert bot.status(attempt) == {"state": "waiting", "seconds_left": 0}
    code = bot.code(attempt)
    status = bot.status(attempt)
    assert status["state"] == "sent" and 235 <= status["seconds_left"] <= 240
    assert bot.verify(attempt, code).status_code == 200


def test_not_me_blocks_the_sign_in_for_good(bot):
    attempt = bot.start()
    code = bot.code(attempt)
    bot.press("no", attempt)
    assert bot.status(attempt)["state"] == "blocked"
    assert error(bot.verify(attempt, code)) == (401, "code_expired")
    for again in ("yes", "new"):
        bot.press(again, attempt)
        assert "Start on the EdgeAI website" in bot.messages[-1]["text"]


def test_cancel_ends_the_sign_in(bot):
    attempt = bot.start()
    bot.send(text=f"/start {attempt}")
    bot.press("yes", attempt)
    bot.send(text="Cancel")
    assert bot.status(attempt)["state"] == "gone"


def test_new_code_replaces_the_old_one(bot):
    attempt = bot.start()
    old = bot.code(attempt)
    bot.press("new", attempt)
    new = re.search(r"<code>(\d{6})</code>", bot.messages[-1]["text"])[1]
    assert old == new or error(bot.verify(attempt, old)) == (401, "code_wrong")
    assert bot.verify(attempt, new).status_code == 200


def test_a_code_lives_four_minutes_and_works_once(client, bot):
    attempt = bot.start()
    code = bot.code(attempt)
    assert 235 <= client.fake_redis.ttl(f"tgcode:{attempt}") <= 240
    client.fake_redis.delete(f"tgcode:{attempt}")  # what the clock does
    assert error(bot.verify(attempt, code)) == (401, "code_expired")

    attempt = bot.start()
    code = bot.code(attempt)
    assert bot.verify(attempt, code).status_code == 200
    assert error(bot.verify(attempt, code)) == (401, "code_expired")


def test_a_code_is_useless_in_another_browser(bot):
    mine, theirs = bot.start(), bot.start()
    assert error(bot.verify(theirs, bot.code(mine))) == (401, "code_expired")


@pytest.mark.parametrize("contact", [
    {"user_id": 78, "phone_number": "998901111111"},  # someone else's card
    {"phone_number": "998901111111"},  # a number typed in by hand
])  # fmt: skip
def test_only_your_own_number_is_accepted(client, bot, contact):
    attempt = bot.start()
    bot.send(text=f"/start {attempt}")
    bot.press("yes", attempt)
    bot.send(contact=contact)
    assert "not your own" in bot.messages[-1]["text"]
    assert not client.fake_redis.keys("tgcode:*")


def test_no_code_without_an_attempt_from_the_website(client, bot):
    for text in ("/start", "/start made-up", "hello"):
        bot.send(text=text)
        assert "Start on the EdgeAI website" in bot.messages[-1]["text"]
    bot.send(contact={"user_id": 77, "phone_number": "998901111111"})
    assert not client.fake_redis.keys("tgcode:*")


def test_codes_per_person_are_limited(bot):
    attempt = bot.start()
    for _ in range(5):
        bot.code(attempt)
    contact = {"user_id": 77, "phone_number": "998901234567"}
    assert bot.send(contact=contact).status_code == 200  # an error would be redelivered
    assert "Too many" in bot.messages[-1]["text"]


def test_forged_updates_and_groups_are_ignored(bot):
    text = f"/start {bot.start()}"
    assert bot.send(text=text, secret="x").status_code == 403
    assert bot.send(text=text, secret=telegram_bot.webhook_secret("1:main")).status_code == 403
    bot.send(text=text, chat="group")
    assert bot.messages == []


def test_a_blocked_account_stays_out(client, bot):
    attempt = bot.start()
    bot.verify(attempt, bot.code(attempt))
    with client.test_sessionmaker() as db:
        db.query(User).one().is_active = False
        db.commit()
    attempt = bot.start()
    assert error(bot.verify(attempt, bot.code(attempt))) == (401, "invalid_credentials")


def test_email_sign_up_is_closed(client, monkeypatch):
    monkeypatch.setattr(config, "EMAIL_SIGNUP", False)
    r = client.post("/v1/auth/register", json={
        "org_name": "x", "email": "random@example.com", "password": "long-enough-1"})  # fmt: skip
    assert error(r) == (403, "telegram_only")
