"""The owner's panel: who can reach it, and that its numbers match what happened."""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src import config
from src.core import telegram_bot
from src.models import Identity, Order, Payment, PlanPrice, Subscription, User

OWNER = 4242
CODE = {"phone": "+998 (90) 123-45-67", "password": "not-the-real-one"}


@pytest.fixture()
def panel(client, auth_headers, monkeypatch):
    """The owner and one Telegram customer, both signed in; Telegram is a recorder."""
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "1:t")
    monkeypatch.setattr(config, "ADMIN_TELEGRAM_ID", OWNER)
    monkeypatch.setattr(config, "ADMIN_PHONE", "998901234567")
    monkeypatch.setattr(config, "ADMIN_PASSWORD", CODE["password"])
    monkeypatch.setattr(config, "MINI_APP_URL", "https://app.test")
    client.sent = []

    def call(method, **p):
        client.sent.append((method, p))
        return {"url": "x", "pending_update_count": 0}

    monkeypatch.setattr(telegram_bot, "call", call)
    client.owner, client.customer = auth_headers("owner"), auth_headers("free")
    with client.test_sessionmaker() as s:
        ids = [
            uuid.UUID(client.get("/v1/auth/me", headers=h).json()["user_id"])
            for h in (client.owner, client.customer)
        ]
        for user_id, tg, name in zip(ids, (OWNER, 77), ("Boss", "Ali_100%")):
            s.add(
                Identity(user_id=user_id, provider="telegram", first_name=name,
                         provider_subject=str(tg), language_code="uz")
            )  # fmt: skip
        s.commit()
    client.customer_id = ids[1]
    return client


def _login(panel, headers=None, **change):
    return panel.post(
        "/v1/panel/login", json=CODE | change, headers=headers or panel.owner
    )


def _open(panel):
    token = _login(panel).json()["token"]
    return panel.owner | {"X-Panel-Session": token}


def test_it_does_not_exist_for_anyone_but_the_owner(panel):
    session = _open(panel)["X-Panel-Session"]
    # the right code and even a stolen session are worth nothing on another account
    assert _login(panel, panel.customer).status_code == 404
    stolen = panel.customer | {"X-Panel-Session": session}
    for path in ("", "/overview", "/users", "/health", f"/users/{panel.customer_id}"):
        assert panel.get(f"/v1/panel{path}", headers=stolen).status_code == 404
    grant = f"/v1/panel/users/{panel.customer_id}/grant"
    body = {"plan": "max", "days": 365}
    assert panel.post(grant, json=body, headers=stolen).status_code == 404


def test_no_owner_configured_means_no_panel(panel, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TELEGRAM_ID", 0)
    assert panel.get("/v1/panel", headers=panel.owner).status_code == 404


def test_the_owner_still_needs_number_and_password(panel, monkeypatch):
    assert panel.get("/v1/panel", headers=panel.owner).status_code == 204
    assert panel.get("/v1/panel/users", headers=panel.owner).status_code == 403
    forged = panel.owner | {"X-Panel-Session": "guess"}
    assert panel.get("/v1/panel/users", headers=forged).status_code == 403
    assert _login(panel, phone="901234567").status_code == 200  # without +998
    assert _login(panel, phone="901234568").status_code == 403
    assert _login(panel, phone="").status_code == 403
    assert [_login(panel, password="x").status_code for _ in range(4)][-1] == 429
    assert _login(panel).status_code == 429  # locked out even with the right code
    monkeypatch.setattr(config, "ADMIN_PASSWORD", "")
    assert _login(panel, password="").status_code == 503


def _say(panel, text, sender):
    panel.sent.clear()
    r = panel.post(
        "/v1/telegram/webhook",
        json={"message": {"text": text, "from": {"id": sender},
                          "chat": {"id": sender, "type": "private"}}},
        headers={"X-Telegram-Bot-Api-Secret-Token": telegram_bot.webhook_secret()},
    )  # fmt: skip
    assert r.status_code == 200
    return panel.sent


def test_the_admin_command_answers_only_the_owner(panel):
    # to anyone else it is just another message
    assert list(_say(panel, "/admin", 77)) == list(_say(panel, "hello", 77))
    assert "panel" not in str(_say(panel, "/admin", 77))
    ((_, message),) = _say(panel, "/admin", OWNER)
    button = message["reply_markup"]["inline_keyboard"][0][0]
    assert button["web_app"]["url"] == "https://app.test/?panel=1"


def _event(panel, kind, source="bot"):
    r = panel.post(
        "/v1/me/events", json={"kind": kind, "source": source}, headers=panel.customer
    )
    assert r.status_code == 204


def test_dashboard_counts_people_and_money(panel):
    admin = _open(panel)
    _say(panel, "/start", 77)
    _say(panel, "/start", 88)  # never opened the app
    for kind in ("open", "open", "locked", "plans"):
        _event(panel, kind)
    _event(panel, "open", "web")
    now = datetime.now(timezone.utc)
    with panel.test_sessionmaker() as s:
        user = s.get(User, panel.customer_id)
        s.add(
            PlanPrice(id=1, plan="pro", period="week", days=7, currency="UZS",
                      amount_minor=6700000)
        )  # fmt: skip
        order = Order(
            org_id=user.org_id, user_id=user.id, plan_price_id=1, amount_minor=6700000,
            currency="UZS", provider="transfer", status="paid", paid_at=now,
        )  # fmt: skip
        s.add(order)
        s.flush()
        s.add(
            Payment(order_id=order.id, provider="transfer", provider_txn_id="1",
                    state="approved", amount_minor=6700000, raw_event={"method": "click"})
        )  # fmt: skip
        s.add(
            Subscription(org_id=user.org_id, plan="pro", source="purchase",
                         starts_at=now, ends_at=now + timedelta(days=7))
        )  # fmt: skip
        s.commit()

    r = panel.get("/v1/panel/overview?days=7", headers=admin).json()
    assert (r["active"], r["active_before"]) == (1, 0)  # one person, two apps
    assert (r["accounts"], r["paying"], r["paying_new"]) == (2, 1, 1)
    assert [f["n"] for f in r["funnel"]] == [2, 1, 1, 1, 1]
    assert r["plans"] == {"free": 1, "pro": 1, "max": 0}
    assert r["revenue"]["month"] == "67 000 UZS"
    assert r["revenue"]["methods"] == {"card": 0, "click": 1, "qr": 0}
    assert (r["daily"]["bot"][-1], r["daily"]["web"][-1]) == (1, 1)
    web = panel.get("/v1/panel/overview?source=web", headers=admin).json()
    assert (web["active"], web["accounts"], web["paying"]) == (1, 0, 0)
    api = panel.get("/v1/panel/overview?source=api", headers=admin)
    assert (api.status_code, api.json()["active"]) == (200, 0)


def test_find_a_user_and_grant_a_plan(panel):
    admin = _open(panel)
    _event(panel, "open")

    def found(query):
        r = panel.get(f"/v1/panel/users?{query}", headers=admin).json()
        return [u["name"] for u in r["items"]]

    assert found("") == ["Ali_100%", "Boss"]  # last seen first
    assert found("q=77") == found("q=ali") == found("q=0%25") == ["Ali_100%"]
    assert found("q=%25%25") == [] == found("plan=pro")

    url = f"/v1/panel/users/{panel.customer_id}"
    before = panel.get(url, headers=admin).json()
    assert (before["plan"], before["opens"], before["telegram_id"]) == ("free", 1, "77")
    bad = panel.post(f"{url}/grant", json={"plan": "pro", "days": 9999}, headers=admin)
    assert bad.status_code == 422
    after = panel.post(f"{url}/grant", json={"plan": "pro", "days": 30}, headers=admin)
    assert after.json()["plan"] == "pro"
    assert after.json()["history"][0]["source"] == "manual"
    assert panel.get("/v1/auth/me", headers=panel.customer).json()["plan"] == "pro"
    assert found("plan=pro") == ["Ali_100%"] and found("plan=free") == ["Boss"]
    # a gift is not a sale
    assert panel.get("/v1/panel/overview", headers=admin).json()["paying"] == 0


def test_health_counts_refusals_and_failures(panel, monkeypatch):
    admin = _open(panel)
    panel.get("/v1/me/picks")  # 401
    panel.get("/v1/me/picks")
    r = panel.get("/v1/panel/health", headers=admin).json()
    assert r["refused"]["401"] == 2 and r["requests"] >= 3 and r["p95_ms"]
    assert r["bot"]["ok"] and r["bot_errors"] == 0

    def down(*a, **k):
        raise telegram_bot.TelegramSendError("x")

    monkeypatch.setattr(telegram_bot, "call", down)
    _say(panel, "/id", 77)
    r = panel.get("/v1/panel/health", headers=admin).json()
    assert not r["bot"]["ok"] and r["bot_errors"] == 1
