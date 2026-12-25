"""Payment by transfer: the claim, the admin's decision, and who may decide."""

import pytest

from src import config
from src.core import telegram_bot
from src.models import Identity, Order, Payment, PlanPrice, Subscription, User

ADMIN = 4242
CLAIM = {"price_id": 1, "method": "card", "payer": "ALI V"}


@pytest.fixture()
def shop(client, auth_headers, monkeypatch):
    """Checkout open, one Pro week for sale, a signed-in Telegram customer, and a
    recorder in place of Telegram."""
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "1:t")
    monkeypatch.setattr(config, "ADMIN_TELEGRAM_ID", ADMIN)
    monkeypatch.setattr(config, "PAYMENT_CARD", "4000000000000002")
    client.sent = []
    monkeypatch.setattr(
        telegram_bot, "call", lambda method, **p: client.sent.append((method, p))
    )
    client.me = auth_headers("free")
    with client.test_sessionmaker() as s:
        s.add(
            PlanPrice(id=1, plan="pro", period="week", days=7, currency="UZS",
                      amount_minor=6700000)
        )  # fmt: skip
        user = s.query(User).one()
        s.add(
            Identity(user_id=user.id, provider="telegram", provider_subject="77",
                     first_name="Ali", language_code="uz")
        )  # fmt: skip
        s.commit()
    return client


def _claim(shop):
    return shop.post("/v1/billing/orders", json=CLAIM, headers=shop.me)


def _tap(shop, data, sender=ADMIN, secret=None):
    return shop.post(
        "/v1/telegram/webhook",
        json={"callback_query": {"id": "q", "from": {"id": sender}, "data": data}},
        headers={
            "X-Telegram-Bot-Api-Secret-Token": secret or telegram_bot.webhook_secret()
        },
    )


def _plan(shop):
    return shop.get("/v1/auth/me", headers=shop.me).json()["plan"]


def test_claim_then_approve_opens_pro_exactly_once(shop):
    order = _claim(shop).json()
    assert (order["status"], order["amount"]) == ("pending", "67 000 UZS")
    method, message = shop.sent[0]
    assert (method, message["chat_id"]) == ("sendMessage", ADMIN)
    assert "67 000 UZS" in message["text"] and "ALI V" in message["text"]
    assert _plan(shop) == "free"  # claiming alone opens nothing (and caches "free")

    approve = message["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    assert _tap(shop, approve).status_code == 200
    assert _plan(shop) == "pro"
    assert any(p.get("chat_id") == 77 and "Pro" in p["text"] for _, p in shop.sent)
    _tap(shop, approve)
    _tap(shop, approve.replace("ok:", "no:"))
    with shop.test_sessionmaker() as s:
        assert s.query(Subscription).count() == 1
        assert s.query(Order).one().status == "paid"
        assert s.query(Payment).one().state == "approved"
    checkout = shop.get("/v1/billing/checkout", headers=shop.me).json()
    assert checkout["order"]["status"] == "paid"


def test_only_the_admin_through_telegram_can_approve(shop):
    data = f"ok:{_claim(shop).json()['id']}"
    assert _tap(shop, data, secret="wrong").status_code == 403
    assert _tap(shop, data, secret="ÿ".encode("latin-1")).status_code == 403
    _tap(shop, data, sender=77)  # the customer, through the real bot
    _tap(shop, "ok:nonsense")
    assert _plan(shop) == "free"


def test_reject_keeps_free_and_lets_the_customer_try_again(shop):
    order = _claim(shop).json()
    assert _claim(shop).json()["detail"]["error"] == "order_pending"
    _tap(shop, f"no:{order['id']}")
    assert _plan(shop) == "free"
    assert _claim(shop).status_code == 201


def test_an_order_the_admin_never_received_is_not_kept(shop, monkeypatch):
    def down(*a, **k):
        raise telegram_bot.TelegramSendError("sendMessage: Timeout")

    monkeypatch.setattr(telegram_bot, "call", down)
    assert _claim(shop).status_code == 502
    with shop.test_sessionmaker() as s:
        assert s.query(Order).count() == 0


def test_checkout_is_closed_until_configured(shop, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_TELEGRAM_ID", 0)
    body = shop.get("/v1/billing/checkout", headers=shop.me).json()
    assert (body["open"], body["card"]) == (False, None)
    assert _claim(shop).status_code == 503


def test_bad_claims_and_the_daily_limit(shop, monkeypatch):
    def claim(**change):
        return shop.post(
            "/v1/billing/orders", json=CLAIM | change, headers=shop.me
        ).status_code

    assert claim(payer="  \n ") == 422
    assert claim(price_id=99) == 422
    monkeypatch.setattr(config, "ORDER_RATE_LIMIT", 1)
    order = _claim(shop).json()
    _tap(shop, f"no:{order['id']}")
    assert claim() == 429


def test_the_token_never_reaches_an_error(monkeypatch):
    import requests

    def boom(url, **k):
        raise requests.ConnectionError(url)

    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "1:secret")
    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(telegram_bot.TelegramSendError) as e:
        telegram_bot.call("getMe")
    assert "secret" not in str(e.value) and e.value.__cause__ is None
