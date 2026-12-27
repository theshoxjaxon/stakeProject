"""Telegram Stars: the invoice, the check before paying, the payment and the refund."""

import pytest

from src.core import telegram_bot
from src.models import Order, Payment, PlanPrice, Subscription
from tests.test_payments import ADMIN, _plan, shop  # noqa: F401  (shop is a fixture)


@pytest.fixture()
def stars(shop, monkeypatch):  # noqa: F811
    def call(method, **p):
        shop.sent.append((method, p))
        answers = {
            "createInvoiceLink": "https://t.me/$x",
            "getMyStarBalance": {"amount": 500},
        }
        return answers.get(method, True)

    monkeypatch.setattr(telegram_bot, "call", call)
    with shop.test_sessionmaker() as s:
        s.add(PlanPrice(id=2, plan="pro", period="month", days=30, currency="XTR",
                        amount_minor=500))  # fmt: skip
        s.commit()
    return shop


def _update(shop, **update):  # noqa: F811
    secret = {"X-Telegram-Bot-Api-Secret-Token": telegram_bot.webhook_secret()}
    r = shop.post("/v1/telegram/webhook", json=update, headers=secret)
    assert r.status_code == 200


def _invoice(stars):
    r = stars.post("/v1/billing/stars", json={"price_id": 2}, headers=stars.me)
    assert (r.status_code, r.json()) == (201, {"link": "https://t.me/$x"})
    params = stars.sent[-1][1]
    assert (params["currency"], params["prices"][0]["amount"]) == ("XTR", 500)
    return params["payload"]


def _may_pay(stars, payload, amount=500, currency="XTR"):
    _update(stars, pre_checkout_query={"id": "p", "from": {"id": 77}, "currency": currency,
                                       "total_amount": amount, "invoice_payload": payload})  # fmt: skip
    method, params = stars.sent[-1]
    assert method == "answerPreCheckoutQuery"
    return params["ok"]


def _message(stars, sender=77, **message):
    chat = {"id": sender, "type": "private"}
    _update(stars, message={"chat": chat, "from": {"id": sender}, **message})


def _pay(stars, payload, charge="c1"):
    _message(stars, successful_payment={
        "currency": "XTR", "total_amount": 500, "invoice_payload": payload,
        "telegram_payment_charge_id": charge})  # fmt: skip


def test_only_the_payment_itself_opens_the_plan_and_only_once(stars):
    payload = _invoice(stars)
    assert _plan(stars) == "free"
    assert _may_pay(stars, payload)
    assert _plan(stars) == "free"
    _pay(stars, payload)
    _pay(stars, payload)  # Telegram delivered the update again
    assert _plan(stars) == "pro"
    assert not _may_pay(stars, payload)
    assert not any(m == "refundStarPayment" for m, _ in stars.sent)
    with stars.test_sessionmaker() as s:
        assert (s.query(Subscription).count(), s.query(Payment).count()) == (1, 1)


def test_a_wrong_amount_currency_or_order_may_not_pay(stars):
    payload = _invoice(stars)
    assert not _may_pay(stars, payload, amount=1)
    assert not _may_pay(stars, payload, currency="UZS")
    assert not _may_pay(stars, "nonsense")
    assert not _may_pay(stars, "00000000-0000-0000-0000-000000000000")


def test_a_second_payment_of_one_invoice_is_returned(stars):
    payload = _invoice(stars)
    _pay(stars, payload)
    _pay(stars, payload, charge="c2")
    refunds = [p for m, p in stars.sent if m == "refundStarPayment"]
    assert refunds == [{"user_id": 77, "telegram_payment_charge_id": "c2"}]
    with stars.test_sessionmaker() as s:
        assert s.query(Subscription).count() == 1


def test_only_the_owner_can_refund_and_it_closes_the_plan(stars):
    _pay(stars, _invoice(stars))
    _message(stars, text="/refund c1")
    assert _plan(stars) == "pro"
    _message(stars, sender=ADMIN, text="/stars")
    assert stars.sent[-1][1]["text"].count("500 ⭐") == 2
    _message(stars, sender=ADMIN, text="/refund c1")
    _message(stars, sender=ADMIN, text="/refund c1")
    assert _plan(stars) == "free"
    assert sum(m == "refundStarPayment" for m, _ in stars.sent) == 1
    with stars.test_sessionmaker() as s:
        assert s.query(Order).one().status == "refunded"


def test_uzs_prices_cannot_be_bought_with_stars_and_a_failed_invoice_leaves_nothing(
    stars, monkeypatch
):
    r = stars.post("/v1/billing/stars", json={"price_id": 1}, headers=stars.me)
    assert r.status_code == 422

    def down(*a, **k):
        raise telegram_bot.TelegramSendError("createInvoiceLink: Timeout")

    monkeypatch.setattr(telegram_bot, "call", down)
    r = stars.post("/v1/billing/stars", json={"price_id": 2}, headers=stars.me)
    assert r.status_code == 502
    with stars.test_sessionmaker() as s:
        assert s.query(Order).count() == 0


def test_pay_support_answers_and_passes_the_question_on(stars):
    _message(stars, text="/paysupport where is my plan?")
    (_, reply), (_, passed) = stars.sent[-2:]
    assert (reply["chat_id"], passed["chat_id"]) == (77, ADMIN)
    assert "where is my plan?" in passed["text"]
    _message(stars, text="/terms")
    assert "18+" in stars.sent[-1][1]["text"]
