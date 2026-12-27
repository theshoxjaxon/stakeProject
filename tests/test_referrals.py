"""Invite a friend: who is remembered, who gets a free week, of which plan, and the refund."""

from datetime import datetime, timedelta, timezone

import pytest

from src import config
from src.api.routers import me
from src.core import telegram_bot
from src.models import (
    Identity, Order, Organization, PlanPrice, Referral, Subscription, User,
)  # fmt: skip
from tests.test_payments import ADMIN, _tap, shop  # noqa: F401  (shop is a fixture)
from tests.test_stars import _message

INVITER, FRIEND = 77, 88
PRICES = {  # id: plan, period, days, currency, amount
    2: ("pro", "month", 30, "XTR", 1400),
    3: ("pro", "week", 7, "XTR", 470),
    4: ("max", "week", 7, "XTR", 1050),
    5: ("max", "month", 30, "XTR", 3500),
}


@pytest.fixture()
def app(shop, monkeypatch):  # noqa: F811
    """`shop`'s customer (77) is the inviter; the friend is 88."""

    def call(method, **p):
        shop.sent.append((method, p))
        return {"username": "edge_bot"} if method == "getMe" else True

    monkeypatch.setattr(telegram_bot, "call", call)
    monkeypatch.setattr(config, "MINI_APP_URL", "https://app.example.com")
    me._bot_username.cache_clear()
    with shop.test_sessionmaker() as s:
        for id_, (plan, period, days, currency, amount) in PRICES.items():
            s.add(PlanPrice(id=id_, plan=plan, period=period, days=days,
                            currency=currency, amount_minor=amount))  # fmt: skip
        s.commit()
    yield shop
    me._bot_username.cache_clear()


def _user(s, telegram_id):
    who = s.query(Identity).filter_by(provider_subject=str(telegram_id)).one()
    return s.get(User, who.user_id)


def _sign_up(app, telegram_id=FRIEND):
    with app.test_sessionmaker() as s:
        org = Organization(name="friend")
        s.add(org)
        s.flush()
        user = User(org_id=org.id, role="owner")
        s.add(user)
        s.flush()
        s.add(Identity(user_id=user.id, provider="telegram",
                       provider_subject=str(telegram_id), language_code="en"))  # fmt: skip
        s.commit()


def _order(app, telegram_id, price_id):
    with app.test_sessionmaker() as s:
        user, price = _user(s, telegram_id), s.get(PlanPrice, price_id)
        order = Order(org_id=user.org_id, user_id=user.id, plan_price_id=price_id,
                      amount_minor=price.amount_minor, currency="XTR", provider="stars")  # fmt: skip
        s.add(order)
        s.commit()
        return str(order.id), price.amount_minor


def _buy(app, telegram_id, price_id, charge):
    payload, amount = _order(app, telegram_id, price_id)
    _message(app, sender=telegram_id, successful_payment={
        "currency": "XTR", "total_amount": amount, "invoice_payload": payload,
        "telegram_payment_charge_id": charge})  # fmt: skip


def _link(app):
    return app.get("/v1/me/referral", headers=app.me).json()["link"]


def _open_link(app, link, telegram_id=FRIEND):
    _message(app, sender=telegram_id, text=f"/start {link.split('start=')[1]}")


def _invited(app, inviter_buys):
    _buy(app, INVITER, inviter_buys, "inviter")
    _open_link(app, _link(app))
    _sign_up(app)


def _weeks(app, telegram_id):
    """The free weeks still standing, as [(plan, days)]."""
    with app.test_sessionmaker() as s:
        rows = s.query(Subscription).filter_by(
            org_id=_user(s, telegram_id).org_id, source="invite"
        )
        return [
            (r.plan, (r.ends_at - r.starts_at).days) for r in rows if r.ends_at > r.starts_at
        ]


@pytest.mark.parametrize(
    "inviter_buys, friend_buys, inviter_gets, friend_gets",
    [
        (2, 3, "pro", "pro"),  # a one-week purchase of the friend counts
        (4, 3, "pro", "pro"),  # a cheap Pro week never earns a Max week
        (5, 4, "max", "max"),
        (2, 4, "pro", "max"),  # a Max gift would turn the inviter's Pro month into Max days
    ],
)
def test_both_get_a_week(app, inviter_buys, friend_buys, inviter_gets, friend_gets):
    _invited(app, inviter_buys)
    _buy(app, FRIEND, friend_buys, "f1")
    assert _weeks(app, INVITER) == [(inviter_gets, 7)]
    assert _weeks(app, FRIEND) == [(friend_gets, 7)]
    told = [p["chat_id"] for _, p in app.sent if "🎁" in p.get("text", "")]
    assert told == [FRIEND, INVITER]
    body = app.get("/v1/me/referral", headers=app.me).json()
    assert (body["joined"], body["paid"]) == (1, 1)

    _buy(app, FRIEND, friend_buys, "f2")  # only the first purchase counts
    assert len(_weeks(app, INVITER)) == len(_weeks(app, FRIEND)) == 1


def test_a_free_week_is_added_after_the_time_already_paid_for(app):
    _invited(app, 2)
    _buy(app, FRIEND, 3, "f1")
    state = app.get("/v1/billing/subscription", headers=app.me).json()
    left = datetime.fromisoformat(state["ends_at"]).replace(tzinfo=timezone.utc)
    assert timedelta(days=36) < left - datetime.now(timezone.utc) <= timedelta(days=37)
    gift = next(h for h in state["history"] if h["source"] == "invite")
    assert gift["order_id"] is None  # the friend's order is not the inviter's business


def test_an_approved_transfer_counts_too(app):
    _invited(app, 2)
    with app.test_sessionmaker() as s:
        from src.models import Payment

        user = _user(s, FRIEND)
        order = Order(org_id=user.org_id, user_id=user.id, plan_price_id=1,
                      amount_minor=6700000, currency="UZS", provider="transfer")  # fmt: skip
        s.add(order)
        s.flush()
        s.add(Payment(order_id=order.id, provider="transfer", provider_txn_id="t",
                      state="claimed", amount_minor=6700000))  # fmt: skip
        s.commit()
        order_id = str(order.id)
    _tap(app, f"ok:{order_id}")
    assert (_weeks(app, INVITER), _weeks(app, FRIEND)) == ([("pro", 7)], [("pro", 7)])


@pytest.mark.parametrize("buys", [None, 3])
def test_no_link_without_a_monthly_plan_or_max(app, buys):
    if buys:
        _buy(app, INVITER, buys, "inviter")
    assert _link(app) is None


def test_a_plan_given_by_hand_does_not_open_invites(app, give_plan):
    give_plan(app.me["Authorization"].removeprefix("Bearer "), "max")
    assert _link(app) is None


def test_nothing_when_the_inviters_plan_has_ended(app):
    _invited(app, 2)
    with app.test_sessionmaker() as s:
        s.query(Subscription).update(
            {"starts_at": datetime(2026, 1, 1), "ends_at": datetime(2026, 1, 31)}
        )
        s.commit()
    _buy(app, FRIEND, 3, "f1")
    assert _weeks(app, INVITER) == _weeks(app, FRIEND) == []


def test_only_new_people_count_and_the_first_link_wins(app):
    _buy(app, INVITER, 2, "inviter")
    link = _link(app)
    _open_link(app, link, INVITER)  # yourself: already has an account
    for bad in ("ref_", "ref_nonsense", "ref_" + "0" * 32, "hello"):
        _message(app, sender=FRIEND, text=f"/start {bad}")
    with app.test_sessionmaker() as s:
        assert s.query(Referral).count() == 0
    _open_link(app, link)
    _sign_up(app, 99)
    with app.test_sessionmaker() as s:
        other = _user(s, 99).id.hex
    _message(app, sender=FRIEND, text=f"/start ref_{other}")
    with app.test_sessionmaker() as s:
        assert s.query(Referral).one().inviter_id == _user(s, INVITER).id


def test_a_refund_takes_both_weeks_back_and_buying_again_earns_none(app):
    _invited(app, 2)
    _buy(app, FRIEND, 3, "f1")
    _message(app, sender=ADMIN, text="/refund f1")
    assert _weeks(app, INVITER) == _weeks(app, FRIEND) == []
    assert app.get("/v1/auth/me", headers=app.me).json()["plan"] == "pro"  # paid time stays
    _buy(app, FRIEND, 3, "f2")
    assert _weeks(app, INVITER) == _weeks(app, FRIEND) == []
