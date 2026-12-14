"""Subscription core: effective_plan, stacking, the pro→max upgrade, downgrades, money.

Pure core functions on an in-memory SQLite session — no API, no Redis (except the one
cache-invalidation test, which uses fakeredis). Times are injected, never read from a clock.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import fakeredis
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.billing.catalog import active_price, format_amount
from src.billing.orders import create_order
from src.billing.plans import (
    BillingError,
    effective_plan,
    grant_subscription,
    plan_state,
)
from src.billing.service import grant_and_commit, plan_cache_key
from src.models import (
    Base,
    Order,
    Organization,
    Payment,
    PlanPrice,
    Subscription,
    User,
)

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)

SEED = [
    ("pro", "week", 7, 6_700_000),
    ("pro", "month", 30, 20_000_000),
    ("max", "week", 7, 15_000_000),
    ("max", "month", 30, 50_000_000),
]


def seed_prices(session: Session) -> None:
    for plan, period, days, amount in SEED:
        session.add(
            PlanPrice(
                plan=plan, period=period, days=days, currency="UZS", amount_minor=amount
            )
        )
    session.commit()


@pytest.fixture()
def session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        engine,
        tables=[
            Organization.__table__,
            User.__table__,
            PlanPrice.__table__,
            Order.__table__,
            Payment.__table__,
            Subscription.__table__,
        ],
    )
    with Session(engine) as s:
        seed_prices(s)
        yield s


@pytest.fixture()
def org(session) -> uuid.UUID:
    o = Organization(id=uuid.uuid4(), name="Acme")
    session.add(o)
    session.commit()
    return o.id


def add_sub(session, org_id, plan, start, end, source="manual", order=None):
    row = Subscription(
        org_id=org_id,
        plan=plan,
        starts_at=start,
        ends_at=end,
        source=source,
        source_order=order.id if order else None,
    )
    session.add(row)
    session.commit()
    return row


def rows(session, org_id, plan=None):
    stmt = session.query(Subscription).filter(Subscription.org_id == org_id)
    if plan:
        stmt = stmt.filter(Subscription.plan == plan)
    return sorted(stmt.all(), key=lambda r: (r.starts_at, r.ends_at))


def utc(dt):
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def paid_order(session, org_id, plan, period):
    price = active_price(session, plan, period)
    order = create_order(
        session, org_id=org_id, user_id=None, plan_price_id=price.id, provider="test"
    )
    session.commit()
    return order


# --- effective_plan -------------------------------------------------------------------


def test_no_subscription_is_free(session, org):
    assert effective_plan(session, org, NOW) == "free"


def test_active_pro_is_pro(session, org):
    add_sub(session, org, "pro", NOW - DAY, NOW + DAY)
    assert effective_plan(session, org, NOW) == "pro"


def test_expired_subscription_is_free(session, org):
    add_sub(session, org, "pro", NOW - 3 * DAY, NOW - DAY)
    assert effective_plan(session, org, NOW) == "free"


def test_pro_and_max_overlapping_is_max(session, org):
    add_sub(session, org, "pro", NOW - DAY, NOW + 5 * DAY)
    add_sub(session, org, "max", NOW - DAY, NOW + DAY)
    assert effective_plan(session, org, NOW) == "max"


def test_exactly_at_ends_at_is_free_and_exactly_at_starts_at_is_active(session, org):
    add_sub(session, org, "pro", NOW, NOW + DAY)
    assert effective_plan(session, org, NOW) == "pro"  # starts_at <= now
    assert effective_plan(session, org, NOW + DAY - timedelta(microseconds=1)) == "pro"
    assert effective_plan(session, org, NOW + DAY) == "free"  # now < ends_at fails


def test_a_subscription_that_has_not_started_is_free(session, org):
    add_sub(session, org, "max", NOW + DAY, NOW + 2 * DAY)
    assert effective_plan(session, org, NOW) == "free"


def test_another_orgs_subscription_never_counts(session, org):
    other = Organization(id=uuid.uuid4(), name="Other")
    session.add(other)
    session.commit()
    add_sub(session, other.id, "max", NOW - DAY, NOW + DAY)
    assert effective_plan(session, org, NOW) == "free"


def test_plan_state_reports_the_end_of_the_stacked_run_and_the_next_change(
    session, org
):
    add_sub(session, org, "pro", NOW - DAY, NOW + 2 * DAY)
    add_sub(session, org, "pro", NOW + 2 * DAY, NOW + 5 * DAY)  # stacked, contiguous
    state = plan_state(session, org, NOW)
    assert state.plan == "pro"
    assert utc(state.ends_at) == NOW + 5 * DAY  # not just the first row's end
    assert utc(state.valid_until) == NOW + 2 * DAY  # the next boundary


# --- stacking -------------------------------------------------------------------------


def test_a_second_week_starts_where_the_first_ends(session, org):
    first = grant_subscription(session, org, "pro", 7, "purchase", now=NOW)[0]
    second = grant_subscription(session, org, "pro", 7, "purchase", now=NOW + 2 * DAY)[
        0
    ]
    assert utc(first.starts_at) == NOW and utc(first.ends_at) == NOW + 7 * DAY
    assert utc(second.starts_at) == NOW + 7 * DAY
    assert utc(second.ends_at) == NOW + 14 * DAY
    assert effective_plan(session, org, NOW + 10 * DAY) == "pro"


def test_a_grant_after_expiry_starts_now_not_in_the_past(session, org):
    add_sub(session, org, "pro", NOW - 10 * DAY, NOW - 3 * DAY)
    new = grant_subscription(session, org, "pro", 7, "manual", now=NOW)[0]
    assert utc(new.starts_at) == NOW


# --- upgrade math ---------------------------------------------------------------------


def test_monthly_pro_with_20_of_30_days_left_upgrades_to_max_30_plus_8(session, org):
    pro_order = paid_order(session, org, "pro", "month")
    add_sub(session, org, "pro", NOW - 10 * DAY, NOW + 20 * DAY, "purchase", pro_order)
    max_order = paid_order(session, org, "max", "month")

    created = grant_subscription(session, org, "max", 30, "purchase", max_order, NOW)

    paid, credit = created
    assert (paid.source, utc(paid.starts_at), utc(paid.ends_at)) == (
        "purchase", NOW, NOW + 30 * DAY,
    )  # fmt: skip
    assert (credit.source, utc(credit.starts_at), utc(credit.ends_at)) == (
        "upgrade_credit", NOW + 30 * DAY, NOW + 38 * DAY,
    )  # fmt: skip
    (pro_row,) = rows(session, org, "pro")
    assert utc(pro_row.ends_at) == NOW  # the pro row ends now
    assert effective_plan(session, org, NOW) == "max"
    assert effective_plan(session, org, NOW + 37 * DAY) == "max"
    assert effective_plan(session, org, NOW + 38 * DAY) == "free"


def test_upgrade_rounds_down_in_the_middle_of_a_day(session, org):
    pro_order = paid_order(session, org, "pro", "month")
    # 19.5 days left of a 30-day month: 19.5 / 30 * 200,000 = 130,000 UZS = 7.8 max days.
    add_sub(
        session, org, "pro", NOW - timedelta(days=10, hours=12),
        NOW + timedelta(days=19, hours=12), "purchase", pro_order,
    )  # fmt: skip
    max_order = paid_order(session, org, "max", "month")

    paid, credit = grant_subscription(
        session, org, "max", 30, "purchase", max_order, NOW
    )

    assert utc(credit.ends_at) - utc(credit.starts_at) == 7 * DAY  # floor(7.8)


def test_upgrade_with_less_than_a_days_value_gives_no_credit_row(session, org):
    add_sub(session, org, "pro", NOW - DAY, NOW + timedelta(hours=1))  # manual: catalog
    created = grant_subscription(session, org, "max", 30, "manual", now=NOW)
    assert [c.source for c in created] == ["manual"]  # 1h of pro is worth < 1 max day


def test_upgrade_prices_the_pro_time_from_its_order_not_the_catalog(session, org):
    pro_order = paid_order(session, org, "pro", "month")
    pro_order.amount_minor = 10_000_000  # this buyer paid 100,000 UZS, not 200,000
    session.commit()
    add_sub(session, org, "pro", NOW - 10 * DAY, NOW + 20 * DAY, "purchase", pro_order)

    paid, credit = grant_subscription(session, org, "max", 30, "manual", now=NOW)

    assert (
        utc(credit.ends_at) - utc(credit.starts_at) == 4 * DAY
    )  # 66,666 / 16,666 = 4.0


def test_manual_pro_time_is_valued_at_the_catalog_monthly_price(session, org):
    add_sub(session, org, "pro", NOW - 10 * DAY, NOW + 20 * DAY, "manual")
    paid, credit = grant_subscription(session, org, "max", 30, "manual", now=NOW)
    assert utc(credit.ends_at) - utc(credit.starts_at) == 8 * DAY


def test_upgrade_credit_counts_every_pro_row_including_queued_ones(session, org):
    add_sub(session, org, "pro", NOW - DAY, NOW + 14 * DAY)  # 14 days left
    add_sub(session, org, "pro", NOW + 14 * DAY, NOW + 44 * DAY)  # a queued month
    created = grant_subscription(session, org, "max", 30, "manual", now=NOW)
    # 44 days of pro at 200,000/30d = 293,333 UZS; / (500,000/30) = 17.6 -> 17
    assert utc(created[1].ends_at) - utc(created[1].starts_at) == 17 * DAY
    assert all(utc(r.ends_at) <= NOW for r in rows(session, org, "pro"))


def test_max_bought_while_max_is_active_stacks_without_any_credit(session, org):
    add_sub(session, org, "max", NOW - DAY, NOW + 5 * DAY)
    created = grant_subscription(session, org, "max", 7, "purchase", now=NOW)
    assert [c.source for c in created] == ["purchase"]
    assert utc(created[0].starts_at) == NOW + 5 * DAY


def test_pro_overlapping_an_existing_max_is_left_alone_when_max_is_stacked(
    session, org
):
    pro = add_sub(session, org, "pro", NOW - DAY, NOW + 14 * DAY)
    add_sub(session, org, "max", NOW - DAY, NOW + 5 * DAY)
    created = grant_subscription(session, org, "max", 7, "purchase", now=NOW)
    assert [c.source for c in created] == ["purchase"]  # no credit: max already exists
    assert utc(pro.ends_at) == NOW + 14 * DAY  # the pro time is untouched


# --- downgrade ------------------------------------------------------------------------


def test_buying_pro_while_max_is_active_never_shortens_max(session, org):
    max_row = add_sub(session, org, "max", NOW - DAY, NOW + 10 * DAY)
    (pro,) = grant_subscription(session, org, "pro", 7, "purchase", now=NOW)

    assert utc(pro.starts_at) == NOW + 10 * DAY  # after max ends
    assert utc(max_row.ends_at) == NOW + 10 * DAY  # untouched
    assert effective_plan(session, org, NOW + 9 * DAY) == "max"
    assert effective_plan(session, org, NOW + 12 * DAY) == "pro"
    assert effective_plan(session, org, NOW + 17 * DAY) == "free"


def test_stacking_max_pushes_queued_pro_back_so_paid_time_is_not_lost(session, org):
    add_sub(session, org, "max", NOW - DAY, NOW + 10 * DAY)
    grant_subscription(session, org, "pro", 30, "purchase", now=NOW)  # [+10d, +40d)

    (new_max,) = grant_subscription(session, org, "max", 30, "purchase", now=NOW)

    assert utc(new_max.starts_at) == NOW + 10 * DAY
    (pro,) = rows(session, org, "pro")
    assert utc(pro.starts_at) == NOW + 40 * DAY  # moved back by the 30 days of max
    assert utc(pro.ends_at) == NOW + 70 * DAY  # still 30 days long
    assert effective_plan(session, org, NOW + 50 * DAY) == "pro"  # after max ends


# --- validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "plan, days, source",
    [("free", 7, "manual"), ("pro", 0, "manual"), ("pro", -1, "manual"),
     ("pro", 7, "gift"), ("pro", True, "manual")],
)  # fmt: skip
def test_bad_grants_are_refused_and_change_nothing(session, org, plan, days, source):
    with pytest.raises(BillingError):
        grant_subscription(session, org, plan, days, source, now=NOW)
    assert rows(session, org) == []


def test_unknown_org_is_refused(session):
    with pytest.raises(BillingError):
        grant_subscription(session, uuid.uuid4(), "pro", 7, "manual", now=NOW)


def test_an_order_from_another_org_is_refused(session, org):
    other = Organization(id=uuid.uuid4(), name="Other")
    session.add(other)
    session.commit()
    foreign = paid_order(session, other.id, "pro", "week")
    with pytest.raises(BillingError):
        grant_subscription(session, org, "pro", 7, "purchase", foreign, NOW)


def test_the_database_refuses_a_period_that_ends_before_it_starts(session, org):
    with pytest.raises(IntegrityError):
        add_sub(session, org, "pro", NOW, NOW - DAY)


# --- money ----------------------------------------------------------------------------


def test_the_order_amount_is_copied_and_survives_a_catalog_price_change(session, org):
    price = active_price(session, "pro", "month")
    order = create_order(
        session, org_id=org, user_id=None, plan_price_id=price.id, provider="test"
    )
    session.commit()
    assert order.amount_minor == 20_000_000 and order.currency == "UZS"

    price.active = False  # the catalog changes: a new, dearer price replaces the old
    session.add(
        PlanPrice(
            plan="pro", period="month", days=30, currency="UZS", amount_minor=25_000_000
        )
    )
    session.commit()

    session.refresh(order)
    assert order.amount_minor == 20_000_000  # unchanged
    assert active_price(session, "pro", "month").amount_minor == 25_000_000
    with pytest.raises(ValueError):  # and an inactive price can't be ordered
        create_order(
            session, org_id=org, user_id=None, plan_price_id=price.id, provider="test"
        )


def test_amounts_are_integers_end_to_end(session, org):
    order = paid_order(session, org, "max", "month")
    session.refresh(order)
    assert type(order.amount_minor) is int and order.amount_minor == 50_000_000
    for price in session.query(PlanPrice):
        assert type(price.amount_minor) is int


def test_two_active_prices_for_the_same_plan_period_currency_are_refused(session):
    session.add(
        PlanPrice(plan="pro", period="week", days=7, currency="UZS", amount_minor=1)
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_prices_format_in_whole_uzs_and_tiyin_only_when_present():
    assert format_amount(6_700_000, "UZS") == "67 000 UZS"
    assert format_amount(50_000_000, "UZS") == "500 000 UZS"
    assert format_amount(6_700_050, "UZS") == "67 000.50 UZS"


# --- cache invalidation ---------------------------------------------------------------


def test_grant_and_commit_drops_the_plan_cache_after_committing(session, org):
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    redis_client.set(plan_cache_key(org), "free", ex=60)

    grant_and_commit(session, redis_client, org, "pro", 7, "manual", now=NOW)

    assert redis_client.get(plan_cache_key(org)) is None
    assert effective_plan(session, org, NOW) == "pro"


def test_a_failed_grant_rolls_back_and_leaves_the_cache_alone(session, org):
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    redis_client.set(plan_cache_key(org), "free", ex=60)

    with pytest.raises(BillingError):
        grant_and_commit(session, redis_client, org, "pro", 0, "manual", now=NOW)

    assert redis_client.get(plan_cache_key(org)) == "free"
    assert rows(session, org) == []
