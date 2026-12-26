"""Billing over HTTP: the public catalog, the org's subscription, the admin grant, and
the api_keys entitlement. No checkout and no webhooks exist yet.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.core.security import decode_access_token

PLAN_SEED = [
    ("pro", "week", 7, 6_700_000),
    ("pro", "month", 30, 20_000_000),
    ("max", "week", 7, 15_000_000),
    ("max", "month", 30, 50_000_000),
]


@pytest.fixture()
def prices(client):
    from src.models import PlanPrice

    with client.test_sessionmaker() as session:
        for plan, period, days, amount in PLAN_SEED:
            session.add(
                PlanPrice(
                    plan=plan,
                    period=period,
                    days=days,
                    currency="UZS",
                    amount_minor=amount,
                )
            )
        session.commit()


def org_of(headers) -> str:
    return decode_access_token(headers["Authorization"].split()[1])["org"]


def register(client, email="owner@acme.dev"):
    resp = client.post(
        "/v1/auth/register",
        json={"org_name": "Acme", "email": email, "password": "correct-horse-1"},
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return token, {"Authorization": f"Bearer {token}"}


def grant(client, operator, org_id, plan="pro", days=7, reason="beta tester"):
    return client.post(
        "/v1/admin/billing/grant",
        json={"org_id": org_id, "plan": plan, "days": days, "reason": reason},
        headers=operator,
    )


# --- GET /v1/billing/plans -------------------------------------------------------------


def test_the_catalog_is_public_and_lists_prices_as_integers(client, prices):
    resp = client.get("/v1/billing/plans")  # no credential at all

    assert resp.status_code == 200
    plans = {p["plan"]: p for p in resp.json()["plans"]}
    assert list(plans) == ["free", "pro", "max"]
    assert plans["free"]["prices"] == []

    by_key = {
        (plan, p["period"]): p for plan in ("pro", "max") for p in plans[plan]["prices"]
    }
    assert by_key[("pro", "week")]["amount_minor"] == 6_700_000
    assert by_key[("pro", "week")]["display"] == "67 000 UZS"
    assert by_key[("pro", "month")]["display"] == "200 000 UZS"
    assert by_key[("max", "week")]["display"] == "150 000 UZS"
    assert by_key[("max", "month")]["display"] == "500 000 UZS"
    assert by_key[("max", "month")]["days"] == 30
    for price in by_key.values():
        assert type(price["amount_minor"]) is int and price["currency"] == "UZS"


def test_the_catalog_does_not_advertise_what_is_not_enforced_or_served_yet(
    client, prices
):
    plans = client.get("/v1/billing/plans").json()["plans"]
    for plan in plans:
        assert "early_hours" not in plan["entitlements"]
        assert "ai_preview" not in plan["entitlements"]
    assert plans[2]["entitlements"]["api_keys"] is True
    assert plans[0]["entitlements"]["leagues"] == "sample"


def test_only_active_prices_are_listed(client, prices):
    from src.models import PlanPrice

    with client.test_sessionmaker() as session:
        session.query(PlanPrice).filter_by(plan="max", period="week").update(
            {"active": False}
        )
        session.commit()

    max_plan = client.get("/v1/billing/plans").json()["plans"][2]
    assert [p["period"] for p in max_plan["prices"]] == ["month"]


# --- GET /v1/billing/subscription ------------------------------------------------------


def test_a_free_org_has_no_end_and_no_history(client, auth_headers):
    body = client.get("/v1/billing/subscription", headers=auth_headers("free")).json()
    assert body == {"plan": "free", "ends_at": None, "history": []}


def test_a_paid_org_sees_its_plan_its_end_and_its_history(client, give_plan):
    token, headers = register(client)
    give_plan(token, "pro", days=30)

    body = client.get("/v1/billing/subscription", headers=headers).json()

    assert body["plan"] == "pro"
    ends = datetime.fromisoformat(body["ends_at"])
    assert timedelta(days=29) < ends - datetime.now(timezone.utc) <= timedelta(days=30)
    (row,) = body["history"]
    assert (
        row["plan"] == "pro" and row["source"] == "manual" and row["order_id"] is None
    )


def test_the_subscription_shows_only_the_callers_own_org(client, give_plan):
    _, my_headers = register(client, "a@acme.dev")
    other, _ = register(client, "b@other.dev")
    give_plan(other, "max")

    body = client.get("/v1/billing/subscription", headers=my_headers).json()

    assert body["plan"] == "free" and body["history"] == []


# --- POST /v1/admin/billing/grant ------------------------------------------------------


def test_an_admin_grant_gives_the_org_the_plan_and_records_who_and_why(
    client, auth_headers
):
    from src.models import Subscription

    operator = auth_headers("operator")
    target = auth_headers("free")

    resp = grant(
        client, operator, org_of(target), "pro", 7, "closed beta, invited by Dana"
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["plan"] == "pro" and [g["source"] for g in body["granted"]] == [
        "manual"
    ]
    with client.test_sessionmaker() as session:
        row = (
            session.query(Subscription)
            .filter_by(org_id=uuid.UUID(org_of(target)))
            .one()
        )
        assert row.reason == "closed beta, invited by Dana"
        operator_id = decode_access_token(operator["Authorization"].split()[1])["sub"]
        assert str(row.granted_by) == operator_id
        assert row.source == "manual"


def test_a_grant_is_seen_by_the_orgs_very_next_request(client, auth_headers):
    operator, target = auth_headers("operator"), auth_headers("free")
    body = {"home_team": "Arsenal", "away_team": "Chelsea"}
    assert client.post("/predict", json=body, headers=target).status_code == 402

    assert grant(client, operator, org_of(target)).status_code == 200

    assert client.post("/predict", json=body, headers=target).status_code == 200


def test_a_grant_over_active_pro_applies_the_upgrade_credit(
    client, auth_headers, prices
):
    operator, target = auth_headers("operator"), auth_headers("free")
    assert grant(client, operator, org_of(target), "pro", 30).status_code == 200

    resp = grant(client, operator, org_of(target), "max", 30)  # pro has ~30 days left

    granted = resp.json()["granted"]
    assert [g["source"] for g in granted] == ["manual", "upgrade_credit"]
    assert resp.json()["plan"] == "max"


@pytest.mark.parametrize("caller", ["pro", "max", "admin", "owner"])
def test_only_the_platform_operator_may_grant(client, auth_headers, caller):
    target = auth_headers("free")
    outsider = auth_headers(caller)

    resp = grant(client, outsider, org_of(target))

    assert resp.status_code == 403
    assert (
        client.get("/v1/billing/subscription", headers=target).json()["plan"] == "free"
    )


@pytest.mark.parametrize(
    "overrides",
    [{"plan": "free"}, {"plan": "gold"}, {"days": 0}, {"days": -3}, {"days": 367},
     {"reason": ""}, {"reason": "x"}, {"org_id": "not-a-uuid"}],
)  # fmt: skip
def test_a_bad_grant_is_refused_and_writes_nothing(client, auth_headers, overrides):
    from src.models import Subscription

    operator, target = auth_headers("operator"), auth_headers("free")
    payload = {"org_id": org_of(target), "plan": "pro", "days": 7, "reason": "beta"}
    resp = client.post(
        "/v1/admin/billing/grant", json={**payload, **overrides}, headers=operator
    )

    assert resp.status_code == 422
    with client.test_sessionmaker() as session:
        target_org = uuid.UUID(org_of(target))
        assert session.query(Subscription).filter_by(org_id=target_org).count() == 0


def test_granting_to_an_unknown_org_is_404(client, auth_headers):
    resp = grant(client, auth_headers("operator"), str(uuid.uuid4()))
    assert resp.status_code == 404
    assert resp.json()["detail"]["error"] == "unknown_organization"


# --- the api_keys entitlement ----------------------------------------------------------


def test_only_a_plan_with_the_api_keys_entitlement_may_create_keys(client, give_plan):
    token, headers = register(client)

    free = client.post("/v1/org/api-keys", json={"scopes": []}, headers=headers)
    assert free.status_code == 402
    assert free.json()["detail"] == {
        "error": "upgrade_required",
        "required_plan": "max",
    }

    give_plan(token, "pro")
    client.fake_redis.flushall()  # the plan cache would otherwise answer "free" for 60s
    pro = client.post("/v1/org/api-keys", json={"scopes": []}, headers=headers)
    assert pro.status_code == 402

    give_plan(token, "max")
    client.fake_redis.flushall()
    max_ = client.post("/v1/org/api-keys", json={"scopes": []}, headers=headers)
    assert max_.status_code == 201


def test_keys_created_on_max_keep_working_after_the_plan_lapses(client, give_plan):
    from src.models import Subscription

    token, headers = register(client)
    give_plan(token, "max")
    raw = client.post("/v1/org/api-keys", json={"scopes": []}, headers=headers).json()[
        "api_key"
    ]

    with client.test_sessionmaker() as session:  # the subscription ends
        sub = session.query(Subscription).one()
        sub.ends_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        sub.starts_at = sub.ends_at - timedelta(days=1)
        session.commit()
    client.fake_redis.flushall()

    ok = client.get("/v1/predictions/today", headers={"Authorization": f"Bearer {raw}"})
    assert ok.status_code == 200  # only CREATING keys is gated
    again = client.post("/v1/org/api-keys", json={"scopes": []}, headers=headers)
    assert again.status_code == 402
