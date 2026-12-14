"""GET /v1/auth/me: the plan comes from subscriptions, with entitlements and league info.

Plan-from-subscription behaviour at the HTTP level: a grant is visible to the very next
request, an expired subscription means free, and the token's claims decide nothing.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from src.leagues import display_name


def _seed_prediction(client, league: str) -> None:
    from src.models import Match, Prediction

    with client.test_sessionmaker() as session:
        match_id = str(uuid.uuid4())
        kickoff = datetime.now(timezone.utc) + timedelta(hours=5)
        session.add(
            Match(
                id=match_id,
                date=kickoff,
                home_team="H",
                away_team="A",
                status="scheduled",
                sport_key=league,
            )
        )
        session.add(
            Prediction(
                match_id=match_id,
                kickoff=kickoff.replace(tzinfo=None),
                league=league,
                home_prob=0.5,
                draw_prob=0.3,
                away_prob=0.2,
            )
        )
        session.commit()


def _me(client, headers):
    resp = client.get("/v1/auth/me", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_free_user_sees_free_entitlements_and_must_choose_a_league(
    client, auth_headers
):
    me = _me(client, auth_headers("free", free_league=None))

    assert me["plan"] == "free" and me["ends_at"] is None
    assert me["entitlements"]["leagues"] == "one"
    assert me["entitlements"]["api_keys"] is False
    assert me["free_league"] is None and me["free_league_display_name"] is None
    assert me["free_league_changeable_at"] is None  # may choose right now
    assert me["needs_league_choice"] is True


def test_a_paid_user_sees_the_end_of_their_run_and_their_entitlements(
    client, auth_headers
):
    me = _me(client, auth_headers("max"))

    assert me["plan"] == "max"
    ends_at = datetime.fromisoformat(me["ends_at"])
    assert (
        timedelta(days=29) < ends_at - datetime.now(timezone.utc) <= timedelta(days=30)
    )
    assert me["entitlements"]["leagues"] == "all"
    assert me["entitlements"]["api_keys"] is True and me["entitlements"]["deep_stats"]
    assert me["entitlements"]["early_hours"] == 48  # exposed, not enforced
    assert me["needs_league_choice"] is False


def test_available_leagues_are_the_prediction_leagues_with_display_names(
    client, auth_headers
):
    _seed_prediction(client, "soccer_spain_la_liga")
    _seed_prediction(client, "soccer_epl")
    _seed_prediction(client, "soccer_epl")

    leagues = _me(client, auth_headers("free"))["available_leagues"]

    assert leagues == [  # one entry per league, sorted by display name
        {"key": "soccer_spain_la_liga", "display_name": "La Liga"},
        {"key": "soccer_epl", "display_name": "Premier League"},
    ]


def test_a_league_without_a_listed_name_still_gets_a_readable_one():
    assert display_name("soccer_epl") == "Premier League"
    assert display_name("soccer_netherlands_eredivisie") == "Netherlands Eredivisie"


def test_a_grant_is_visible_to_the_very_next_request_not_after_the_cache_expires(
    client, auth_headers
):
    """POST /predict needs pro. A free caller is refused (and cached as free for 60s);
    after a grant the same caller gets past the plan check on the next request."""
    from src.billing.service import grant_and_commit
    from src.models import Organization

    headers = auth_headers("free")
    body = {"home_team": "Arsenal", "away_team": "Chelsea"}
    assert client.post("/predict", json=body, headers=headers).status_code == 402

    with client.test_sessionmaker() as session:
        org_id = session.query(Organization).one().id
        grant_and_commit(session, client.fake_redis, org_id, "pro", 7, "manual")

    assert client.post("/predict", json=body, headers=headers).status_code == 200


def test_an_expired_subscription_means_free(client, auth_headers):
    from src.models import Subscription

    headers = auth_headers("pro")
    with client.test_sessionmaker() as session:
        sub = session.query(Subscription).one()
        sub.ends_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        sub.starts_at = sub.ends_at - timedelta(days=7)
        session.commit()

    assert _me(client, headers)["plan"] == "free"
