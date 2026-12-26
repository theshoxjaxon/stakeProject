"""A "one league" plan, locked rows, and PUT /v1/me/free-league.

No plan is sold this way today (free is a sample, tests/test_free_sample.py), but the
entitlement still exists: these tests switch the free plan to it. A caller sees full
predictions in the league they chose and LOCKED rows in every other: the fixture only. All of it is decided in serialize_prediction from entitlements.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src import config

PREDICTION_FIELDS = (
    "probabilities", "predicted_outcome", "predicted_probability",
)  # fmt: skip
EPL, LIGA = "soccer_epl", "soccer_spain_la_liga"


@pytest.fixture(autouse=True)
def one_league(monkeypatch):
    monkeypatch.setitem(config.ENTITLEMENTS["free"], "leagues", "one")


def seed(client, league, *, settled=False, hours=3, tag=None):
    """One prediction in `league`; settled rows finished 2-1 with the model picking home."""
    from src.models import Match, Prediction

    tag = tag or uuid.uuid4().hex[:6]
    kickoff = datetime.now(timezone.utc) + timedelta(hours=hours)
    with client.test_sessionmaker() as session:
        match_id = str(uuid.uuid4())
        session.add(
            Match(
                id=match_id, date=kickoff, home_team=f"H-{tag}", away_team=f"A-{tag}",
                status="completed" if settled else "scheduled",
                home_score=2 if settled else None,
                away_score=1 if settled else None,
                sport_key=league,
            )
        )  # fmt: skip
        prediction = Prediction(
            match_id=match_id, kickoff=kickoff.replace(tzinfo=None), league=league,
            home_prob=0.5, draw_prob=0.3, away_prob=0.2,
            actual_outcome="H" if settled else None, result_settled=settled,
        )  # fmt: skip
        session.add(prediction)
        session.commit()
        return prediction.id


def today(client, headers):
    resp = client.get("/v1/predictions/today", headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


# --- locked rows ----------------------------------------------------------------------


def test_a_free_caller_sees_their_league_in_full_and_other_leagues_locked(
    client, auth_headers
):
    seed(client, EPL, tag="epl")
    seed(client, LIGA, tag="liga")

    body = today(client, auth_headers("free", free_league=EPL))
    rows = {row["fixture"]["home_team"]: row for row in body["items"]}

    chosen, locked = rows["H-epl"], rows["H-liga"]
    assert chosen["locked"] is False and chosen["required_plan"] is None
    assert chosen["probabilities"] == {"home": 0.5, "draw": 0.3, "away": 0.2}
    assert chosen["predicted_outcome"] == "H"

    assert locked["locked"] is True and locked["required_plan"] == "pro"
    for field in PREDICTION_FIELDS:
        assert locked[field] is None, field
    # ...but it is still a real, identifiable fixture:
    assert locked["fixture"] == {"home_team": "H-liga", "away_team": "A-liga"}
    assert locked["league"] == LIGA and locked["kickoff"] is not None
    assert body["needs_league_choice"] is False


def test_a_locked_row_carries_no_betting_or_deep_fields_either(client, auth_headers):
    seed(client, LIGA)
    (row,) = today(client, auth_headers("free", free_league=EPL))["items"]
    assert not {
        "fair_probabilities",
        "edge_percent",
        "settlement",
        "model_version",
    } & set(row)


@pytest.mark.parametrize("plan", ["pro", "max"])
def test_paid_plans_see_every_league_unlocked(client, auth_headers, plan):
    seed(client, EPL)
    seed(client, LIGA)

    rows = today(client, auth_headers(plan))["items"]

    assert len(rows) == 2
    assert all(r["locked"] is False and r["probabilities"] for r in rows)


def test_a_locked_row_hides_the_result(client, auth_headers):
    seed(client, LIGA, settled=True, hours=-30, tag="old")
    seed(client, LIGA, settled=False, hours=-1, tag="pending")
    headers = auth_headers("free", free_league=EPL)

    rows = client.get("/history?settled_only=false", headers=headers).json()["items"]
    by_home = {r["fixture"]["home_team"]: r for r in rows}

    settled = by_home["H-old"]
    assert settled["locked"] is True
    assert settled["score"] is None and settled["result"] is None
    assert settled["prediction_correct"] is None
    assert settled["probabilities"] is None and settled["predicted_outcome"] is None
    pending = by_home["H-pending"]
    assert pending["prediction_correct"] is None and pending["result"] is None


def test_direct_access_to_a_locked_prediction_is_402_with_the_required_plan(
    client, auth_headers
):
    pid = seed(client, LIGA)

    resp = client.get(
        f"/v1/predictions/{pid}", headers=auth_headers("free", free_league=EPL)
    )

    assert resp.status_code == 402
    assert resp.json()["detail"] == {
        "error": "upgrade_required",
        "required_plan": "pro",
        "needs_league_choice": False,
    }


def test_direct_access_works_in_the_chosen_league_and_for_paid_plans(
    client, auth_headers
):
    epl, liga = seed(client, EPL), seed(client, LIGA)

    free = auth_headers("free", free_league=EPL)
    assert client.get(f"/v1/predictions/{epl}", headers=free).status_code == 200
    pro = auth_headers("pro")
    assert client.get(f"/v1/predictions/{liga}", headers=pro).status_code == 200


# --- needs_league_choice --------------------------------------------------------------


def test_before_choosing_everything_is_locked_and_the_flag_says_why(
    client, auth_headers
):
    pid = seed(client, EPL)
    headers = auth_headers("free", free_league=None)

    body = today(client, headers)
    assert body["needs_league_choice"] is True
    assert all(r["locked"] and r["probabilities"] is None for r in body["items"])
    direct = client.get(f"/v1/predictions/{pid}", headers=headers)
    assert direct.status_code == 402
    assert direct.json()["detail"]["needs_league_choice"] is True

    assert (
        client.put(
            "/v1/me/free-league", json={"league": EPL}, headers=headers
        ).status_code
        == 200
    )
    after = today(client, headers)
    assert after["needs_league_choice"] is False
    assert after["items"][0]["locked"] is False


def test_paid_plans_never_need_to_choose(client, auth_headers):
    assert (
        today(client, auth_headers("pro", free_league=None))["needs_league_choice"]
        is False
    )


def test_upcoming_marks_matches_in_locked_leagues(client, auth_headers):
    seed(client, EPL, tag="e")
    seed(client, LIGA, tag="l")

    body = client.get("/upcoming", headers=auth_headers("free", free_league=EPL)).json()

    by_key = {m["sport_key"]: m for m in body["items"]}
    assert by_key[EPL]["locked"] is False and by_key[EPL]["required_plan"] is None
    assert by_key[LIGA]["locked"] is True and by_key[LIGA]["required_plan"] == "pro"
    assert by_key[LIGA]["home_team"] == "H-l"  # match info stays public
    assert body["needs_league_choice"] is False and body["next_offset"] is None


# --- list envelope --------------------------------------------------------------------


def test_history_next_offset_points_at_the_next_page_and_is_null_on_the_last(
    client, auth_headers
):
    for n in range(5):
        seed(client, EPL, settled=True, hours=-30 - n)
    headers = auth_headers("free", free_league=EPL)

    first = client.get("/history?limit=2", headers=headers).json()
    second = client.get("/history?limit=2&offset=2", headers=headers).json()
    last = client.get("/history?limit=2&offset=4", headers=headers).json()
    exact = client.get("/history?limit=5", headers=headers).json()

    assert (len(first["items"]), first["next_offset"]) == (2, 2)
    assert (len(second["items"]), second["next_offset"]) == (2, 4)
    assert (len(last["items"]), last["next_offset"]) == (1, None)
    assert (len(exact["items"]), exact["next_offset"]) == (5, None)  # no phantom page


# --- gating reads entitlements, not plan names ----------------------------------------


def test_a_new_entitlement_changes_what_a_plan_sees_without_touching_code(
    client, auth_headers, monkeypatch
):
    pid = seed(client, EPL)
    free = auth_headers("free", free_league=EPL)
    assert "settlement" not in client.get(f"/v1/predictions/{pid}", headers=free).json()

    monkeypatch.setitem(config.ENTITLEMENTS["free"], "deep_stats", True)

    assert "settlement" in client.get(f"/v1/predictions/{pid}", headers=free).json()


def test_widening_the_free_plan_to_all_leagues_unlocks_everything(
    client, auth_headers, monkeypatch
):
    seed(client, LIGA)
    free = auth_headers("free", free_league=EPL)
    assert today(client, free)["items"][0]["locked"] is True

    monkeypatch.setitem(config.ENTITLEMENTS["free"], "leagues", "all")

    assert today(client, free)["items"][0]["locked"] is False


# --- PUT /v1/me/free-league -----------------------------------------------------------


def put(client, headers, league):
    return client.put("/v1/me/free-league", json={"league": league}, headers=headers)


def user_row(client):
    from src.models import User

    with client.test_sessionmaker() as session:
        user = session.query(User).one()
        return user.free_league, user.free_league_changed_at


def set_changed_at(client, when):
    from src.models import User

    with client.test_sessionmaker() as session:
        session.query(User).update({"free_league_changed_at": when})
        session.commit()


@pytest.fixture()
def two_leagues(client):
    seed(client, EPL)
    seed(client, LIGA)


def test_the_first_choice_does_not_start_the_clock(client, auth_headers, two_leagues):
    headers = auth_headers("free", free_league=None)

    resp = put(client, headers, EPL)

    assert resp.status_code == 200
    assert resp.json() == {
        "free_league": EPL,
        "free_league_display_name": "Premier League",
        "free_league_changeable_at": None,
        "needs_league_choice": False,
    }
    assert user_row(client) == (EPL, None)


def test_there_is_one_free_correction_and_then_a_seven_day_wait(
    client, auth_headers, two_leagues
):
    headers = auth_headers("free", free_league=None)
    assert put(client, headers, EPL).status_code == 200

    correction = put(client, headers, LIGA)  # the free correction: allowed at once
    assert correction.status_code == 200
    available = datetime.fromisoformat(correction.json()["free_league_changeable_at"])
    assert (
        timedelta(days=6, hours=23)
        < available - datetime.now(timezone.utc)
        <= timedelta(days=7)
    )

    too_soon = put(client, headers, EPL)  # every change after that waits 7 days
    assert too_soon.status_code == 429
    detail = too_soon.json()["detail"]
    assert detail["error"] == "free_league_cooldown"
    assert datetime.fromisoformat(detail["available_at"]) == available
    assert 6 * 86400 < int(too_soon.headers["Retry-After"]) <= 7 * 86400
    assert user_row(client)[0] == LIGA  # unchanged


def test_after_seven_days_the_league_can_change_again(
    client, auth_headers, two_leagues
):
    headers = auth_headers("free", free_league=EPL)
    assert put(client, headers, LIGA).status_code == 200  # the correction
    set_changed_at(client, datetime.now(timezone.utc) - timedelta(days=7, seconds=1))

    assert put(client, headers, EPL).status_code == 200
    assert user_row(client)[0] == EPL


def test_one_second_before_the_wait_is_over_it_is_still_refused(
    client, auth_headers, two_leagues
):
    headers = auth_headers("free", free_league=EPL)
    assert put(client, headers, LIGA).status_code == 200
    set_changed_at(
        client, datetime.now(timezone.utc) - timedelta(days=7) + timedelta(seconds=30)
    )

    assert put(client, headers, EPL).status_code == 429


def test_choosing_the_current_league_again_is_a_no_op_that_leaves_the_clock_alone(
    client, auth_headers, two_leagues
):
    headers = auth_headers("free", free_league=EPL)

    assert put(client, headers, EPL).status_code == 200
    assert user_row(client) == (EPL, None)  # still on the free correction
    assert put(client, headers, LIGA).status_code == 200  # which is still available


def test_an_unknown_league_is_refused_with_the_choices(
    client, auth_headers, two_leagues
):
    headers = auth_headers("free", free_league=None)

    resp = put(client, headers, "soccer_mars_premier")

    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error"] == "unknown_league"
    assert {league["key"] for league in detail["available_leagues"]} == {EPL, LIGA}
    assert user_row(client) == (None, None)


def test_any_plan_may_set_a_free_league(client, auth_headers, two_leagues):
    assert put(client, auth_headers("pro", free_league=None), EPL).status_code == 200
    assert user_row(client)[0] == EPL


def test_a_change_only_ever_touches_the_callers_own_row(
    client, auth_headers, two_leagues
):
    from src.models import User

    other = auth_headers("admin", free_league=LIGA)  # a second user, in another org
    mine = auth_headers("free", free_league=None)

    assert put(client, mine, EPL).status_code == 200

    with client.test_sessionmaker() as session:
        leagues = sorted(u.free_league for u in session.query(User))
    assert leagues == sorted([EPL, LIGA])
    assert other  # the other user's league is untouched (LIGA is still there)
