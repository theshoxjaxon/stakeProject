"""The web feed, user picks and the leaderboard."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.api.deps import config
from src.models import Match, Prediction


@pytest.fixture()
def seed(client):
    def _seed(hours=5, league="soccer_epl", probs=(0.5, 0.3, 0.2), result=None) -> int:
        kickoff = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(
            hours=hours
        )
        with client.test_sessionmaker() as s:
            m = Match(
                id=str(uuid.uuid4()), date=kickoff, home_team="Arsenal", away_team="Chelsea",
                status="completed" if result else "scheduled", sport_key=league,
                home_score=1 if result else None, away_score=0 if result else None,
            )  # fmt: skip
            p = Prediction(
                match_id=m.id, kickoff=kickoff, league=league, home_prob=probs[0],
                draw_prob=probs[1], away_prob=probs[2],
                result_settled=bool(result), actual_outcome=result,
            )  # fmt: skip
            s.add_all([m, p])
            s.commit()
            return p.id

    return _seed


def _settle(client, prediction_id, outcome):
    with client.test_sessionmaker() as s:
        p = s.get(Prediction, prediction_id)
        p.result_settled, p.actual_outcome = True, outcome
        s.commit()


def test_a_visitor_sees_upcoming_fixtures_locked_and_the_free_results(client, seed):
    up, done = seed(), seed(hours=-30, result="H")
    [row] = client.get("/v1/matches").json()["items"]
    assert (row["id"], row["locked"], row["probabilities"]) == (up, True, None)
    assert row["league_name"] == "Premier League"
    assert row["kickoff"].endswith(
        ("Z", "+00:00")
    )  # browsers read a bare time as local
    [old] = client.get("/v1/matches/history").json()["items"]
    assert old["id"] == done and old["prediction_correct"] is True
    assert old["score"] == {"home": 1, "away": 0} and old["result"] == "H"
    assert client.get(f"/v1/matches/{up}").json()["probabilities"] is None


def test_a_free_user_sees_only_the_sample(client, seed, auth_headers):
    mine, other = seed(), seed(league="soccer_italy_serie_a")
    items = client.get("/v1/matches", headers=auth_headers("free")).json()["items"]
    assert {i["id"]: i["locked"] for i in items} == {mine: False, other: True}


def test_the_feed_window(client, seed):
    live = seed(hours=-1)
    seed(hours=-5)
    seed(hours=24 * 9)
    assert [i["id"] for i in client.get("/v1/matches").json()["items"]] == [live]
    assert len(client.get("/v1/matches?days=14").json()["items"]) == 2


def test_stats_count_right_and_wrong_picks(client, seed):
    seed(hours=-30, result="H", probs=(0.7, 0.2, 0.1))
    seed(hours=-30, result="A")
    seed(hours=-30, result="A", probs=(float("inf"), 0.3, 0.2))  # unusable: not counted
    body = client.get("/v1/matches/stats").json()
    assert (body["settled"], body["correct"]) == (2, 1)
    assert body["by_league"][0]["display_name"] == "Premier League"
    assert body["by_confidence"][0] == {"level": "high", "settled": 1, "correct": 1}


def test_stats_periods_bucket_by_kickoff(client, seed):
    seed(hours=-30, result="H")
    seed(hours=-24 * 20, result="A")
    week, month, season = client.get("/v1/matches/stats").json()["periods"]
    assert (week["key"], week["settled"], week["correct"]) == ("7d", 1, 1)
    assert [b["settled"] for b in week["bars"]] == [0, 0, 0, 0, 0, 1, 0]
    assert (month["settled"], month["correct"], len(month["bars"])) == (2, 1, 8)
    assert season["key"] == "season"


def test_a_day_holds_finished_and_coming_matches(client, seed):
    now = datetime.now(timezone.utc)
    old, soon = seed(hours=-6, result="H"), seed(hours=6)
    seed(hours=20)
    start = {"start": (now - timedelta(hours=12)).isoformat()}
    items = client.get("/v1/matches/day", params=start).json()["items"]
    assert [i["id"] for i in items] == [old, soon]
    for bad in ("2026-01-01T00:00:00", "9999-12-31T12:00:00Z", "x"):
        r = client.get("/v1/matches/day", params={"start": bad})
        assert r.status_code == 422


def test_an_open_match_carries_recent_form_from_each_side(client, seed, auth_headers):
    for hours in (-24 * 9, -24 * 8):  # Arsenal beat Chelsea 1-0 twice
        seed(hours=hours, result="H")
    url = f"/v1/matches/{seed()}"
    assert "form" not in client.get(url).json()  # locked for a visitor
    body = client.get(url, headers=auth_headers("pro")).json()
    assert body["form"] == {"home_team": ["W", "W"], "away_team": ["L", "L"]}
    assert body["updated_at"]


def test_pick_change_withdraw_and_score(client, seed, auth_headers):
    h, pid = auth_headers("free"), seed()
    url = f"/v1/me/picks/{pid}"
    assert client.put(url, json={"outcome": "H"}, headers=h).json()["points"] == 20
    assert client.put(url, json={"outcome": "A"}, headers=h).json()["points"] == 50
    [item] = client.get("/v1/me/picks", headers=h).json()["items"]
    assert item["outcome"] == "A" and item["match"]["id"] == pid
    assert client.get("/v1/leaderboard").json()["items"] == []  # nothing settled yet
    assert client.delete(url, headers=h).status_code == 204
    assert client.get("/v1/me/picks", headers=h).json()["items"] == []

    client.put(url, json={"outcome": "A"}, headers=h)
    _settle(client, pid, "A")
    [row] = client.get("/v1/leaderboard", headers=h).json()["items"]
    assert (row["rank"], row["you"], row["points"], row["streak"]) == (1, True, 50, 1)
    assert set(row) == {
        "rank", "name", "you", "points", "settled", "correct", "accuracy", "streak",
    }  # fmt: skip
    assert client.get("/v1/leaderboard").json()["items"][0]["you"] is False


def test_points_round_half_up_like_the_ui():
    from types import SimpleNamespace

    from src.api.routers.picks import points

    p = SimpleNamespace(home_prob=0.16, draw_prob=0.34, away_prob=0.5)
    assert points(p, "H") == 63  # 62.5


def test_picks_are_refused_after_kickoff_and_on_locked_leagues(
    client, seed, auth_headers
):
    h, pick = auth_headers("free"), {"outcome": "H"}
    started = client.put(f"/v1/me/picks/{seed(hours=-1)}", json=pick, headers=h)
    assert (started.status_code, started.json()["detail"]["error"]) == (
        409,
        "match_started",
    )
    locked = seed(league="soccer_italy_serie_a")
    assert client.put(f"/v1/me/picks/{locked}", json=pick, headers=h).status_code == 402
    bad = client.put(f"/v1/me/picks/{seed()}", json={"outcome": "X"}, headers=h)
    assert bad.status_code == 422


def test_a_pick_cannot_be_withdrawn_after_kickoff(client, seed, auth_headers):
    h, pid = auth_headers("free"), seed()
    client.put(f"/v1/me/picks/{pid}", json={"outcome": "D"}, headers=h)
    with client.test_sessionmaker() as s:
        s.get(Prediction, pid).kickoff = datetime(2020, 1, 1)
        s.commit()
    assert client.delete(f"/v1/me/picks/{pid}", headers=h).status_code == 409


def test_the_feed_is_rate_limited(client, monkeypatch):
    monkeypatch.setattr(config, "WEB_RATE_LIMIT", 2)
    codes = [client.get("/v1/matches").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
