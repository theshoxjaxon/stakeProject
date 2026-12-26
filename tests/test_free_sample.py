"""Who opens what: free = a few matches per 48 hours, pro = three leagues, max = all."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src import config
from src.billing import sample
from src.models import Match, Prediction

REAL_WINDOW_OF = sample.window_of
SERIE_A = "soccer_italy_serie_a"
START = datetime.fromtimestamp(10_000 * sample.WINDOW_SECONDS, timezone.utc)


@pytest.fixture()
def seed(client):
    def _seed(kickoff, league="soccer_epl", result=None):
        kickoff = kickoff.astimezone(timezone.utc).replace(tzinfo=None)
        with client.test_sessionmaker() as s:
            mid = str(uuid.uuid4())
            s.add(Match(id=mid, date=kickoff, home_team="Arsenal", away_team="Chelsea",
                        status="completed" if result else "scheduled", sport_key=league,
                        home_score=1 if result else None,
                        away_score=0 if result else None))  # fmt: skip
            p = Prediction(match_id=mid, kickoff=kickoff, league=league, home_prob=0.5,
                           draw_prob=0.3, away_prob=0.2, result_settled=bool(result),
                           actual_outcome=result)  # fmt: skip
            s.add(p)
            s.commit()
            return mid, p.id

    return _seed


def test_each_window_opens_its_first_matches_and_only_once_it_starts(
    client, seed, monkeypatch
):
    monkeypatch.setattr(sample, "window_of", REAL_WINDOW_OF)
    now = START + timedelta(hours=1)
    before = [seed(START - timedelta(hours=h), result="H")[0] for h in (1, 2, 3, 4, 5)]
    during = [seed(START + timedelta(hours=h))[0] for h in range(6)]
    seed(START + timedelta(hours=48))  # the next window: not open yet
    seed(START, league=SERIE_A)  # not one of the core leagues

    with client.test_sessionmaker() as s:
        opened = sample.free_sample(s, now)
        finished = sample.free_sample(s, now, settled_only=True)

    n = config.FREE_MATCHES
    assert 3 <= n <= 5
    assert opened == set(before[-n:]) | set(during[:n])
    assert finished == set(before[-n:])


def test_free_sees_the_sample_and_nothing_about_other_results(
    client, seed, auth_headers
):
    now = datetime.now(timezone.utc)
    ids = [seed(now - timedelta(hours=30 - h), result="H")[1] for h in range(6)]
    free = auth_headers("free")

    history = client.get("/v1/matches/history", headers=free).json()["items"]
    assert {r["id"] for r in history} == set(ids[: config.FREE_MATCHES])
    assert all(r["score"] and r["result"] == "H" for r in history)

    hidden = client.get(f"/v1/matches/{ids[-1]}", headers=free).json()
    assert hidden["locked"] and hidden["required_plan"] == "pro"
    for field in ("score", "result", "prediction_correct", "probabilities"):
        assert hidden[field] is None, field
    assert "form" not in hidden
    assert client.get(f"/v1/matches/{ids[-1]}/info", headers=free).status_code == 402


@pytest.mark.parametrize(
    "plan, league, needs",
    [
        ("pro", "soccer_epl", None),
        ("pro", "soccer_spain_la_liga", None),
        ("pro", "soccer_germany_bundesliga", None),
        ("pro", SERIE_A, "max"),
        ("max", SERIE_A, None),
        ("free", SERIE_A, "max"),
    ],
)
def test_leagues_by_plan(client, seed, auth_headers, plan, league, needs):
    now = datetime.now(timezone.utc)
    seed(now + timedelta(hours=3), league=league)
    seed(now - timedelta(hours=30), league=league, result="H")
    headers = auth_headers(plan)
    [row] = client.get("/v1/matches", headers=headers).json()["items"]
    assert (row["locked"], row["required_plan"]) == (needs is not None, needs)
    history = client.get("/v1/matches/history", headers=headers).json()["items"]
    assert len(history) == (0 if needs else 1)


def test_the_result_of_your_own_pick_is_yours_even_if_the_match_is_locked_now(
    client, seed, auth_headers, monkeypatch
):
    _, pid = seed(datetime.now(timezone.utc) + timedelta(hours=3))
    free = auth_headers("free")
    client.put(f"/v1/me/picks/{pid}", json={"outcome": "H"}, headers=free)
    with client.test_sessionmaker() as s:
        p = s.get(Prediction, pid)
        p.result_settled, p.actual_outcome = True, "H"
        s.commit()
    monkeypatch.setattr(config, "FREE_MATCHES", 0)

    [item] = client.get("/v1/me/picks", headers=free).json()["items"]
    assert item["match"]["locked"] and item["match"]["result"] == "H"
    assert item["match"]["probabilities"] is None


def test_predict_does_not_hand_out_leagues_the_plan_does_not_cover(
    client, seed, auth_headers
):
    seed(datetime.now(timezone.utc), league=SERIE_A)  # Arsenal - Chelsea, "Serie A"
    pro = auth_headers("pro")
    body = {"home_team": "Arsenal", "away_team": "Chelsea"}
    assert client.post("/predict", json=body, headers=pro).status_code == 402
    assert (
        client.post("/predict", json=body, headers=auth_headers("max")).status_code
        == 200
    )
    seed(datetime.now(timezone.utc))  # both also play in the Premier League
    assert client.post("/predict", json=body, headers=pro).status_code == 200
