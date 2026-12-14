"""MODEL_PATH serving (Elo default, Dixon-Coles challenger) and the deterministic Elo rebuild."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import predictor
from src.backfill import rebuild_elo_ratings
from src.models import Base, Match, Prediction, Team, TeamRating
from src.poisson_model import GoalEngine
from src.predict import get_model_probabilities

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        eng,
        tables=[
            Team.__table__,
            Match.__table__,
            TeamRating.__table__,
            Prediction.__table__,
        ],
    )
    with Session(eng) as s:
        yield s


def _match(mid, day, home, away, hs, as_, status="completed"):
    return Match(id=mid, date=datetime(2026, 1, 1) + timedelta(days=day), home_team=home,
                 away_team=away, home_score=hs, away_score=as_, status=status)  # fmt: skip


MATCHES = [
    ("m1", 0, "A", "B", 2, 0), ("m2", 0, "C", "D", 1, 1), ("m3", 7, "A", "C", 0, 1),
    ("m4", 7, "B", "D", 3, 1), ("m5", 14, "D", "A", 2, 2), ("m6", 14, "C", "B", 0, 4),
]  # fmt: skip


def _ratings(session) -> dict:
    return {r.team_name: r.elo_rating for r in session.scalars(select(TeamRating))}


# --- predictor --------------------------------------------------------------------


def test_the_elo_path_serves_predict_py_probabilities(session, monkeypatch) -> None:
    monkeypatch.setattr(
        "src.config.MODEL_TEMPERATURE", 1.0
    )  # compare against the raw model
    session.add_all([TeamRating(team_name="Arsenal", elo_rating=1600.0),
                     TeamRating(team_name="Chelsea", elo_rating=1500.0)])  # fmt: skip
    session.commit()

    fc = predictor.predict(session, "Arsenal", "Chelsea")
    ph, pd_, pa, _ = get_model_probabilities(session, "Arsenal", "Chelsea")

    assert (fc.p_home, fc.p_draw, fc.p_away) == pytest.approx((ph, pd_, pa))
    assert fc.p_home + fc.p_draw + fc.p_away == pytest.approx(1.0)
    assert fc.matrix.shape == (6, 6) and fc.matrix.sum() == pytest.approx(1.0)
    assert fc.features_applied is False and fc.p_home > fc.p_away


class _SpyEngine:
    def __init__(self):
        self.calls = []

    def predict_match(self, home, away, session=None, kickoff=None, use_features=True):
        self.calls.append(use_features)
        return np.full((6, 6), 1 / 36), 0.4, 0.3, 0.3, 0.5, 0.5


@pytest.mark.parametrize(
    "flag, kickoff, expected",
    [
        (False, datetime(2026, 1, 1), False),
        (True, datetime(2026, 1, 1), True),
        (True, None, False),
    ],
)
def test_the_dc_path_applies_features_only_when_enabled_and_kickoff_known(
    session, monkeypatch, flag, kickoff, expected
) -> None:
    monkeypatch.setattr("src.config.MODEL_PATH", "dc")
    monkeypatch.setattr("src.config.FEATURES_ENABLED", flag)
    spy = _SpyEngine()

    fc = predictor.predict(session, "A", "B", kickoff, spy)

    assert spy.calls == [expected] and fc.features_applied is expected


def test_the_dc_path_needs_an_engine(session, monkeypatch) -> None:
    monkeypatch.setattr("src.config.MODEL_PATH", "dc")
    with pytest.raises(ValueError):
        predictor.predict(session, "A", "B")


def test_launch_defaults_are_elo_with_features_off() -> None:
    from src import config

    assert (config.MODEL_PATH, config.FEATURES_ENABLED) == ("elo", False)


def test_an_unknown_model_path_stops_the_app_at_import() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import src.config"], cwd=ROOT, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "MODEL_PATH": "bogus", "HOME": str(Path.home())},
    )  # fmt: skip
    assert proc.returncode != 0 and "MODEL_PATH" in proc.stderr


# --- Elo rebuild ------------------------------------------------------------------


def test_rebuilding_elo_twice_gives_identical_ratings(session) -> None:
    session.add_all([_match(*m) for m in MATCHES])
    session.commit()

    first_count = rebuild_elo_ratings(session)
    session.commit()
    first = _ratings(session)
    second_count = rebuild_elo_ratings(session)
    session.commit()

    assert first_count == second_count == 4
    assert _ratings(session) == first
    assert (
        first["A"] != 1500.0 and abs(sum(first.values()) - 4 * 1500.0) < 1e-9
    )  # zero-sum


def test_elo_does_not_depend_on_insertion_order(session) -> None:
    session.add_all([_match(*m) for m in MATCHES])
    session.commit()
    rebuild_elo_ratings(session)
    session.commit()
    expected = _ratings(session)

    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[Match.__table__, TeamRating.__table__])
    with Session(eng) as other:
        other.add_all([_match(*m) for m in reversed(MATCHES)])
        other.commit()
        rebuild_elo_ratings(other)
        other.commit()
        assert _ratings(other) == expected


def test_elo_replays_every_completed_match_and_ignores_the_rest(session) -> None:
    session.add_all([_match(*m) for m in MATCHES])
    session.add(_match("future", 30, "A", "B", None, None, status="scheduled"))
    session.commit()
    rebuild_elo_ratings(session)
    session.commit()
    before = _ratings(session)

    session.add(_match("new", 21, "A", "D", 5, 0))  # a newly finished match
    session.commit()
    rebuild_elo_ratings(session)
    session.commit()

    assert _ratings(session)["A"] > before["A"] and _ratings(session)["D"] < before["D"]


def test_rebuild_with_no_completed_matches_rates_nobody(session) -> None:
    session.add(_match("future", 30, "A", "B", None, None, status="scheduled"))
    session.commit()
    assert rebuild_elo_ratings(session) == 0


# --- API in the default (elo) mode -----------------------------------------------


def test_predict_works_on_the_elo_path_without_any_fit(client, auth_headers) -> None:
    resp = client.post(
        "/predict",
        json={"home_team": "Arsenal", "away_team": "Chelsea"},
        headers=auth_headers("pro"),
    )

    assert resp.status_code == 200
    body = resp.json()
    assert (
        body["model_version"] == "elo-poisson-v1" and body["features_applied"] is False
    )
    assert body["p_home"] + body["p_draw"] + body["p_away"] == pytest.approx(
        1.0, abs=1e-4
    )


def test_startup_does_not_fit_dixon_coles_on_the_elo_path(
    client, auth_headers, monkeypatch
) -> None:
    from src.api import app

    def must_not_fit(self, session):
        raise AssertionError("Dixon-Coles was fitted although MODEL_PATH=elo")

    monkeypatch.setattr(GoalEngine, "fit_from_matches", must_not_fit)
    headers = auth_headers("pro")
    with TestClient(app) as booted:
        assert booted.get("/healthz").status_code == 200
        assert (
            booted.post(
                "/predict", json={"home_team": "A", "away_team": "B"}, headers=headers
            ).status_code
            == 200
        )


def test_refit_rebuilds_the_elo_ratings_on_the_elo_path(client, auth_headers) -> None:
    with client.test_sessionmaker() as s:
        s.add_all([_match(*m) for m in MATCHES])
        s.commit()

    resp = client.post("/model/refit", headers=auth_headers("operator"))

    assert resp.status_code == 200 and resp.json()["teams_fitted"] == 4
    with client.test_sessionmaker() as s:
        assert len(_ratings(s)) == 4


def test_refit_with_no_completed_matches_is_422_on_the_elo_path(
    client, auth_headers
) -> None:
    assert (
        client.post("/model/refit", headers=auth_headers("operator")).status_code == 422
    )
