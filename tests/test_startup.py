"""The API must boot, and keep serving stored predictions, when the model fit fails."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import ProgrammingError

from src.poisson_model import GoalEngine


def _seed_settled_prediction(client) -> int:
    from src.models import Match, Prediction

    kickoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=48)
    with client.test_sessionmaker() as session:
        match_id = str(uuid.uuid4())
        session.add(
            Match(
                id=match_id, date=kickoff, home_team="Home", away_team="Away",
                status="completed", home_score=2, away_score=1, sport_key="soccer_epl",
            )  # fmt: skip
        )
        pred = Prediction(
            match_id=match_id, kickoff=kickoff, league="soccer_epl",
            home_prob=0.5, draw_prob=0.3, away_prob=0.2,
            recommended_selection="H", actual_outcome="H", was_win=True,
            result_settled=True, settled_at=kickoff,
        )  # fmt: skip
        session.add(pred)
        session.commit()
        return pred.id


def _fit_dies_halfway(self, session):
    # What the numpy bug did: parameters set, then the DB write raised.
    self.teams = ["Home", "Away"]
    self.attack_params = {"Home": 0.1, "Away": -0.1}
    raise ProgrammingError(
        "UPDATE team_ratings SET attack_strength=np.float64(0.1)",
        {},
        Exception('schema "np"'),
    )


@pytest.mark.parametrize(
    "fit",
    [
        _fit_dies_halfway,
        lambda self, session: (_ for _ in ()).throw(
            RuntimeError("no completed matches")
        ),
        lambda self, session: (_ for _ in ()).throw(ValueError("optimiser blew up")),
    ],
    ids=["db-error-after-partial-fit", "empty-database", "unexpected-error"],
)
def test_app_boots_and_serves_stored_predictions_when_the_fit_fails(
    client, auth_headers, monkeypatch, fit
) -> None:
    from src.api import app

    monkeypatch.setattr(GoalEngine, "fit_from_matches", fit)
    _seed_settled_prediction(client)
    free, pro = auth_headers("free"), auth_headers("pro")

    with TestClient(app) as booted:  # runs the real lifespan
        assert booted.get("/healthz").status_code == 200

        history = booted.get("/history", headers=free)
        assert history.status_code == 200
        assert len(history.json()["items"]) == 1
        assert booted.get("/upcoming", headers=free).status_code == 200

        predict = booted.post(
            "/predict", json={"home_team": "Home", "away_team": "Away"}, headers=pro
        )
        assert predict.status_code == 503
        assert "model not ready" in predict.json()["detail"].lower()


def test_a_failed_fit_is_logged_as_an_error_with_the_traceback(
    client, monkeypatch, caplog
) -> None:
    from src.api import app

    monkeypatch.setattr(GoalEngine, "fit_from_matches", _fit_dies_halfway)
    with caplog.at_level(logging.ERROR):
        with TestClient(app):
            pass

    records = [r for r in caplog.records if "fit FAILED" in r.getMessage()]
    assert len(records) == 1 and records[0].exc_info is not None


def test_a_half_fitted_engine_is_discarded(client, monkeypatch) -> None:
    from src.api import app

    monkeypatch.setattr(GoalEngine, "fit_from_matches", _fit_dies_halfway)
    with TestClient(app):
        assert (
            app.state.goal_engine.teams == []
        )  # not the 2 teams set before the failure


def test_a_failed_optimisation_leaves_the_engine_unfitted(monkeypatch) -> None:
    """minimize() reporting failure used to leave `teams` set with no parameters."""
    from types import SimpleNamespace

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from src.models import Base, Match

    eng = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(eng, tables=[Match.__table__])
    with Session(eng) as session:
        session.add(
            Match(id="m", date=datetime(2026, 1, 1), home_team="A", away_team="B",
                  home_score=1, away_score=0, status="completed")
        )  # fmt: skip
        session.commit()
        monkeypatch.setattr(
            "src.poisson_model.minimize",
            lambda *a, **k: SimpleNamespace(success=False, message="diverged"),
        )
        ge = GoalEngine()
        ge.fit_from_matches(session)

    assert ge.teams == []


@pytest.fixture(autouse=True)
def _dixon_coles_path(monkeypatch):
    """These tests are about the Dixon-Coles challenger (MODEL_PATH=dc)."""
    monkeypatch.setattr("src.config.MODEL_PATH", "dc")
