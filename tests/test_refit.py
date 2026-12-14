"""POST /model/refit: a failed refit keeps the previous engine and answers 503."""

from __future__ import annotations

import logging

import pytest

from src.poisson_model import GoalEngine


def _engine(*teams: str) -> GoalEngine:
    ge = GoalEngine()
    ge.teams = list(teams)
    return ge


def _fit_sets_teams(self, session) -> None:
    self.teams = ["A", "B", "C"]
    self.attack_params = {t: 0.0 for t in self.teams}
    self.defence_params = {t: 0.0 for t in self.teams}


def test_a_failed_refit_returns_503_and_keeps_the_previous_engine(
    client, auth_headers, monkeypatch, caplog
) -> None:
    previous = _engine("Old1", "Old2")
    client.app.state.goal_engine = previous

    def exploding_fit(self, session):
        self.teams = ["half", "fitted"]  # parameters set, then the failure
        raise ValueError("optimiser blew up")

    monkeypatch.setattr(GoalEngine, "fit_from_matches", exploding_fit)
    with caplog.at_level(logging.ERROR):
        resp = client.post("/model/refit", headers=auth_headers("operator"))

    assert resp.status_code == 503
    assert "refit failed" in resp.json()["detail"].lower()
    assert client.app.state.goal_engine is previous
    assert previous.teams == ["Old1", "Old2"]
    assert any(r.exc_info for r in caplog.records if "refit FAILED" in r.getMessage())


def test_a_refit_with_no_data_is_still_422_and_keeps_the_engine(
    client, auth_headers, monkeypatch
) -> None:
    previous = _engine("Old1")
    client.app.state.goal_engine = previous

    def no_data(self, session):
        raise RuntimeError("no completed matches")

    monkeypatch.setattr(GoalEngine, "fit_from_matches", no_data)
    resp = client.post("/model/refit", headers=auth_headers("operator"))

    assert resp.status_code == 422
    assert client.app.state.goal_engine is previous


def test_a_successful_refit_swaps_in_the_new_engine(
    client, auth_headers, monkeypatch
) -> None:
    previous = _engine("Old1")
    client.app.state.goal_engine = previous
    monkeypatch.setattr(GoalEngine, "fit_from_matches", _fit_sets_teams)

    resp = client.post("/model/refit", headers=auth_headers("operator"))

    assert resp.status_code == 200 and resp.json()["teams_fitted"] == 3
    assert client.app.state.goal_engine is not previous
    assert client.app.state.goal_engine.teams == ["A", "B", "C"]


@pytest.fixture(autouse=True)
def _dixon_coles_path(monkeypatch):
    """These tests are about the Dixon-Coles challenger (MODEL_PATH=dc)."""
    monkeypatch.setattr("src.config.MODEL_PATH", "dc")
