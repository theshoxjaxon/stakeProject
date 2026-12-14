"""Non-finite model output is "no prediction": never stored, never served as a pick.

Covers the pipeline guard in main.py (log + skip + clean the stale row) and the
serializer rule (null picks, reason 'invalid_probabilities'). The /model/refit
fallback lives in test_refit.py.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import config
from src.api.serializers import INVALID_PROBABILITIES
from tests.serialize_helper import serialize_prediction
from src.models import Base, Match, Odds, Prediction
from src.poisson_model import GoalEngine

NAN = float("nan")
# SQLite stores NaN as NULL (Postgres keeps NaN); inf is the non-finite value both can store.
STALE = float("inf")


# --- serializer --------------------------------------------------------------------


def _row(home=NAN, draw=NAN, away=NAN, *, settled=False, outcome=None):
    match = SimpleNamespace(
        home_team="Nottingham Forest", away_team="Everton",
        home_score=1 if settled else None, away_score=0 if settled else None,
    )  # fmt: skip
    return SimpleNamespace(
        id=1, match_id="m", match=match, league="soccer_epl",
        kickoff=datetime.now(timezone.utc) - timedelta(days=3),
        home_prob=home, draw_prob=draw, away_prob=away,
        fair_home=2.0, fair_draw=3.0, fair_away=4.0,
        edge_home=NAN, edge_draw=NAN, edge_away=NAN,
        recommended_selection=None, recommended_stake_percent=0.0,
        actual_outcome=outcome, result_settled=settled,
        was_win=None, profit=0.0, settled_at=None,
    )  # fmt: skip


@pytest.mark.parametrize("plan", ["free", "pro", "max"])
@pytest.mark.parametrize(
    "probs",
    [
        (NAN, NAN, NAN),
        (0.4, NAN, 0.3),
        (float("inf"), 0.3, 0.3),
        (None, None, None),
    ],
    ids=["all-nan", "one-nan", "inf", "missing"],
)
def test_a_non_finite_row_is_no_prediction_on_every_tier(plan, probs) -> None:
    out = serialize_prediction(_row(*probs), plan=plan)

    assert out["probabilities"] is None
    assert out["predicted_outcome"] is None
    assert out["predicted_probability"] is None
    assert out["prediction_correct"] is None
    assert out["unavailable_reason"] == INVALID_PROBABILITIES


def test_a_settled_non_finite_row_still_reports_the_real_result_but_no_pick() -> None:
    out = serialize_prediction(_row(settled=True, outcome="H"), plan="pro")

    assert out["result"] == "H" and out["score"] == {"home": 1, "away": 0}
    assert out["predicted_outcome"] is None and out["prediction_correct"] is None


def test_betting_fields_of_a_non_finite_row_are_null_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", True)
    out = serialize_prediction(_row(), plan="pro")

    assert out["fair_probabilities"] is None and out["edge_percent"] is None
    assert out["recommended_selection"] is None and out["kelly_stake_percent"] is None


def test_a_finite_row_is_unchanged_and_has_no_reason() -> None:
    out = serialize_prediction(_row(0.5, 0.3, 0.2), plan="pro")

    assert out["unavailable_reason"] is None
    assert out["predicted_outcome"] == "H" and out["predicted_probability"] == 0.5


def test_a_plan_delay_is_not_reported_as_an_invalid_prediction(monkeypatch) -> None:
    monkeypatch.setitem(config.ENTITLEMENTS["free"], "delay_hours", 24)
    fresh = _row(0.5, 0.3, 0.2)
    fresh.kickoff = datetime.now(timezone.utc) + timedelta(hours=2)
    out = serialize_prediction(fresh, plan="free")

    assert out["delayed"] is True and out["unavailable_reason"] is None


# --- pipeline ---------------------------------------------------------------------


@pytest.fixture()
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    return eng


def _seed(session, key, *, prob=None):
    kickoff = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=2)
    session.add(
        Match(id=key, date=kickoff, home_team=f"{key}-home", away_team=f"{key}-away",
              status="scheduled", sport_key="soccer_epl")
    )  # fmt: skip
    session.add(
        Odds(match_id=key, bookmaker="b", h_odds=2.0, d_odds=3.4, a_odds=3.6,
             timestamp=datetime.now(timezone.utc).replace(tzinfo=None))
    )  # fmt: skip
    if prob is not None:
        session.add(
            Prediction(match_id=key, kickoff=kickoff, league="soccer_epl",
                       home_prob=prob, draw_prob=prob, away_prob=prob)
        )  # fmt: skip


def _run_pipeline(monkeypatch, engine, nan_for, path="dc", now=None, min_matches=0):
    import main

    def predict_match(self, home, away, session=None, kickoff=None, use_features=True):
        if home.startswith(nan_for):
            return np.full((6, 6), np.nan), NAN, NAN, NAN, NAN, NAN
        return np.full((6, 6), 1 / 36), 0.4, 0.3, 0.3, 0.5, 0.5

    monkeypatch.setattr("src.config.MODEL_PATH", path)
    monkeypatch.setattr("src.config.MIN_TEAM_MATCHES", min_matches)
    if now is not None:
        monkeypatch.setattr(main, "utc_now", lambda: now)
    monkeypatch.setattr(main, "init_db", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "get_engine", lambda *_a, **_k: engine)
    monkeypatch.setattr(main, "_db_is_empty", lambda: False)
    monkeypatch.setattr(main, "run_settle_cycle", lambda *_a, **_k: {})
    monkeypatch.setattr(main, "advisor_enabled", lambda: False)
    monkeypatch.setattr(
        main, "run_update_cycle",
        lambda: dict(matches_processed=0, odds_inserted=0, odds_updated=0,
                     sports_skipped_cache=0, sports_processed=0),
    )  # fmt: skip
    if path == "dc":
        monkeypatch.setattr(GoalEngine, "fit_from_matches", lambda self, session: None)
        monkeypatch.setattr(GoalEngine, "predict_match", predict_match)
    else:  # the real Elo model; Dixon-Coles must not be touched

        def must_not_fit(self, session):
            raise AssertionError("Dixon-Coles was fitted on the Elo path")

        monkeypatch.setattr(GoalEngine, "fit_from_matches", must_not_fit)
    main.run_pipeline()


def test_the_pipeline_skips_a_non_finite_match_stores_the_rest_and_logs(
    engine, monkeypatch, caplog
) -> None:
    with Session(engine) as session:
        _seed(session, "bad")
        _seed(session, "good")
        session.commit()

    with caplog.at_level(logging.WARNING):
        _run_pipeline(monkeypatch, engine, nan_for="bad")

    with Session(engine) as session:
        stored = {p.match_id: p for p in session.scalars(select(Prediction))}
    assert set(stored) == {"good"}
    assert stored["good"].home_prob == pytest.approx(0.4)
    assert any(
        "non-finite" in r.getMessage() and "bad" in r.getMessage()
        for r in caplog.records
    )


def test_the_pipeline_removes_the_stale_non_finite_row_it_finds(
    engine, monkeypatch, caplog
) -> None:
    """The existing bad row is cleaned by the pipeline itself, not by hand."""
    with Session(engine) as session:
        _seed(session, "bad", prob=STALE)
        _seed(session, "good", prob=0.2)
        session.commit()

    with caplog.at_level(logging.WARNING):
        _run_pipeline(monkeypatch, engine, nan_for="bad")

    with Session(engine) as session:
        rows = {p.match_id: p for p in session.scalars(select(Prediction))}
    assert set(rows) == {"good"}
    assert rows["good"].home_prob == pytest.approx(0.4)  # updated in place, not NaN
    assert any(
        "stale stored prediction was removed" in r.getMessage() for r in caplog.records
    )


def test_the_pipeline_never_deletes_a_settled_prediction(engine, monkeypatch) -> None:
    with Session(engine) as session:
        _seed(session, "bad", prob=STALE)
        session.flush()
        session.execute(
            Prediction.__table__.update().values(
                result_settled=True, actual_outcome="H", was_win=True
            )
        )
        session.commit()

    _run_pipeline(monkeypatch, engine, nan_for="bad")

    with Session(engine) as session:
        assert session.scalar(select(Prediction.id).where(Prediction.match_id == "bad"))


def test_a_run_that_crosses_kickoff_leaves_that_prediction_untouched(
    engine, monkeypatch
) -> None:
    """The match was upcoming when the run began; by the time the loop reaches it, it has started."""
    with Session(engine) as session:
        _seed(session, "late", prob=0.2)
        session.commit()
    after_kickoff = datetime.now(timezone.utc) + timedelta(days=3)

    _run_pipeline(monkeypatch, engine, nan_for="zzz", now=after_kickoff)

    with Session(engine) as session:
        row = session.scalars(select(Prediction)).one()
    assert (row.home_prob, row.draw_prob, row.away_prob) == (0.2, 0.2, 0.2)


def test_the_elo_pipeline_rebuilds_ratings_then_predicts_without_fitting(
    engine, monkeypatch
) -> None:
    from src.models import TeamRating

    with Session(engine) as session:
        _seed(session, "up")
        played = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=5)
        session.add(Match(id="done", date=played, home_team="up-home", away_team="up-away",
                          home_score=3, away_score=0, status="completed"))  # fmt: skip
        session.commit()

    _run_pipeline(monkeypatch, engine, nan_for="zzz", path="elo")

    with Session(engine) as session:
        ratings = {
            r.team_name: r.elo_rating for r in session.scalars(select(TeamRating))
        }
        pred = session.scalars(select(Prediction)).one()
    assert (
        ratings["up-home"] > 1500.0 > ratings["up-away"]
    )  # rebuilt from the completed match
    assert pred.home_prob > pred.away_prob  # the Elo forecast saw those ratings
    assert pred.home_prob + pred.draw_prob + pred.away_prob == pytest.approx(1.0)


def _complete(session, key, home, away):
    played = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=10)
    session.add(Match(id=key, date=played, home_team=home, away_team=away,
                      home_score=1, away_score=0, status="completed"))  # fmt: skip


def test_a_fixture_with_a_team_below_min_team_matches_is_hidden_and_its_stale_row_removed(
    engine, monkeypatch, caplog
) -> None:
    with Session(engine) as session:
        _seed(session, "ok")
        _seed(session, "thin", prob=0.2)  # a forecast stored by an earlier run
        for i in range(3):
            _complete(session, f"ok{i}", "ok-home", "ok-away")
        _complete(session, "t0", "thin-home", "thin-away")
        session.commit()

    with caplog.at_level(logging.WARNING):
        _run_pipeline(monkeypatch, engine, nan_for="zzz", min_matches=3)

    with Session(engine) as session:
        stored = {p.match_id for p in session.scalars(select(Prediction))}
    assert stored == {"ok"}
    log = caplog.text
    assert "thin-home: 1 completed match(es), hides 1 fixture(s)" in log
    assert "thin-away: 1 completed match(es), hides 1 fixture(s)" in log
    assert "ok-home" not in log


def test_the_pipeline_warns_about_each_drifting_name_and_summarises_it(
    engine, monkeypatch, caplog
) -> None:
    with Session(engine) as session:
        _seed(session, "x")  # teams x-home / x-away: no alias row, no history
        session.commit()

    with caplog.at_level(logging.INFO):
        _run_pipeline(monkeypatch, engine, nan_for="zzz", min_matches=3)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "soccer_epl" in w and "'x-home'" in w and "no alias row" in w for w in warnings
    )
    assert any("soccer_epl" in w and "'x-away'" in w for w in warnings)
    assert any(w.startswith("Team-name drift: 2 Odds API name(s)") for w in warnings)


def test_a_clean_run_reports_no_drift(engine, monkeypatch, caplog) -> None:
    with Session(engine) as session:
        _seed(session, "x")
        session.commit()

    with caplog.at_level(logging.INFO):
        _run_pipeline(monkeypatch, engine, nan_for="zzz", min_matches=0)

    assert "Team-name drift: none." in caplog.text
    assert not [r for r in caplog.records if "no alias row" in r.getMessage()]
