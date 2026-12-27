"""The shots model, the odds average and how the predictor mixes them in."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import predictor
from src.models import Base, Match, Odds
from src.shots_model import ShotsModel, fit_from_files

HEADER = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC\n"


@pytest.fixture()
def session():
    eng = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                        connect_args={"check_same_thread": False})  # fmt: skip
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        yield s


def _played(n: int) -> ShotsModel:
    model = ShotsModel()
    for i in range(n):  # Good outshoots Bad home and away, but every match ends 1-1
        good = np.array([[1, 1], [8, 2], [20, 6], [9, 2]], float)
        if i % 2:
            model.update("Good", "Bad", 2025, good)
        else:
            model.update("Bad", "Good", 2025, good[:, ::-1])
    return model


def test_the_shots_model_favours_the_team_that_shoots_more() -> None:
    p = _played(12).predict("Good", "Bad", date(2026, 3, 1))
    q = _played(12).predict("Bad", "Good", date(2026, 3, 1))
    assert sum(p) == pytest.approx(1.0) and p[0] > p[2] + 0.2
    assert q[2] > p[2]


def test_the_shots_model_is_silent_about_a_team_with_little_history(
    monkeypatch,
) -> None:
    monkeypatch.setattr("src.config.MIN_TEAM_MATCHES", 10)
    assert _played(9).predict("Good", "Bad", date(2026, 3, 1)) is None
    assert _played(12).predict("Good", "Unknown", date(2026, 3, 1)) is None


def test_ratings_shrink_over_the_summer_once() -> None:
    model = _played(12)
    before = model.attack["Good"].copy()
    model.predict("Good", "Bad", date(2026, 8, 1))
    model.predict("Good", "Bad", date(2026, 9, 1))
    assert model.attack["Good"] == pytest.approx(before * 0.85)


def test_files_are_read_with_our_team_names_and_unplayed_or_broken_rows_do_no_harm(
    tmp_path,
) -> None:
    (tmp_path / "E0_2526.csv").write_text(
        HEADER + "E0,16/08/2025,15:00,Man City,Wolves,2,0,18,5,8,1,7,2\n"
        "E0,23/08/2025,15:00,Wolves,Man City,1,1,,x,3,4,5,6\n"
        "E0,30/08/2025,15:00,Man City,Wolves,,,,,,,,\n"
    )
    model = fit_from_files(cache_dir=tmp_path)
    assert dict(model.played) == {"Manchester City": 2, "Wolverhampton Wanderers": 2}
    assert np.isfinite(
        model.features("Manchester City", "Wolverhampton Wanderers", 2025)
    ).all()
    assert not fit_from_files(cache_dir=tmp_path / "none").played


def test_the_blend_mixes_in_shots_then_odds(session, monkeypatch) -> None:
    monkeypatch.setattr("src.config.MODEL_PATH", "blend")
    monkeypatch.setattr("src.config.ODDS_WEIGHT", 0.75)
    base = predictor.predict(session, "A", "B")
    shots, market = (0.6, 0.2, 0.2), (0.2, 0.3, 0.5)

    fc = predictor.predict(session, "A", "B", shots=shots, market=market)
    no_shots = predictor.predict(session, "A", "B", market=market)

    assert fc.p_home == pytest.approx(0.25 * (base.p_home + 0.6) / 2 + 0.75 * 0.2)
    assert no_shots.p_away == pytest.approx(0.25 * base.p_away + 0.75 * 0.5)
    assert fc.p_home + fc.p_draw + fc.p_away == pytest.approx(1.0)


def test_the_elo_path_ignores_shots_and_odds(session, monkeypatch) -> None:
    monkeypatch.setattr("src.config.MODEL_PATH", "elo")
    plain = predictor.predict(session, "A", "B")
    fc = predictor.predict(session, "A", "B", shots=(1, 0, 0), market=(1, 0, 0))
    assert fc.p_home == plain.p_home


def test_the_odds_are_the_average_of_the_last_sync_only(session) -> None:
    from main import _get_latest_odds

    now = datetime(2026, 12, 27, 6, 17)
    session.add(Match(id="m", date=now, home_team="A", away_team="B"))
    for name, home, age in (
        ("a", 2.0, 0),
        ("b", 2.2, 1),
        ("gone", 9.0, 60 * 24),
        ("bad", 0.0, 0),
    ):
        session.add(Odds(match_id="m", bookmaker=name, h_odds=home, d_odds=3.0, a_odds=4.0,
                         timestamp=now - timedelta(minutes=age)))  # fmt: skip
    session.commit()
    assert _get_latest_odds(session, "m") == pytest.approx((2.1, 3.0, 4.0))
    assert _get_latest_odds(session, "other") is None


def test_the_pipeline_stores_the_mixed_forecast(monkeypatch) -> None:
    import main
    from src.models import Prediction
    from src.poisson_model import GoalEngine
    from tests.test_nan_guard import _seed

    eng = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                        connect_args={"check_same_thread": False})  # fmt: skip
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        _seed(s, "x")  # odds 2.0 / 3.4 / 3.6
        s.commit()
    monkeypatch.setattr("src.config.MODEL_PATH", "blend")
    monkeypatch.setattr("src.config.ODDS_WEIGHT", 1.0)
    monkeypatch.setattr("src.config.MIN_TEAM_MATCHES", 0)
    monkeypatch.setattr(main, "init_db", lambda *_: None)
    monkeypatch.setattr(main, "get_engine", lambda *_: eng)
    monkeypatch.setattr(main, "_db_is_empty", lambda: False)
    monkeypatch.setattr(main, "run_settle_cycle", lambda *_a, **_k: {})
    monkeypatch.setattr(main, "advisor_enabled", lambda: False)
    monkeypatch.setattr(GoalEngine, "fit_from_matches", lambda self, session: None)
    monkeypatch.setattr(
        main, "run_update_cycle",
        lambda: dict(matches_processed=0, odds_inserted=0, odds_updated=0,
                     sports_skipped_cache=0, sports_processed=0),
    )  # fmt: skip

    def broken():
        raise ValueError("bad file")

    monkeypatch.setattr(main, "fit_from_files", broken)  # must not stop the run
    main.run_pipeline()

    with Session(eng) as s:
        p = s.query(Prediction).one()
        assert p.home_prob == pytest.approx(p.fair_home)
        assert p.home_prob + p.draw_prob + p.away_prob == pytest.approx(1.0)
