"""numpy scalars must never reach a database write.

psycopg2 renders ``np.float64(2.5)`` as the text ``np.float64(2.5)`` and Postgres
fails with 'schema "np" does not exist'. SQLite (the test DB) accepts it — and
SQLAlchemy's SQLite Float type even converts it to a float on the way — so a
cursor-level check can't see the bug there. These tests guard at the ORM layer
instead: a ``before_flush`` hook rejects any numpy value set on a mapped column.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine, event, inspect, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.models import Base, Match, Prediction, TeamRating
from src.numeric import py_float
from src.poisson_model import GoalEngine


@pytest.fixture()
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        eng, tables=[Match.__table__, Prediction.__table__, TeamRating.__table__]
    )
    return eng


def _reject_numpy(session, flush_context, instances) -> None:
    for obj in list(session.new) + list(session.dirty):
        for attr in inspect(obj).mapper.column_attrs:
            value = getattr(obj, attr.key)
            assert not isinstance(
                value, np.generic
            ), f"numpy value on {type(obj).__name__}.{attr.key}: {value!r}"


def guarded(engine) -> Session:
    """A Session that refuses to flush numpy values."""
    session = Session(engine)
    event.listen(session, "before_flush", _reject_numpy)
    return session


# --- the failure mode, without a database ------------------------------------------


def test_psycopg2_renders_numpy_scalars_as_sql_text_py_float_fixes_it() -> None:
    from psycopg2.extensions import adapt

    sql = adapt(np.float64(2.5)).getquoted()
    if sql != b"2.5":  # numpy >= 2: the bug this module guards against
        assert b"np.float64" in sql
    assert adapt(py_float(np.float64(2.5))).getquoted() == b"2.5"
    assert py_float(None) is None


def test_the_guard_actually_catches_a_numpy_write(engine) -> None:
    with guarded(engine) as session:
        session.add(TeamRating(team_name="X", attack_strength=np.float64(1.5)))
        with pytest.raises(AssertionError, match="numpy value"):
            session.commit()


# --- the two places model output is written -----------------------------------------


def test_save_parameters_writes_plain_floats(engine) -> None:
    ge = GoalEngine()
    ge.teams = ["Arsenal", "Chelsea"]
    ge.attack_params = {"Arsenal": np.float64(0.31), "Chelsea": np.float64(-0.31)}
    ge.defence_params = {"Arsenal": np.float64(-0.1), "Chelsea": np.float64(0.1)}

    with guarded(engine) as session:
        ge._save_parameters(session)
        rows = {r.team_name: r for r in session.scalars(select(TeamRating))}

    assert rows["Arsenal"].attack_strength == pytest.approx(0.31)
    assert rows["Chelsea"].defense_strength == pytest.approx(0.1)


def test_a_real_fit_saves_without_numpy_values(engine) -> None:
    """The path that broke on Postgres: optimiser output -> TeamRating."""
    teams = ["A", "B", "C", "D"]
    start = datetime(2026, 1, 1)
    with guarded(engine) as session:
        n = 0
        for rnd in range(3):
            for i, home in enumerate(teams):
                away = teams[(i + 1 + rnd) % 4]
                n += 1
                session.add(
                    Match(
                        id=f"m{n}", date=start + timedelta(days=n),
                        home_team=home, away_team=away,
                        home_score=(n % 3), away_score=((n + 1) % 2), status="completed",
                    )  # fmt: skip
                )
        session.commit()

        ge = GoalEngine()
        ge.fit_from_matches(session)
        saved = session.scalars(select(TeamRating)).all()

    assert len(ge.teams) == 4
    assert len(saved) == 4 and all(isinstance(r.attack_strength, float) for r in saved)


def test_upsert_prediction_writes_plain_floats(engine) -> None:
    import main

    with guarded(engine) as session:
        match = Match(
            id="m", date=datetime.now() + timedelta(days=3), home_team="A", away_team="B",
            status="scheduled", sport_key="soccer_epl",
        )  # fmt: skip
        session.add(match)
        session.flush()
        n = np.float64
        main._upsert_prediction(
            session, match,
            probs={"H": n(0.5), "D": n(0.3), "A": n(0.2)},
            market={"H": n(2.0), "D": n(3.5), "A": n(5.0)},
            fair_probs={"H": n(0.48), "D": n(0.3), "A": None},
            edges={"H": n(0.02), "D": n(0.0), "A": None},
            recommended_side="H", stake_percent=n(2.5),
        )  # fmt: skip
        session.commit()
        pred = session.scalars(select(Prediction)).one()

    assert pred.home_prob == pytest.approx(0.5) and pred.fair_away is None
    assert pred.recommended_stake_percent == pytest.approx(2.5)
    assert pred.recommended_selection == "H"
