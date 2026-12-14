"""Predictions are frozen at kickoff: nothing the pipeline does can change one afterwards."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.models import Base, Match, Prediction


@pytest.fixture()
def session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[Match.__table__, Prediction.__table__])
    with Session(eng) as s:
        yield s


NOW = datetime(2026, 6, 1, 15, 0)
VALUES = dict(
    probs={"H": 0.5, "D": 0.3, "A": 0.2}, market={"H": 2.0, "D": 3.4, "A": 3.6},
    fair_probs={"H": 0.48, "D": 0.28, "A": 0.24}, edges={"H": 0.02, "D": 0.02, "A": -0.04},
    recommended_side=None, stake_percent=0.0,
)  # fmt: skip


def _prediction_row(session, kickoff, prob=0.2):
    mid = str(uuid.uuid4())
    m = Match(id=mid, date=kickoff, home_team="A", away_team="B", status="scheduled")
    session.add(m)
    session.add(
        Prediction(
            match_id=mid,
            kickoff=kickoff,
            league="x",
            home_prob=prob,
            draw_prob=prob,
            away_prob=prob,
        )
    )
    session.commit()
    return m


@pytest.mark.parametrize("delta_minutes, frozen", [(-1, True), (0, True), (1, False)])
def test_has_kicked_off_includes_the_kickoff_instant(delta_minutes, frozen) -> None:
    import main

    m = SimpleNamespace(date=NOW + timedelta(minutes=delta_minutes))
    assert main._has_kicked_off(m, now=NOW.replace(tzinfo=timezone.utc)) is frozen
    aware = SimpleNamespace(
        date=(NOW + timedelta(minutes=delta_minutes)).replace(tzinfo=timezone.utc)
    )
    assert main._has_kicked_off(aware, now=NOW.replace(tzinfo=timezone.utc)) is frozen


def test_no_prediction_is_written_or_changed_after_kickoff(
    session, monkeypatch
) -> None:
    import main

    monkeypatch.setattr(main, "utc_now", lambda: NOW.replace(tzinfo=timezone.utc))
    started = _prediction_row(session, NOW - timedelta(minutes=5), prob=0.2)
    no_row = Match(
        id="nr",
        date=NOW - timedelta(hours=1),
        home_team="C",
        away_team="D",
        status="scheduled",
    )
    session.add(no_row)
    session.commit()

    assert main._upsert_prediction(session, started, **VALUES) is False
    assert main._upsert_prediction(session, no_row, **VALUES) is False
    session.commit()

    row = session.scalars(
        select(Prediction).where(Prediction.match_id == started.id)
    ).one()
    assert (row.home_prob, row.draw_prob, row.away_prob) == (0.2, 0.2, 0.2)
    assert (
        session.scalars(select(Prediction).where(Prediction.match_id == "nr")).first()
        is None
    )


def test_a_prediction_before_kickoff_is_still_written(session, monkeypatch) -> None:
    import main

    monkeypatch.setattr(main, "utc_now", lambda: NOW.replace(tzinfo=timezone.utc))
    upcoming = _prediction_row(session, NOW + timedelta(hours=3), prob=0.2)

    assert main._upsert_prediction(session, upcoming, **VALUES) is True
    session.commit()
    assert (
        session.scalars(select(Prediction).where(Prediction.match_id == upcoming.id))
        .one()
        .home_prob
        == 0.5
    )


def test_a_refused_write_leaves_the_probabilities_and_updated_at_untouched(
    session, monkeypatch
) -> None:
    import main

    monkeypatch.setattr(main, "utc_now", lambda: NOW.replace(tzinfo=timezone.utc))
    started = _prediction_row(session, NOW - timedelta(minutes=5), prob=0.2)
    row = session.scalars(
        select(Prediction).where(Prediction.match_id == started.id)
    ).one()
    last_write = datetime(2026, 5, 31, 9, 30)
    row.updated_at = last_write
    session.commit()

    assert main._upsert_prediction(session, started, **VALUES) is False
    session.commit()
    session.refresh(row)

    assert (row.home_prob, row.draw_prob, row.away_prob) == (0.2, 0.2, 0.2)
    assert row.updated_at == last_write


def test_an_allowed_write_before_kickoff_advances_updated_at(
    session, monkeypatch
) -> None:
    import main

    monkeypatch.setattr(main, "utc_now", lambda: NOW.replace(tzinfo=timezone.utc))
    upcoming = _prediction_row(session, NOW + timedelta(hours=3), prob=0.2)
    row = session.scalars(
        select(Prediction).where(Prediction.match_id == upcoming.id)
    ).one()
    last_write = datetime(2026, 5, 31, 9, 30)
    row.updated_at = last_write
    session.commit()

    assert main._upsert_prediction(session, upcoming, **VALUES) is True
    session.commit()
    session.refresh(row)

    assert row.home_prob == 0.5 and row.updated_at > last_write


def test_a_new_row_gets_updated_at(session) -> None:
    row = _prediction_row(session, NOW + timedelta(hours=3))
    stored = session.scalars(
        select(Prediction).where(Prediction.match_id == row.id)
    ).one()
    assert stored.updated_at is not None
