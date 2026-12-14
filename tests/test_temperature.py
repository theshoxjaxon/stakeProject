"""MODEL_TEMPERATURE in serving: the elo forecast is flattened by it, and the launch default."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import predictor
from src.models import Base, TeamRating


@pytest.fixture()
def session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[TeamRating.__table__])
    with Session(eng) as s:
        yield s


def test_temperature_flattens_the_elo_forecast(session, monkeypatch) -> None:
    session.add_all([TeamRating(team_name="Arsenal", elo_rating=1700.0),
                     TeamRating(team_name="Chelsea", elo_rating=1500.0)])  # fmt: skip
    session.commit()
    plain = predictor.predict(session, "Arsenal", "Chelsea")
    monkeypatch.setattr("src.config.MODEL_TEMPERATURE", 2.0)
    soft = predictor.predict(session, "Arsenal", "Chelsea")

    assert soft.p_home < plain.p_home and soft.p_away > plain.p_away
    assert soft.p_home + soft.p_draw + soft.p_away == pytest.approx(1.0)


def test_the_launch_temperature_is_the_fitted_one() -> None:
    from src import config

    assert config.MODEL_TEMPERATURE == 1.147
