"""Dixon-Coles fit: iteration cap raised, rho bounded inside the optimiser."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.models import Base, Match, TeamRating
from src.poisson_model import RHO_BOUND, SLSQP_MAXITER, GoalEngine


def _match(mid, day, home, away, hs, as_, status="completed"):
    return Match(id=mid, date=datetime(2026, 1, 1) + timedelta(days=day), home_team=home,
                 away_team=away, home_score=hs, away_score=as_, status=status)  # fmt: skip


def _league_session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[Match.__table__, TeamRating.__table__])
    s = Session(eng)
    rng, teams, day = random.Random(3), ["A", "B", "C", "D", "E", "F"], 0
    for r in range(20):
        order = teams[:]
        rng.shuffle(order)
        for i in range(0, 6, 2):
            s.add(
                _match(
                    f"x{r}{i}",
                    day,
                    order[i],
                    order[i + 1],
                    rng.choice([0, 1, 1, 2, 3]),
                    rng.choice([0, 0, 1, 2]),
                )
            )
        day += 7
    s.commit()
    return s


def test_the_dc_fit_bounds_rho_inside_the_optimiser_and_stores_the_optimised_value(
    monkeypatch,
) -> None:
    from src import poisson_model

    seen = {}
    real = poisson_model.minimize

    def spy(*args, **kwargs):
        res = real(*args, **kwargs)
        seen.update(kwargs=kwargs, x=res.x)
        return res

    monkeypatch.setattr(poisson_model, "minimize", spy)
    session = _league_session()
    ge = GoalEngine()
    ge.fit_from_matches(session)

    assert ge.teams, "the fit should converge on this league"
    assert seen["kwargs"]["bounds"][-1] == (-RHO_BOUND, RHO_BOUND)
    assert all(b == (None, None) for b in seen["kwargs"]["bounds"][:-1])
    assert seen["kwargs"]["options"]["maxiter"] == SLSQP_MAXITER > 100
    assert ge.rho == float(
        seen["x"][-1]
    )  # stored rho IS the optimised one (no post-hoc clip)
