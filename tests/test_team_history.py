"""Completed-match counts per team, the basis of the MIN_TEAM_MATCHES serving rule."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.models import Base, Match
from src.team_history import completed_match_counts


@pytest.fixture()
def session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[Match.__table__])
    with Session(eng) as s:
        yield s


def _m(mid, home, away, status="completed", hs=1, as_=0):
    return Match(id=mid, date=datetime(2026, 1, 1) + timedelta(days=len(mid)), home_team=home,
                 away_team=away, home_score=hs, away_score=as_, status=status)  # fmt: skip


def test_each_completed_scored_match_counts_for_both_teams(session) -> None:
    session.add_all(
        [_m("a", "X", "Y"), _m("bb", "Y", "Z"), _m("ccc", "X", "Z", status="finished")]
    )
    session.commit()

    counts = completed_match_counts(session)

    assert (counts["X"], counts["Y"], counts["Z"]) == (2, 2, 2)


def test_scheduled_and_unscored_matches_do_not_count(session) -> None:
    session.add_all([
        _m("s", "X", "Y", status="scheduled", hs=None, as_=None),
        _m("u", "X", "Y", status="completed", hs=None, as_=None),
    ])  # fmt: skip
    session.commit()

    assert completed_match_counts(session)["X"] == 0


def test_an_unknown_team_has_zero(session) -> None:
    assert completed_match_counts(session)["Nobody FC"] == 0
