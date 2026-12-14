"""The team-name drift guard: Odds API names with no alias row and too little history."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import team_history
from src.models import Base, Match
from src.team_history import (
    Drift,
    alias_names,
    drifting_teams,
    report_lines,
    summary_line,
)


@pytest.fixture()
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng, tables=[Match.__table__])
    return eng


def _fixture(mid, league, home, away):
    return Match(id=mid, date=datetime(2027, 1, 1), home_team=home, away_team=away,
                 status="scheduled", sport_key=league)  # fmt: skip


def _played(mid, home, away):
    return Match(id=mid, date=datetime(2026, 1, 1) + timedelta(days=len(mid)), home_team=home,
                 away_team=away, home_score=1, away_score=0, status="completed")  # fmt: skip


@pytest.fixture()
def session(engine):
    with Session(engine) as s:
        # "Fakeham Rovers": a fake name the alias table has never heard of, one match of history.
        s.add(_fixture("o1", "soccer_epl", "Fakeham Rovers", "Arsenal"))
        s.add(_played("p1", "Fakeham Rovers", "Arsenal"))
        # "Newcomers": aliased but thin -> not drift. "Veteran": unaliased but has history -> fine.
        s.add(_fixture("o2", "soccer_spain_la_liga", "Newcomers", "Veteran"))
        for i in range(4):
            s.add(_played(f"v{i}", "Veteran", "Arsenal"))
        # A name that exists only in the football-data history (fd_ id) is not an Odds API name.
        s.add(_played("fd_abc", "Historic Town", "Arsenal"))
        s.commit()
        yield s


def test_a_fake_unmapped_name_is_reported_with_its_league_and_match_count(
    session,
) -> None:
    drifts = drifting_teams(session, 3, aliases={"Arsenal", "Newcomers"})

    assert drifts == [Drift("soccer_epl", "Fakeham Rovers", 1)]


def test_aliased_names_names_with_enough_history_and_fd_only_names_are_not_reported(
    session,
) -> None:
    names = {
        d.team for d in drifting_teams(session, 3, aliases={"Arsenal", "Newcomers"})
    }

    assert not names & {"Arsenal", "Newcomers", "Veteran", "Historic Town"}


def test_a_name_in_two_leagues_is_listed_once_per_league(session) -> None:
    session.add(
        _fixture("o3", "soccer_uefa_champs_league", "Fakeham Rovers", "Veteran")
    )
    session.commit()

    drifts = drifting_teams(session, 3, aliases={"Arsenal", "Newcomers"})

    assert [(d.league, d.team) for d in drifts] == [
        ("soccer_epl", "Fakeham Rovers"),
        ("soccer_uefa_champs_league", "Fakeham Rovers"),
    ]


def test_with_no_minimum_nothing_drifts(session) -> None:
    assert drifting_teams(session, 0, aliases=set()) == []


def test_the_shipped_alias_table_knows_the_big_clubs() -> None:
    assert {"Arsenal", "Real Madrid", "Bayern Munich"} <= alias_names()


def test_the_report_names_league_team_and_count_and_says_none_when_clean() -> None:
    lines = report_lines([Drift("soccer_epl", "Fakeham Rovers", 1)], 10)

    assert lines[0].startswith("Team-name drift: 1 Odds API name(s)")
    assert lines[1] == "  soccer_epl  Fakeham Rovers  (1 completed)"
    assert report_lines([], 10) == ["Team-name drift: none."]
    assert summary_line([], 10) == "Team-name drift: none."


def test_the_cli_prints_the_same_report(engine, session, monkeypatch, capsys) -> None:
    monkeypatch.setattr("src.database.get_engine", lambda *_a, **_k: engine)
    monkeypatch.setattr("src.config.MIN_TEAM_MATCHES", 3)
    monkeypatch.setattr(
        team_history, "alias_names", lambda *_a, **_k: {"Arsenal", "Newcomers"}
    )

    assert team_history.main([]) == 0

    out = capsys.readouterr().out
    assert "Team-name drift: 1 Odds API name(s)" in out
    assert "soccer_epl  Fakeham Rovers  (1 completed)" in out
