"""football-data.co.uk loader: parsing, UK->UTC kickoffs, mapping, idempotent upsert."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import football_data as fd
from src.models import Base, Match, Odds

HEADER = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgCH,AvgCD,AvgCA\n"
ALIASES = {("E0", "Man City"): "Manchester City", ("E0", "Wolves"): "Wolverhampton Wanderers",
           ("E0", "Arsenal"): "Arsenal"}  # fmt: skip


@pytest.fixture()
def session():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    with Session(eng) as s:
        yield s


def _csv(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "E0_2526.csv"
    path.write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read(tmp_path, *lines):
    return fd.read_matches(_csv(tmp_path, *lines), "E0")


SUMMER = "E0,16/08/2025,15:00,Man City,Wolves,4,0,H,1.2,6.5,12.0"
WINTER = "E0,14/12/2025,15:00,Arsenal,Wolves,2,1,H,1.5,4.2,6.0"


def test_kickoffs_are_converted_from_uk_local_time_to_utc(tmp_path) -> None:
    (summer, winter), _ = _read(tmp_path, SUMMER, WINTER)

    assert summer.kickoff == datetime(2025, 8, 16, 14, 0)  # BST = UTC+1
    assert winter.kickoff == datetime(2025, 12, 14, 15, 0)  # GMT = UTC


def test_rows_without_a_final_score_are_counted_not_loaded(tmp_path) -> None:
    rows, unscored = _read(
        tmp_path, SUMMER, "E0,20/12/2025,15:00,Arsenal,Wolves,,,,1.5,4.2,6.0"
    )

    assert len(rows) == 1 and unscored == 1


def test_missing_or_invalid_closing_odds_give_no_odds(tmp_path) -> None:
    rows, _ = _read(
        tmp_path,
        "E0,16/08/2025,15:00,Man City,Wolves,4,0,H,,,",
        "E0,17/08/2025,15:00,Arsenal,Wolves,1,0,H,0.5,3,3",
    )

    assert [r.odds for r in rows] == [None, None]


def test_load_stores_canonical_names_scores_sport_and_closing_odds(
    session, tmp_path
) -> None:
    rows, _ = _read(tmp_path, SUMMER)
    rep = fd.load(session, rows, ALIASES)
    session.commit()

    m = session.scalars(select(Match)).one()
    assert (m.home_team, m.away_team) == ("Manchester City", "Wolverhampton Wanderers")
    assert (m.home_score, m.away_score, m.status) == (4, 0, "completed")
    assert m.sport_key == "soccer_epl" and m.id.startswith("fd_")
    line = session.scalars(select(Odds)).one()
    assert (line.bookmaker, line.h_odds, line.d_odds, line.a_odds) == (
        fd.ODDS_BOOKMAKER,
        1.2,
        6.5,
        12.0,
    )
    assert (rep.inserted, rep.odds_written) == (1, 1)


def test_rerunning_the_load_creates_no_duplicates(session, tmp_path) -> None:
    rows, _ = _read(tmp_path, SUMMER, WINTER)
    fd.load(session, rows, ALIASES)
    session.commit()
    again = fd.load(session, rows, ALIASES)
    session.commit()

    assert session.scalar(select(func.count()).select_from(Match)) == 2
    assert session.scalar(select(func.count()).select_from(Odds)) == 2
    assert (again.inserted, again.updated, again.odds_written) == (0, 2, 0)


def test_an_unmapped_name_stops_the_load_and_writes_nothing(session, tmp_path) -> None:
    rows, _ = _read(
        tmp_path, SUMMER, "E0,17/08/2025,15:00,Arsenal,Brighton,1,0,H,1.5,4,6"
    )

    with pytest.raises(fd.UnmappedTeams) as err:
        fd.load(session, rows, ALIASES)
    session.commit()

    assert err.value.names == [("E0", "Brighton")]
    assert session.scalar(select(func.count()).select_from(Match)) == 0


def test_allow_unmapped_skips_only_those_rows_and_reports_them(
    session, tmp_path
) -> None:
    rows, _ = _read(
        tmp_path, SUMMER, "E0,17/08/2025,15:00,Arsenal,Brighton,1,0,H,1.5,4,6"
    )
    rep = fd.load(session, rows, ALIASES, allow_unmapped=True)
    session.commit()

    assert session.scalar(select(func.count()).select_from(Match)) == 1
    assert rep.skipped_unmapped == 1 and rep.unmapped == {("E0", "Brighton")}


def test_a_fixture_the_odds_api_already_stored_is_updated_not_duplicated(
    session, tmp_path
) -> None:
    kickoff = datetime(2025, 8, 16, 14, 0)
    session.add(Match(id="oddsapi1", date=kickoff + timedelta(minutes=5), home_team="Manchester City",
                      away_team="Wolverhampton Wanderers", status="scheduled", sport_key=None))  # fmt: skip
    session.commit()
    rows, _ = _read(tmp_path, SUMMER)

    rep = fd.load(session, rows, ALIASES)
    again = fd.load(session, rows, ALIASES)
    session.commit()

    match = session.scalars(select(Match)).one()
    assert match.id == "oddsapi1" and (match.home_score, match.away_score) == (4, 0)
    assert match.status == "completed" and match.sport_key == "soccer_epl"
    assert (
        rep.merged == 1
        and rep.max_merge_diff == timedelta(minutes=5)
        and rep.inserted == 0
    )
    assert (
        again.merged == 1
        and session.scalar(select(func.count()).select_from(Odds)) == 1
    )


def test_a_different_pairing_on_a_nearby_date_is_not_merged(session, tmp_path) -> None:
    session.add(Match(id="other", date=datetime(2025, 8, 16, 14, 0), home_team="Arsenal",
                      away_team="Wolverhampton Wanderers", status="scheduled"))  # fmt: skip
    session.commit()
    rows, _ = _read(tmp_path, SUMMER)

    assert fd.load(session, rows, ALIASES).merged == 0
    assert session.scalar(select(func.count()).select_from(Match)) == 2


def test_the_alias_file_is_well_formed() -> None:
    with open(fd.ALIASES_PATH, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert set(rows[0]) == {"division", "football_data_name", "odds_api_name", "status"}
    keys = [(r["division"], r["football_data_name"]) for r in rows]
    targets = [(r["division"], r["odds_api_name"]) for r in rows]
    assert len(set(keys)) == len(keys), "a football-data name is listed twice"
    assert len(set(targets)) == len(targets), "two football-data names map to one club"
    assert {r["division"] for r in rows} <= set(fd.LEAGUES)
    assert {r["status"] for r in rows} <= {
        "exact", "rule", "manual", "historical_only", "unverified",
    }  # fmt: skip
    assert all(r["odds_api_name"].strip() for r in rows)


def test_the_cli_reports_unmapped_names_and_exits_2(
    tmp_path, monkeypatch, capsys
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "E0_2526.csv").write_text(HEADER + SUMMER + "\n", encoding="utf-8")
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    monkeypatch.setattr(fd, "CACHE_DIR", cache)
    monkeypatch.setattr(
        fd, "fetch_csv", lambda d, s, refresh=False: cache / f"{d}_{s}.csv"
    )
    monkeypatch.setattr(fd, "init_db", lambda *_a, **_k: None)
    monkeypatch.setattr(fd, "get_engine", lambda *_a, **_k: eng)
    monkeypatch.setattr(
        fd, "load_aliases", lambda: {("E0", "Man City"): "Manchester City"}
    )

    code = fd.main(["load", "--leagues", "E0", "--seasons", "2526"])

    assert code == 2
    assert "E0: Wolves" in capsys.readouterr().out
    with Session(eng) as s:
        assert s.scalar(select(func.count()).select_from(Match)) == 0


class _Resp:
    def __init__(self, status: int = 200):
        self.status_code, self.content = status, HEADER.encode()

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise fd.requests.HTTPError(response=self)


def _site(monkeypatch, *answers) -> list:
    """requests.get gives these answers in turn; returns the list of calls made."""
    calls, queue = [], list(answers)

    def get(url, timeout):
        calls.append(url)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fd.requests, "get", get)
    monkeypatch.setattr(fd.time, "sleep", lambda _s: None)
    return calls


def test_a_download_is_retried_after_a_timeout_and_a_server_error(
    tmp_path, monkeypatch
) -> None:
    calls = _site(monkeypatch, fd.requests.ReadTimeout(), _Resp(503), _Resp())
    assert fd.fetch_csv("E0", "2526", cache_dir=tmp_path).read_text() == HEADER
    assert len(calls) == 3


def test_a_download_gives_up_after_three_tries_and_never_retries_a_404(
    tmp_path, monkeypatch
) -> None:
    calls = _site(monkeypatch, *[fd.requests.ReadTimeout() for _ in range(3)])
    with pytest.raises(fd.requests.ReadTimeout):
        fd.fetch_csv("E0", "2526", cache_dir=tmp_path)
    assert len(calls) == 3

    calls = _site(monkeypatch, _Resp(404))
    with pytest.raises(fd.requests.HTTPError):
        fd.fetch_csv("E0", "2526", cache_dir=tmp_path)
    assert len(calls) == 1
    assert not list(tmp_path.iterdir())


def _cli(monkeypatch, fetch):
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    monkeypatch.setattr(fd, "fetch_csv", fetch)
    monkeypatch.setattr(fd, "init_db", lambda *_a, **_k: None)
    monkeypatch.setattr(fd, "get_engine", lambda *_a, **_k: eng)
    monkeypatch.setattr(fd, "load_aliases", lambda: ALIASES)
    return eng


def test_one_failed_file_does_not_lose_the_others_but_the_step_still_fails(
    tmp_path, monkeypatch, capsys
) -> None:
    good = _csv(tmp_path, SUMMER)

    def fetch(division, season, refresh=False):
        if season == "2425":
            raise fd.requests.ReadTimeout("slow")
        return good

    eng = _cli(monkeypatch, fetch)
    code = fd.main(["load", "--leagues", "E0", "--seasons", "2425", "2526"])

    assert code == 1
    assert "E0 2425" in capsys.readouterr().out
    with Session(eng) as s:
        assert s.scalar(select(func.count()).select_from(Match)) == 1


def test_the_load_stops_asking_a_site_that_is_down(monkeypatch, capsys) -> None:
    asked = []

    def fetch(division, season, refresh=False):
        asked.append((division, season))
        raise fd.requests.ConnectionError("down")

    _cli(monkeypatch, fetch)
    assert fd.main(["load"]) == 1
    assert len(asked) == fd.MAX_FAILED_FILES
    assert "F1 2627" in capsys.readouterr().out  # not asked for, still reported
