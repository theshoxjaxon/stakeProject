"""Load historical results and closing odds from football-data.co.uk (0 Odds API credits).

    python -m src.football_data load                 # the five leagues x 2023/24..2026/27
    python -m src.football_data load --dry-run       # do everything, then roll back
    python -m src.football_data load --allow-unmapped

Team names are translated to the Odds API spelling through src/data/team_aliases.csv
(division, football_data_name, odds_api_name, status). A name missing from that file
is never dropped silently: the load stops and lists them, or with --allow-unmapped
skips just those rows and reports them.

Idempotent: a match gets a deterministic id (``fd_`` + hash of division, local date,
canonical teams), so re-running updates in place. A fixture the Odds API already
stored (same teams, kickoff within a day) is updated instead of duplicated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import DATABASE_URL
from src.database import get_engine, init_db
from src.models import Match, Odds

LEAGUES = {
    "E0": "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1": "soccer_germany_bundesliga",
    "I1": "soccer_italy_serie_a",
    "F1": "soccer_france_ligue_one",
}
SEASONS = ("2324", "2425", "2526", "2627")
URL = "https://www.football-data.co.uk/mmz4281/{season}/{division}.csv"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "football_data"
ALIASES_PATH = Path(__file__).resolve().parent / "data" / "team_aliases.csv"
ODDS_BOOKMAKER = "football-data:AvgC"  # market-average closing 1X2 odds
TRIES = 3  # per file: the site sometimes times out
MAX_FAILED_FILES = 3  # then the site is down: don't hold up the forecasts any longer
_UK = ZoneInfo("Europe/London")  # football-data times are UK local time


class UnmappedTeams(Exception):
    def __init__(self, names: list[tuple[str, str]]):
        self.names = names
        super().__init__(f"{len(names)} team name(s) have no alias")


@dataclass(frozen=True)
class FdMatch:
    division: str
    local_date: date
    kickoff: datetime  # naive UTC, as stored in matches.date
    home: str
    away: str
    home_score: int
    away_score: int
    odds: tuple[float, float, float] | None


@dataclass
class Report:
    rows: int = 0
    unscored_skipped: int = 0
    inserted: int = 0
    updated: int = 0
    merged: int = 0  # joined an existing Odds API fixture
    odds_written: int = 0
    skipped_unmapped: int = 0
    unmapped: set = field(default_factory=set)
    max_merge_diff: timedelta = timedelta(0)
    merge_diffs: list = field(default_factory=list)  # (home, away, diff) per merged row


def fetch_csv(
    division: str, season: str, *, refresh: bool = False, cache_dir: Path = CACHE_DIR
) -> Path:
    path = cache_dir / f"{division}_{season}.csv"
    if path.exists() and not refresh:
        return path
    for attempt in range(1, TRIES + 1):
        try:
            resp = requests.get(
                URL.format(season=season, division=division), timeout=30
            )
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            refused = exc.response is not None and exc.response.status_code < 500
            if refused or attempt == TRIES:
                raise
            time.sleep(5 * attempt)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    time.sleep(1)  # be polite to a free site
    return path


def load_aliases(path: Path = ALIASES_PATH) -> dict[tuple[str, str], str]:
    with open(path, encoding="utf-8", newline="") as fh:
        return {
            (r["division"], r["football_data_name"]): r["odds_api_name"]
            for r in csv.DictReader(fh)
        }


def _odds(row: dict) -> tuple[float, float, float] | None:
    try:
        h, d, a = (float(row[c]) for c in ("AvgCH", "AvgCD", "AvgCA"))
    except (KeyError, ValueError):
        return None
    return (h, d, a) if min(h, d, a) > 1.0 else None


def _local_date(text: str) -> date:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            pass
    raise ValueError(f"unrecognised date {text!r}")


def read_matches(path: Path, division: str) -> tuple[list[FdMatch], int]:
    """(scored matches, number of rows skipped for having no final score)."""
    out, unscored = [], 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("HomeTeam"):
                continue
            if (
                not (row.get("FTHG") or "").strip()
                or not (row.get("FTAG") or "").strip()
            ):
                unscored += 1
                continue
            day = _local_date(row["Date"])
            hh, mm = (row.get("Time") or "12:00").split(":")[:2]
            local = datetime.combine(day, dtime(int(hh), int(mm)), tzinfo=_UK)
            out.append(
                FdMatch(
                    division, day,
                    local.astimezone(timezone.utc).replace(tzinfo=None),
                    row["HomeTeam"].strip(), row["AwayTeam"].strip(),
                    int(row["FTHG"]), int(row["FTAG"]), _odds(row),
                )
            )  # fmt: skip
    return out, unscored


def match_id(division: str, local_date: date, home: str, away: str) -> str:
    key = f"{division}|{local_date.isoformat()}|{home}|{away}"
    return "fd_" + hashlib.sha1(key.encode()).hexdigest()[:24]


def load(
    session: Session,
    matches: list[FdMatch],
    aliases: dict[tuple[str, str], str],
    *,
    allow_unmapped: bool = False,
) -> Report:
    """Upsert `matches` (+ closing odds). Does not commit; the caller decides."""
    report = Report(rows=len(matches))
    names = {(m.division, n) for m in matches for n in (m.home, m.away)}
    report.unmapped = {n for n in names if n not in aliases}
    if report.unmapped and not allow_unmapped:
        raise UnmappedTeams(sorted(report.unmapped))

    for m in matches:
        if (m.division, m.home) not in aliases or (m.division, m.away) not in aliases:
            report.skipped_unmapped += 1
            continue
        home, away = aliases[(m.division, m.home)], aliases[(m.division, m.away)]
        mid = match_id(m.division, m.local_date, home, away)
        row = session.get(Match, mid)
        if row is None:
            row = session.scalars(
                select(Match).where(
                    Match.home_team == home, Match.away_team == away,
                    Match.date >= m.kickoff - timedelta(days=1),
                    Match.date <= m.kickoff + timedelta(days=1),
                    ~Match.id.like("fd\\_%", escape="\\"),
                )
            ).first()  # fmt: skip
            if row is not None:
                diff = abs(row.date - m.kickoff)
                report.merged += 1
                report.merge_diffs.append((home, away, diff))
                report.max_merge_diff = max(report.max_merge_diff, diff)
        if row is None:
            row = Match(id=mid, date=m.kickoff, home_team=home, away_team=away)
            session.add(row)
            report.inserted += 1
        elif row.id == mid:
            report.updated += 1
        row.home_score, row.away_score = m.home_score, m.away_score
        row.status = "completed"
        row.sport_key = row.sport_key or LEAGUES[m.division]
        session.flush()

        if m.odds:
            line = session.scalars(
                select(Odds).where(
                    Odds.match_id == row.id, Odds.bookmaker == ODDS_BOOKMAKER
                )
            ).first()
            if line is None:
                line = Odds(match_id=row.id, bookmaker=ODDS_BOOKMAKER, timestamp=m.kickoff,
                            h_odds=0.0, d_odds=0.0, a_odds=0.0)  # fmt: skip
                session.add(line)
                report.odds_written += 1
            line.h_odds, line.d_odds, line.a_odds = m.odds
    return report


def _print_report(
    rep: Report, per_file: list[tuple[str, str, int, int]], dry: bool
) -> None:
    print(f"{'DRY RUN (rolled back) — ' if dry else ''}football-data load")
    for division, season, rows, unscored in per_file:
        print(
            f"  {division} {season}: {rows} scored rows"
            + (f", {unscored} without a score" if unscored else "")
        )
    print(
        f"  inserted {rep.inserted} | updated {rep.updated} | merged into Odds API fixtures {rep.merged} | "
        f"closing odds written {rep.odds_written} | skipped (unmapped) {rep.skipped_unmapped}"
    )
    if rep.merged:
        print(
            f"  merged fixtures: max kickoff difference vs the Odds API row = {rep.max_merge_diff}"
        )
    if rep.unmapped:
        print("  UNMAPPED:", ", ".join(f"{d}:{n}" for d, n in sorted(rep.unmapped)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.football_data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ld = sub.add_parser(
        "load", help="download (cached) CSVs and upsert matches + closing odds"
    )
    ld.add_argument(
        "--leagues", nargs="+", default=list(LEAGUES), choices=list(LEAGUES)
    )
    ld.add_argument("--seasons", nargs="+", default=list(SEASONS))
    ld.add_argument(
        "--allow-unmapped",
        action="store_true",
        help="skip rows with unmapped teams (reported)",
    )
    ld.add_argument(
        "--dry-run", action="store_true", help="run everything, then roll back"
    )
    ld.add_argument("--refresh", action="store_true", help="re-download cached CSVs")
    args = ap.parse_args(argv)

    matches, per_file, failed, missing = [], [], 0, []
    for division in args.leagues:
        for season in args.seasons:
            if failed >= MAX_FAILED_FILES:
                missing.append(f"{division} {season}: not tried, the site looks down")
                continue
            try:
                path = fetch_csv(division, season, refresh=args.refresh)
            except requests.RequestException as exc:
                failed += 1
                missing.append(f"{division} {season}: {type(exc).__name__}")
                continue
            rows, unscored = read_matches(path, division)
            matches += rows
            per_file.append((division, season, len(rows), unscored))

    init_db(DATABASE_URL)
    with Session(get_engine(DATABASE_URL)) as session:
        try:
            rep = load(
                session, matches, load_aliases(), allow_unmapped=args.allow_unmapped
            )
        except UnmappedTeams as exc:
            session.rollback()
            print(
                "Nothing written. Unmapped team names (add them to src/data/team_aliases.csv):"
            )
            for division, name in exc.names:
                print(f"  {division}: {name}")
            return 2
        if args.dry_run:
            session.rollback()
        else:
            session.commit()
    _print_report(rep, per_file, args.dry_run)
    for line in missing:
        print(f"  NOT DOWNLOADED {line}")
    return 1 if missing else 0  # what did arrive is saved; the job still shows the failure


if __name__ == "__main__":
    raise SystemExit(main())
