"""How much completed-match history each team has: the data-sufficiency rule for serving."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.football_data import ALIASES_PATH
from src.models import Match

COMPLETED_STATUSES = ("completed", "finished")


def completed_match_counts(session: Session) -> Counter:
    """Completed matches with a final score, per team name (every source: Odds API, football-data)."""
    counts: Counter = Counter()
    rows = session.execute(
        select(Match.home_team, Match.away_team).where(
            Match.status.in_(COMPLETED_STATUSES),
            Match.home_score.is_not(None),
            Match.away_score.is_not(None),
        )
    )
    for home, away in rows:
        counts[home] += 1
        counts[away] += 1
    return counts


# --- team-name drift guard ---------------------------------------------------------
#
# The football-data history is joined to Odds API fixtures through src/data/team_aliases.csv.
# If the Odds API renames a team (or a new one appears), that team has an Odds API name with
# no alias row and, unless it already has history under that name, too few completed matches:
# its fixtures are silently hidden by MIN_TEAM_MATCHES. This report names those teams.

FD_ID_PREFIX = "fd_"  # football_data.match_id(): history rows, not Odds API fixtures


@dataclass(frozen=True)
class Drift:
    league: str
    team: str
    completed: int


def alias_names(path: Path = ALIASES_PATH) -> set[str]:
    """Odds API team names that have a row in the alias table."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {row["odds_api_name"] for row in csv.DictReader(fh)}


def drifting_teams(
    session: Session,
    min_matches: int,
    aliases: set[str] | None = None,
    counts: Counter | None = None,
) -> list[Drift]:
    """Odds API team names with no alias row AND fewer than `min_matches` completed matches."""
    aliases = alias_names() if aliases is None else aliases
    counts = completed_match_counts(session) if counts is None else counts
    fixtures = session.execute(
        select(Match.sport_key, Match.home_team, Match.away_team)
        .where(~Match.id.startswith(FD_ID_PREFIX), Match.sport_key.is_not(None))
        .distinct()
    )
    found = {
        (league, team)
        for league, home, away in fixtures
        for team in (home, away)
        if team not in aliases and counts[team] < min_matches
    }
    return [Drift(league, team, counts[team]) for league, team in sorted(found)]


def summary_line(drifts: list[Drift], min_matches: int) -> str:
    if not drifts:
        return "Team-name drift: none."
    return (
        f"Team-name drift: {len(drifts)} Odds API name(s) with no alias row and fewer than "
        f"{min_matches} completed matches; their fixtures are hidden. Add alias rows "
        "(src/data/team_aliases.csv) and reload the football-data history."
    )


def report_lines(drifts: list[Drift], min_matches: int) -> list[str]:
    lines = [summary_line(drifts, min_matches)]
    lines += [f"  {d.league}  {d.team}  ({d.completed} completed)" for d in drifts]
    return lines


def main(argv: list[str] | None = None) -> int:
    """`python -m src.team_history`: print the drift report for the configured database."""
    from src import config
    from src.database import get_engine

    argparse.ArgumentParser(
        prog="python -m src.team_history",
        description="List Odds API team names with no alias row and fewer than MIN_TEAM_MATCHES "
        "completed matches (the same report main.py logs on every run).",
    ).parse_args(argv)
    with Session(get_engine(config.DATABASE_URL)) as session:
        drifts = drifting_teams(session, config.MIN_TEAM_MATCHES)
    print("\n".join(report_lines(drifts, config.MIN_TEAM_MATCHES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
