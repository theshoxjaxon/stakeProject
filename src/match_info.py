"""Squads, goal scorers and both teams' last five matches, for the match page.

The source is ESPN's public site feed: no key and no Odds API credits, but undocumented
and without any promise. So everything here is optional: a failure returns None and the
page simply shows no squads. Nothing from here reaches the model or the settlement.
Answers are kept in Redis, so a busy match costs a handful of requests, not one per user.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import redis as redis_lib
import requests

logger = logging.getLogger(__name__)

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
TIMEOUT = 5
LEAGUES = {
    "soccer_epl": "eng.1",
    "soccer_spain_la_liga": "esp.1",
    "soccer_germany_bundesliga": "ger.1",
    "soccer_italy_serie_a": "ita.1",
    "soccer_france_ligue_one": "fra.1",
    "soccer_uefa_champs_league": "uefa.champions",
    "soccer_uefa_europa_league": "uefa.europa",
}
# Our name (key()) -> ESPN's, where dropping accents and club suffixes is not enough.
ALIASES = {
    "athletic bilbao": "athletic",
    "deportivo la coruna": "deportivo",
    "real racing de santander": "racing santander",
    "koln": "cologne",
    "hamburger": "hamburg",
    "inter milan": "internazionale",
    "rennes": "stade rennais",
}
_NOISE = {"fc", "cf", "ca", "afc", "sc", "sv", "ac", "as", "rc", "aj", "vfl", "vfb",
          "tsg", "fsv", "club", "and", "bc", "1", "04", "05", "07", "98", "1846"}  # fmt: skip

_HOUR = 3600


def key(name: str) -> str:
    """'1. FC Köln' -> 'koln': what two spellings of one club have in common."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _NOISE]
    return " ".join(words) or name.lower()


def same_team(ours: str, espn: str) -> bool:
    k = key(ours)
    return ALIASES.get(k, k) == key(espn)


def _get(path: str, **params: Any) -> dict:
    resp = requests.get(f"{BASE}/{path}", params=params, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _cached(redis_client: redis_lib.Redis, name: str, ttl: int, load) -> Any:
    """`load()` through Redis. Without Redis it still works, just slower."""
    try:
        hit = redis_client.get(f"info:{name}")
        if hit is not None:
            return json.loads(hit)
    except redis_lib.RedisError:
        pass
    value = load()
    try:
        redis_client.set(f"info:{name}", json.dumps(value), ex=ttl)
    except redis_lib.RedisError:
        pass
    return value


def _sides(event: dict) -> dict[str, dict]:
    return {c["homeAway"]: c for c in event["competitions"][0]["competitors"]}


def _find_event(league: str, kickoff: datetime, home: str, away: str) -> dict | None:
    """The fixture on that day. One matching name is enough: a club plays once a day."""
    board = _get(f"{league}/scoreboard", dates=kickoff.strftime("%Y%m%d"))
    for event in board.get("events", []):
        teams = {side: c["team"]["displayName"] for side, c in _sides(event).items()}
        if same_team(home, teams["home"]) or same_team(away, teams["away"]):
            return event
    return None


def _goals(event: dict) -> dict[str, list[dict]]:
    """Scorers by side. An own goal is listed under the team it counted for."""
    side_of = {c["team"]["id"]: side for side, c in _sides(event).items()}
    goals: dict[str, list[dict]] = {"home": [], "away": []}
    for d in event["competitions"][0].get("details") or []:
        side = side_of.get((d.get("team") or {}).get("id"))
        if not d.get("scoringPlay") or d.get("shootout") or side is None:
            continue
        who = d.get("athletesInvolved") or [{}]
        goals[side].append(
            {
                "player": who[0].get("shortName") or who[0].get("displayName"),
                "minute": (d.get("clock") or {}).get("displayValue"),
                "own_goal": bool(d.get("ownGoal")),
                "penalty": bool(d.get("penaltyKick")),
            }
        )
    return goals


def _past_match(redis_client: redis_lib.Redis, game: dict, team_id: str) -> dict:
    at_home = game["homeTeamId"] == team_id
    try:
        goals = _cached(
            redis_client, f"goals:{game['id']}", 30 * 24 * _HOUR,
            lambda: _goals(_get(f"all/scoreboard/{game['id']}")),
        )  # fmt: skip
    except (requests.RequestException, KeyError, ValueError):
        goals = None  # the score still shows, without names
    return {
        "date": game["gameDate"],
        "competition": game.get("leagueAbbreviation") or game.get("leagueName"),
        "home": at_home,
        "opponent": (game.get("opponent") or {}).get("displayName"),
        "scored": int(game["homeTeamScore" if at_home else "awayTeamScore"]),
        "conceded": int(game["awayTeamScore" if at_home else "homeTeamScore"]),
        "result": game["gameResult"],  # W | D | L
        "goals": goals and goals["home" if at_home else "away"],
        "goals_against": goals and goals["away" if at_home else "home"],
    }


def _season_squad(league: str, team_id: str) -> list[dict]:
    squad = []
    for a in _get(f"{league}/teams/{team_id}/roster").get("athletes", []):
        stats = {
            s["name"]: s.get("value")
            for c in ((a.get("statistics") or {}).get("splits") or {}).get("categories", [])
            for s in c.get("stats", [])
        }  # fmt: skip
        squad.append(
            {
                "id": a["id"],
                "name": a["displayName"],
                "number": a.get("jersey"),
                "position": (a.get("position") or {}).get("abbreviation"),
                "goals": int(stats.get("totalGoals") or 0),
            }
        )
    return squad


def _players(squad: list[dict], lineup: list[dict]) -> list[dict]:
    """The match's own list once it is announced (starters first), else the whole squad.
    `role` is start | sub | bench, or None before the line-ups are out."""
    if not lineup:
        return [{**p, "role": None} for p in squad]
    known = {p["id"]: p for p in squad}
    players = []
    for r in lineup:
        athlete = r["athlete"]
        player = known.get(athlete["id"], {})
        spot = (r.get("position") or {}).get("abbreviation")
        players.append(
            {
                "id": athlete["id"],
                "name": athlete["displayName"],
                "number": r.get("jersey"),
                "position": player.get("position") or (None if spot == "SUB" else spot),
                "goals": player.get("goals", 0),
                "role": "start" if r.get("starter")
                else "sub" if r.get("subbedIn") else "bench",
            }
        )  # fmt: skip
    return sorted(players, key=lambda p: ("start", "sub", "bench").index(p["role"]))


def _load(redis_client, league: str, kickoff: datetime, home: str, away: str) -> dict:
    event = _find_event(league, kickoff, home, away)
    if event is None:
        logger.warning("match info: no ESPN fixture for %s - %s", home, away)
        return {}
    sides = _sides(event)
    ids = {side: c["team"]["id"] for side, c in sides.items()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        summary_job = pool.submit(_get, f"{league}/summary", event=event["id"])
        squad_jobs = {
            side: pool.submit(
                _cached, redis_client, f"squad:{league}:{tid}", 12 * _HOUR,
                lambda tid=tid: _season_squad(league, tid),
            )
            for side, tid in ids.items()
        }  # fmt: skip
        summary = summary_job.result()
        lineups = {r["homeAway"]: r for r in summary.get("rosters") or []}
        recent = {
            t["team"]["id"]: t.get("events") or []
            for t in summary.get("lastFiveGames") or []
        }
        last = {
            side: [
                pool.submit(_past_match, redis_client, game, tid)
                for game in recent.get(tid, [])
            ]
            for side, tid in ids.items()
        }
        teams = {}
        for side in ("home", "away"):
            try:
                squad = squad_jobs[side].result()
            except (requests.RequestException, KeyError, ValueError):
                squad = []
            lineup = lineups.get(side) or {}
            teams[side] = {
                "formation": lineup.get("formation"),
                "players": _players(squad, lineup.get("roster") or []),
                "last": sorted(
                    (job.result() for job in last[side]),
                    key=lambda g: g["date"],
                    reverse=True,
                ),
            }
    status = event["status"]
    state = status["type"]["state"]  # pre | in | post
    return {
        "state": state,
        "clock": status.get("displayClock") if state == "in" else None,
        "score": None if state == "pre"
        else {side: int(c["score"]) for side, c in sides.items()},
        "goals": _goals(event),
        **teams,
    }  # fmt: skip


def match_info(
    redis_client: redis_lib.Redis,
    match_id: str,
    sport_key: str | None,
    kickoff: datetime,  # naive UTC, as stored
    home: str,
    away: str,
) -> dict | None:
    """None when there is nothing to show (unknown league, or the source is down)."""
    league = LEAGUES.get(sport_key or "")
    if league is None:
        return None
    left = (
        kickoff - datetime.now(timezone.utc).replace(tzinfo=None)
    ).total_seconds() / _HOUR
    # Line-ups come out about an hour before kickoff; a match is over three hours after it.
    ttl = 60 if -3 < left < 0 else 300 if 0 <= left < 1.5 else _HOUR
    try:
        info = _cached(
            redis_client, f"match:{match_id}", ttl,
            lambda: _load(redis_client, league, kickoff, home, away),
        )  # fmt: skip
    except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
        logger.warning(
            "match info failed (%s) for %s - %s", type(exc).__name__, home, away
        )
        # Do not make every visitor wait for a source that is down.
        try:
            redis_client.set(f"info:match:{match_id}", "{}", ex=60)
        except redis_lib.RedisError:
            pass
        return None
    return info or None
