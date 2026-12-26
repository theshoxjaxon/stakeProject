"""Squads, scorers and recent matches from the ESPN feed (no network: _get is faked)."""

from __future__ import annotations

from datetime import datetime

import fakeredis
import pytest
import requests

from src import match_info as mi


def _side(where, tid, name, score="0"):
    return {"homeAway": where, "score": score, "team": {"id": tid, "displayName": name}}


def _goal(team, who, minute, **flags):
    return {"scoringPlay": True, "team": {"id": team}, "clock": {"displayValue": minute},
            "athletesInvolved": [{"shortName": who}], **flags}  # fmt: skip


EVENT = {
    "id": "9",
    "status": {"displayClock": "31'", "type": {"state": "in"}},
    "competitions": [{
        "competitors": [_side("home", "1", "1. FC Union Berlin", "2"),
                        _side("away", "2", "FC Cologne", "0")],
        "details": [_goal("1", "A. Own", "8'", ownGoal=True), _goal("1", "B. Pen", "20'", penaltyKick=True),
                    {"scoringPlay": False, "team": {"id": "2"}}],
    }],
}  # fmt: skip
GAME = {"id": "7", "homeTeamId": "5", "awayTeamId": "1", "homeTeamScore": "3", "awayTeamScore": "1",
        "gameDate": "2026-12-01T20:00Z", "gameResult": "L", "leagueAbbreviation": "Bundesliga",
        "opponent": {"displayName": "Mainz"}}  # fmt: skip
PAST = {"competitions": [{"competitors": [_side("home", "5", "Mainz"), _side("away", "1", "Union")],
                          "details": [_goal("1", "C. Scorer", "3'")]}]}  # fmt: skip
SUMMARY = {
    "rosters": [{"homeAway": "home", "formation": "4-3-3", "roster": [
        {"starter": False, "subbedIn": False, "athlete": {"id": "12", "displayName": "Bench"},
         "position": {"abbreviation": "SUB"}},
        {"starter": True, "jersey": "9", "athlete": {"id": "11", "displayName": "Striker"},
         "position": {"abbreviation": "F"}}]},
        {"homeAway": "away"}],
    "lastFiveGames": [{"team": {"id": "1"}, "events": [GAME]}],
}  # fmt: skip
ROSTER = {"athletes": [{"id": "11", "displayName": "Striker", "jersey": "9", "position": {"abbreviation": "F"},
          "statistics": {"splits": {"categories": [{"stats": [{"name": "totalGoals", "value": 8.0}]}]}}}]}  # fmt: skip

ARGS = ("m1", "soccer_germany_bundesliga", datetime(2026, 12, 27, 14), "Union Berlin", "1. FC Köln")  # fmt: skip


@pytest.fixture()
def calls(monkeypatch):
    seen = []

    def fake(path, **params):
        seen.append(path)
        if path.endswith("/summary"):
            return SUMMARY
        if path.endswith("/roster"):
            return ROSTER
        return PAST if path.startswith("all/") else {"events": [EVENT]}

    monkeypatch.setattr(mi, "_get", fake)
    return seen


def test_a_match_has_score_scorers_players_and_recent_matches(calls):
    r = fakeredis.FakeRedis(decode_responses=True)
    out = mi.match_info(r, *ARGS)

    assert (out["state"], out["clock"], out["score"]) == ("in", "31'", {"home": 2, "away": 0})  # fmt: skip
    assert [(g["player"], g["own_goal"], g["penalty"]) for g in out["goals"]["home"]] == [
        ("A. Own", True, False), ("B. Pen", False, True)]  # fmt: skip
    home = out["home"]
    assert [(p["name"], p["role"], p["goals"]) for p in home["players"]] == [
        ("Striker", "start", 8), ("Bench", "bench", 0)]  # fmt: skip
    [last] = home["last"]
    assert (last["scored"], last["conceded"], last["result"], last["opponent"]) == (1, 3, "L", "Mainz")  # fmt: skip
    assert last["goals"][0]["player"] == "C. Scorer" and last["goals_against"] == []
    assert out["away"]["players"][0]["role"] is None  # no line-up yet: the squad

    before = len(calls)
    assert mi.match_info(r, *ARGS) == out and len(calls) == before  # served from Redis


def test_a_dead_source_is_no_info_and_is_not_asked_again_at_once(monkeypatch):
    calls = []

    def down(path, **params):
        calls.append(path)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(mi, "_get", down)
    r = fakeredis.FakeRedis(decode_responses=True)
    assert mi.match_info(r, *ARGS) is None and mi.match_info(r, *ARGS) is None
    assert len(calls) == 1
    assert mi.match_info(r, "m", "soccer_unknown", *ARGS[2:]) is None


@pytest.mark.parametrize(
    "ours, espn",
    [("Atlético Madrid", "Atlético Madrid"), ("Athletic Bilbao", "Athletic Club"),
     ("Brighton and Hove Albion", "Brighton & Hove Albion"), ("Elche CF", "Elche"),
     ("Paris Saint Germain", "Paris Saint-Germain"), ("Inter Milan", "Internazionale"),
     ("Real Racing Club de Santander", "Racing Santander"), ("Hamburger SV", "Hamburg SV")],
)  # fmt: skip
def test_one_club_two_spellings(ours, espn):
    assert mi.same_team(ours, espn)
    assert not mi.same_team(ours, "Real Madrid")
