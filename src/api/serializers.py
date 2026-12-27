"""Entitlement-gated prediction serialization — the ONLY place field-level gating lives.

serialize_prediction(prediction, entitlements, user_context) is a pure function: every
check on what a caller sees lives here, never scattered through the routers, and it asks
the caller's ENTITLEMENTS (src/config.py), never a plan name. (Endpoint-level gating —
require_plan, daily quotas — is in src/api/deps.py.)

What the entitlements decide:

- leagues:        "all", the league keys a plan covers, or "sample" = the match ids in
                  user_context.sample. Any other prediction is LOCKED: the row carries
                  only the fixture (teams, kickoff, league); every prediction field, the
                  score and the result are null, `locked` is true and `required_plan`
                  names the plan that unlocks it. The one exception is a caller's own
                  pick (`own_pick`), whose result they may always see. A direct lookup of
                  a locked prediction raises PredictionLocked (the API answers 402).
- delay_hours:    probabilities appear only this long after kickoff (0 = live).
- deep_stats:     + model_version and the settlement block (result_settled,
                  actual_outcome, settled_at); feature_breakdown is reserved, always null.
- betting_fields: + fair%, edge%, recommended selection and kelly stake% (and was_win /
                  profit in settlement) — only while BETTING_FIELDS_ENABLED is on, which
                  is off by default: nobody sees them.

Every open row has the final score, the actual result (H/D/A) and, wherever the
probabilities are visible, the model's predicted outcome, its probability and whether
it was right. was_win / profit describe a staked bet, not the model's pick.

Requires ``prediction.match`` to already be loaded (e.g. via
``selectinload(Prediction.match)`` in the caller's query) — this function
never touches a session or does its own lazy loading, by design.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from src import config
from src.billing.access import (
    UserContext,
    league_unlocked,
    locked_required_plan,
    needs_league_choice,
)
from src.outcomes import normalize_outcome

# Single source of truth for the model identifier — the legacy /predict
# endpoint imports this too, rather than hardcoding its own copy.
MODEL_VERSION = {
    "blend": "elo-dc-shots-odds-v2",
    "elo": "elo-poisson-v1",
    "dc": "dixon-coles-v1",
}[config.MODEL_PATH]

# `unavailable_reason` values: why a row carries no published pick (null otherwise).
INVALID_PROBABILITIES = "invalid_probabilities"


def _as_utc(dt: datetime | None) -> datetime | None:
    """Normalize to aware UTC (naive DateTime columns are stored as UTC). Every time we
    serve goes through here: without an offset in the JSON, browsers read it as local.
    """
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _probabilities_usable(prediction: Any) -> bool:
    """True only when all three 1X2 probabilities are finite numbers.

    A row with NaN/inf/missing probabilities (a diverged fit) is "no prediction":
    never serve its numbers, and never derive a pick from them.
    """
    return all(
        isinstance(p, (int, float)) and math.isfinite(p)
        for p in (prediction.home_prob, prediction.draw_prob, prediction.away_prob)
    )


def _probabilities_visible(prediction: Any, entitlements: dict) -> bool:
    """
    Live when delay_hours is 0; otherwise only once the fixture is that many hours
    in the past (a delayed, historical feed rather than a live one).

    Keyed off kickoff, not created_at: predictions are updated in place
    (main.py upserts the same row), so created_at reflects when the fixture
    first entered the system, not when these probabilities were computed —
    it can't honestly answer "how fresh is this number." Kickoff can.
    """
    delay = timedelta(hours=entitlements["delay_hours"])
    if not delay:
        return True
    if prediction.kickoff is None:
        return False
    return datetime.now(timezone.utc) - _as_utc(prediction.kickoff) >= delay


def _result_fields(
    prediction: Any, probabilities_visible: bool, settled_is_public: bool = False
) -> dict:
    """The track-record fields of an open row (never was_win / profit).

    score / result are public facts about a finished match: no delay. The
    predicted outcome is the model's most likely side (ties: home, draw, away),
    so it — and `prediction_correct`, which would reveal it — follow the same
    visibility as the probabilities themselves. Unknown values are None, not
    guessed.

    `settled_is_public` is for a LOCKED row the caller made a pick on: the model's pick
    stays hidden, but once settled `prediction_correct` is shown anyway.
    """
    match = prediction.match
    score = (
        {"home": match.home_score, "away": match.away_score}
        if match.home_score is not None and match.away_score is not None
        else None
    )
    # Rows were written as 'H'/'D'/'A' (settle_bets, main.py) or 'home'/'draw'/'away'
    # (older writers); read both. An unrecognised value is None, never a guess.
    actual = (
        normalize_outcome(prediction.actual_outcome)
        if prediction.result_settled
        else None
    )

    predicted = None
    predicted_probability = None
    if probabilities_visible or (
        settled_is_public and _probabilities_usable(prediction)
    ):
        probs = {
            "home": prediction.home_prob,
            "draw": prediction.draw_prob,
            "away": prediction.away_prob,
        }
        predicted_side = max(probs, key=probs.get)
        predicted = normalize_outcome(predicted_side)
        predicted_probability = probs[predicted_side]

    return {
        "score": score,
        "result": actual,
        "predicted_outcome": predicted if probabilities_visible else None,
        "predicted_probability": (
            predicted_probability if probabilities_visible else None
        ),
        "prediction_correct": (
            predicted == actual
            if predicted is not None and actual is not None
            else None
        ),
    }


class PredictionLocked(Exception):
    """A direct lookup of a prediction the caller's entitlements do not cover (402)."""

    def __init__(self, required_plan: str | None, needs_league_choice: bool) -> None:
        super().__init__("prediction locked")
        self.required_plan = required_plan
        self.needs_league_choice = needs_league_choice


def serialize_prediction(
    prediction: Any,
    entitlements: dict,
    user_context: UserContext,
    *,
    raise_if_locked: bool = False,
    own_pick: bool = False,
) -> dict:
    """Serialize one prediction for a caller with these entitlements.

    A prediction the caller's plan does not cover becomes a locked row (the fixture
    only; plus its result when it is their `own_pick`) — or, with `raise_if_locked`
    (a direct lookup by id), raises PredictionLocked.
    """
    if not league_unlocked(
        entitlements, user_context, prediction.league, prediction.match_id
    ):
        if raise_if_locked:
            raise PredictionLocked(
                locked_required_plan(prediction.league),
                needs_league_choice(entitlements, user_context),
            )
        return _locked_row(prediction, own_pick)

    usable = _probabilities_usable(prediction)
    tier_visible = _probabilities_visible(prediction, entitlements)
    probabilities_visible = tier_visible and usable

    out: dict = {
        "id": prediction.id,
        "match_id": prediction.match_id,
        "fixture": {
            "home_team": prediction.match.home_team,
            "away_team": prediction.match.away_team,
        },
        "kickoff": _as_utc(prediction.kickoff),
        "league": prediction.league,
        "locked": False,
        "required_plan": None,
        "probabilities": (
            {
                "home": prediction.home_prob,
                "draw": prediction.draw_prob,
                "away": prediction.away_prob,
            }
            if probabilities_visible
            else None
        ),
        "delayed": not tier_visible,
        "unavailable_reason": None if usable else INVALID_PROBABILITIES,
        **_result_fields(prediction, probabilities_visible),
    }

    # Betting fields need the entitlement AND the launch flag (BETTING_FIELDS_ENABLED,
    # default off): the model math is untouched, the fields are simply not served.
    if entitlements["betting_fields"] and config.BETTING_FIELDS_ENABLED:
        _add_betting_fields(out, prediction, usable)

    if entitlements["deep_stats"]:
        _add_max_fields(out, prediction, entitlements["betting_fields"])
    return out


def _locked_row(prediction: Any, show_result: bool) -> dict:
    """The fixture only; the result too when `show_result`."""
    result = _result_fields(
        prediction, probabilities_visible=False, settled_is_public=True
    )
    return {
        "id": prediction.id,
        "match_id": prediction.match_id,
        "fixture": {
            "home_team": prediction.match.home_team,
            "away_team": prediction.match.away_team,
        },
        "kickoff": _as_utc(prediction.kickoff),
        "league": prediction.league,
        "locked": True,
        "required_plan": locked_required_plan(prediction.league),
        "probabilities": None,
        "delayed": False,
        "unavailable_reason": None,
        **(result if show_result else dict.fromkeys(result)),
    }


def serialize_upcoming_match(
    match: Any, entitlements: dict, user_context: UserContext
) -> dict:
    """An upcoming fixture. Match info is public; `locked` says whether this caller's
    entitlements cover its league (so the UI can show a lock before they tap it)."""
    locked = not league_unlocked(entitlements, user_context, match.sport_key, match.id)
    return {
        "id": match.id,
        "date": _as_utc(match.date),
        "home_team": match.home_team,
        "away_team": match.away_team,
        "status": match.status,
        "sport_key": match.sport_key,
        "locked": locked,
        "required_plan": locked_required_plan(match.sport_key) if locked else None,
    }


def list_page(
    items: list[dict],
    entitlements: dict,
    user_context: UserContext,
    next_offset: int | None = None,
) -> dict:
    """The envelope every list endpoint returns."""
    return {
        "items": items,
        "needs_league_choice": needs_league_choice(entitlements, user_context),
        "next_offset": next_offset,
    }


def _add_betting_fields(out: dict, prediction: Any, usable: bool) -> None:
    if not usable:  # same rule as the probabilities: no prediction, no betting advice
        out["fair_probabilities"] = None
        out["edge_percent"] = None
        out["recommended_selection"] = None
        out["kelly_stake_percent"] = None
        return
    out["fair_probabilities"] = {
        "home": 1.0 / prediction.fair_home if prediction.fair_home else None,
        "draw": 1.0 / prediction.fair_draw if prediction.fair_draw else None,
        "away": 1.0 / prediction.fair_away if prediction.fair_away else None,
    }
    out["edge_percent"] = {
        "home": (
            round(prediction.edge_home * 100, 4)
            if prediction.edge_home is not None
            else None
        ),
        "draw": (
            round(prediction.edge_draw * 100, 4)
            if prediction.edge_draw is not None
            else None
        ),
        "away": (
            round(prediction.edge_away * 100, 4)
            if prediction.edge_away is not None
            else None
        ),
    }
    out["recommended_selection"] = normalize_outcome(prediction.recommended_selection)
    out["kelly_stake_percent"] = prediction.recommended_stake_percent


def _add_max_fields(out: dict, prediction: Any, betting_fields: bool) -> dict:
    out["model_version"] = MODEL_VERSION
    # Per-prediction feature multipliers (form/H2H/rest/xG/injury) aren't
    # persisted anywhere yet — main.py computes them transiently and
    # discards them. Recomputing them here would need a DB session, which
    # this function deliberately never takes. Real values need a schema
    # change (store them at prediction time); until then this is honestly
    # null rather than fabricated.
    out["feature_breakdown"] = None
    out["settlement"] = {
        "result_settled": prediction.result_settled,
        "actual_outcome": normalize_outcome(prediction.actual_outcome),
        "settled_at": _as_utc(prediction.settled_at),
    }
    # was_win / profit describe a staked bet, so they go with the betting fields.
    if config.BETTING_FIELDS_ENABLED and betting_fields:
        out["settlement"]["was_win"] = prediction.was_win
        out["settlement"]["profit"] = prediction.profit
    return out
