"""Tier-gated prediction serialization — the ONLY place field-level tier gating lives.

serialize_prediction(prediction, plan) is a pure function: every plan check
for what a caller sees lives here, never scattered through the routers.
(Endpoint-level plan gating — require_plan, daily quotas — is in src/api/deps.py.)
Callers just call ``serialize_prediction(p, plan)`` and ship the result.

Tiers are additive — pro is free plus more, premium is pro plus more:

- free:    fixture, kickoff, 1X2 probabilities — but only 24h after kickoff
           ("delayed 24h": before that, probabilities are withheld entirely).
           Plus, for EVERY tier: the final score, the actual result (H/D/A),
           and — as soon as the probabilities are visible — the model's
           predicted outcome, its probability, and whether it was right.
- pro:     "live": no delay, ever. With BETTING_FIELDS_ENABLED on, also fair%,
           edge%, the recommended selection and kelly stake% (pro and premium
           only). Off by default: no tier sees them.
- premium: + model_version, settlement (result_settled, actual_outcome,
           settled_at; plus was_win and profit with BETTING_FIELDS_ENABLED) —
           feature_breakdown is reserved and currently always null.

was_win and profit (the staked-bet outcome) are premium-only and, like the other
betting fields, only served when BETTING_FIELDS_ENABLED is on; the all-tier
`prediction_correct` is about the model's pick, not a bet.

Requires ``prediction.match`` to already be loaded (e.g. via
``selectinload(Prediction.match)`` in the caller's query) — this function
never touches a session or does its own lazy loading, by design.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from src import config
from src.outcomes import normalize_outcome

# Single source of truth for the model identifier — the legacy /predict
# endpoint imports this too, rather than hardcoding its own copy.
MODEL_VERSION = "dixon-coles-v1" if config.MODEL_PATH == "dc" else "elo-poisson-v1"

_FREE_TIER_DELAY = timedelta(hours=24)

# `unavailable_reason` values: why a row carries no published pick (null otherwise).
INVALID_PROBABILITIES = "invalid_probabilities"


def _as_utc(dt: datetime) -> datetime:
    """Normalize to aware UTC (naive DateTime columns are stored as UTC)."""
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


def _probabilities_visible(prediction: Any, plan: str) -> bool:
    """
    free: only once the fixture is >=24h in the past ("delayed 24h" — a
    historical/research feed, not a live one). pro/premium: always ("live").

    Keyed off kickoff, not created_at: predictions are updated in place
    (main.py upserts the same row), so created_at reflects when the fixture
    first entered the system, not when these probabilities were computed —
    it can't honestly answer "how fresh is this number." Kickoff can.
    """
    if plan != "free":
        return True
    if prediction.kickoff is None:
        return False
    return datetime.now(timezone.utc) - _as_utc(prediction.kickoff) >= _FREE_TIER_DELAY


def _result_fields(prediction: Any, probabilities_visible: bool) -> dict:
    """The track-record fields every plan gets (never was_win / profit).

    score / result are public facts about a finished match: no delay. The
    predicted outcome is the model's most likely side (ties: home, draw, away),
    so it — and `prediction_correct`, which would reveal it — follow the same
    visibility as the probabilities themselves. Unknown values are None, not
    guessed.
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
    if probabilities_visible:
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
        "predicted_outcome": predicted,
        "predicted_probability": predicted_probability,
        "prediction_correct": (
            predicted == actual
            if predicted is not None and actual is not None
            else None
        ),
    }


def serialize_prediction(prediction: Any, plan: str) -> dict:
    """Serialize one prediction for a caller on `plan` ('free' | 'pro' | 'premium')."""
    usable = _probabilities_usable(prediction)
    tier_visible = _probabilities_visible(prediction, plan)
    probabilities_visible = tier_visible and usable

    out: dict = {
        "id": prediction.id,
        "match_id": prediction.match_id,
        "fixture": {
            "home_team": prediction.match.home_team,
            "away_team": prediction.match.away_team,
        },
        "kickoff": prediction.kickoff,
        "league": prediction.league,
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

    if plan == "free":
        return out

    # pro and premium both get this — but only when betting fields are switched on
    # (BETTING_FIELDS_ENABLED, default off): the model math is untouched, the
    # fields are simply not served.
    if config.BETTING_FIELDS_ENABLED:
        _add_betting_fields(out, prediction, usable)

    if plan == "pro":
        return out

    return _add_premium_fields(out, prediction)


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


def _add_premium_fields(out: dict, prediction: Any) -> dict:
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
        "settled_at": prediction.settled_at,
    }
    # was_win / profit describe a staked bet, so they go with the betting fields.
    if config.BETTING_FIELDS_ENABLED:
        out["settlement"]["was_win"] = prediction.was_win
        out["settlement"]["profit"] = prediction.profit
    return out
