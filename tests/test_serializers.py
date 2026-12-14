"""Tests for src/api/serializers.py — the single source of tier-gated fields.

serialize_prediction(prediction, plan) is the ONLY place plan logic lives:
free/pro/max each add fields on top of the last, and free additionally
withholds 1X2 probabilities until 24h after kickoff ("delayed 24h").
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src import config
from src.api.serializers import MODEL_VERSION
from tests.serialize_helper import serialize_prediction


def _prediction(**overrides):
    """A fake Prediction-shaped object — serialize_prediction must be a pure
    function of its fields plus a pre-loaded .match, never touching a session."""
    now = datetime.now(timezone.utc)
    defaults = dict(
        id=1,
        match_id="match-1",
        kickoff=now + timedelta(hours=2),  # future by default: not yet delayed-eligible
        league="soccer_epl",
        home_prob=0.45,
        draw_prob=0.30,
        away_prob=0.25,
        fair_home=2.2,
        fair_draw=3.4,
        fair_away=4.0,
        edge_home=0.07,
        edge_draw=-0.02,
        edge_away=0.01,
        recommended_selection="home",
        recommended_stake_percent=3.5,
        result_settled=False,
        actual_outcome=None,
        was_win=None,
        profit=0.0,
        settled_at=None,
        match=SimpleNamespace(
            home_team="Arsenal", away_team="Chelsea", home_score=None, away_score=None
        ),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# --- free ---------------------------------------------------------------------


def test_free_tier_has_only_base_fields() -> None:
    out = serialize_prediction(_prediction(), plan="free")

    assert out["id"] == 1
    assert out["match_id"] == "match-1"
    assert out["fixture"] == {"home_team": "Arsenal", "away_team": "Chelsea"}
    assert out["league"] == "soccer_epl"
    assert "kickoff" in out
    assert "fair_probabilities" not in out
    assert "edge_percent" not in out
    assert "kelly_stake_percent" not in out
    assert "model_version" not in out
    assert "feature_breakdown" not in out
    assert "settlement" not in out


def test_free_tier_is_live_in_its_chosen_league() -> None:
    """delay_hours is 0 for every plan: the chosen league is served in full, before kickoff."""
    future_kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
    out = serialize_prediction(_prediction(kickoff=future_kickoff), plan="free")

    assert out["probabilities"] == {"home": 0.45, "draw": 0.30, "away": 0.25}
    assert out["delayed"] is False
    assert out["locked"] is False and out["required_plan"] is None


# --- delay_hours (an entitlement; no plan uses it at launch) ------------------------


@pytest.fixture()
def delayed_free(monkeypatch):
    """Give the free plan a 24h delay to exercise the mechanism."""
    monkeypatch.setitem(config.ENTITLEMENTS["free"], "delay_hours", 24)


def test_a_delayed_plan_withholds_probabilities_before_the_delay_has_passed(
    delayed_free,
) -> None:
    recent_kickoff = datetime.now(timezone.utc) - timedelta(hours=1)
    out = serialize_prediction(_prediction(kickoff=recent_kickoff), plan="free")

    assert out["probabilities"] is None
    assert out["delayed"] is True


def test_a_delayed_plan_reveals_probabilities_once_the_delay_has_passed(
    delayed_free,
) -> None:
    old_kickoff = datetime.now(timezone.utc) - timedelta(hours=25)
    out = serialize_prediction(_prediction(kickoff=old_kickoff), plan="free")

    assert out["probabilities"] == {"home": 0.45, "draw": 0.30, "away": 0.25}
    assert out["delayed"] is False


def test_a_delayed_plan_withholds_probabilities_for_future_kickoff(
    delayed_free,
) -> None:
    future_kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
    out = serialize_prediction(_prediction(kickoff=future_kickoff), plan="free")

    assert out["probabilities"] is None
    assert out["delayed"] is True


# --- pro ------------------------------------------------------------------------


def test_pro_tier_has_no_betting_fields_by_default() -> None:
    out = serialize_prediction(_prediction(), plan="pro")

    for key in (
        "fair_probabilities", "edge_percent", "recommended_selection", "kelly_stake_percent"
    ):  # fmt: skip
        assert key not in out
    assert out["probabilities"] is not None  # the model's numbers are still served


def test_pro_tier_adds_fair_edge_and_stake_fields_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", True)
    out = serialize_prediction(_prediction(), plan="pro")

    assert out["fair_probabilities"] == {
        "home": 1.0 / 2.2,
        "draw": 1.0 / 3.4,
        "away": 1.0 / 4.0,
    }
    assert out["edge_percent"] == {"home": 7.0, "draw": -2.0, "away": 1.0}
    assert out["recommended_selection"] == "H"  # stored as 'home', served as H
    assert out["kelly_stake_percent"] == 3.5
    assert "model_version" not in out
    assert "feature_breakdown" not in out
    assert "settlement" not in out


def test_pro_tier_never_delays_probabilities() -> None:
    """'live' — no 24h delay applies above free."""
    future_kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
    out = serialize_prediction(_prediction(kickoff=future_kickoff), plan="pro")

    assert out["probabilities"] == {"home": 0.45, "draw": 0.30, "away": 0.25}
    assert out["delayed"] is False


# --- max ----------------------------------------------------------------------


def test_max_tier_adds_model_version_features_and_settlement() -> None:
    settled_at = datetime.now(timezone.utc)
    out = serialize_prediction(
        _prediction(
            result_settled=True,
            actual_outcome="H",
            was_win=True,
            profit=245.0,
            settled_at=settled_at,
        ),
        plan="max",
    )

    assert out["model_version"] == MODEL_VERSION
    assert out["feature_breakdown"] is None  # not yet persisted — see docstring
    # was_win / profit describe a staked bet: with the betting fields, off by default.
    assert out["settlement"] == {
        "result_settled": True,
        "actual_outcome": "H",
        "settled_at": settled_at,
    }
    assert "fair_probabilities" not in out
    assert "kelly_stake_percent" not in out


def test_max_tier_includes_betting_fields_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", True)
    out = serialize_prediction(_prediction(), plan="max")

    assert "fair_probabilities" in out
    assert "kelly_stake_percent" in out
    assert out["recommended_selection"] == "H"  # stored 'home' is served canonically


def test_max_settlement_reports_the_canonical_code_for_either_stored_form() -> None:
    for stored in ("home", "H"):
        out = serialize_prediction(
            _prediction(result_settled=True, actual_outcome=stored), plan="max"
        )
        assert out["settlement"]["actual_outcome"] == "H"


def test_max_tier_never_delays_probabilities() -> None:
    future_kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
    out = serialize_prediction(_prediction(kickoff=future_kickoff), plan="max")

    assert out["delayed"] is False


# --- track-record fields: every tier ------------------------------------------

_RESULT_KEYS = {
    "score", "result", "predicted_outcome", "predicted_probability", "prediction_correct",
}  # fmt: skip


def _finished(actual="home", **overrides):
    """A settled fixture that finished 2-1, kicked off 48h ago (free delay is over)."""
    fields = dict(
        kickoff=datetime.now(timezone.utc) - timedelta(hours=48),
        result_settled=True,
        actual_outcome=actual,
        was_win=True,
        profit=245.0,
        match=SimpleNamespace(
            home_team="Arsenal", away_team="Chelsea", home_score=2, away_score=1
        ),
    )
    fields.update(overrides)
    return _prediction(**fields)


def test_every_tier_gets_score_result_and_whether_the_model_was_right() -> None:
    for plan in ("free", "pro", "max"):
        out = serialize_prediction(_finished("home"), plan=plan)

        assert out["score"] == {"home": 2, "away": 1}, plan
        assert out["result"] == "H", plan
        assert out["predicted_outcome"] == "H", plan  # home_prob 0.45 is the highest
        assert out["predicted_probability"] == 0.45, plan
        assert out["prediction_correct"] is True, plan


def test_prediction_correct_is_false_when_the_model_picked_the_wrong_side() -> None:
    out = serialize_prediction(_finished("away"), plan="free")

    assert out["result"] == "A"
    assert out["predicted_outcome"] == "H"
    assert out["prediction_correct"] is False


def test_free_and_pro_never_get_was_win_or_profit(monkeypatch) -> None:
    for flag in (False, True):
        monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", flag)
        for plan in ("free", "pro"):
            out = serialize_prediction(_finished(), plan=plan)
            assert "was_win" not in str(out) and "profit" not in str(out), plan
            assert "settlement" not in out, plan


def test_max_gets_was_win_and_profit_only_when_betting_fields_are_enabled(
    monkeypatch,
) -> None:
    settlement = serialize_prediction(_finished(), plan="max")["settlement"]
    assert "was_win" not in settlement and "profit" not in settlement

    monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", True)
    settlement = serialize_prediction(_finished(), plan="max")["settlement"]
    assert settlement["was_win"] is True
    assert settlement["profit"] is not None


def test_a_delayed_plans_pick_follows_the_probability_delay(delayed_free) -> None:
    """The pick is derived from the probabilities, so it must not leak them early."""
    recent = _finished(kickoff=datetime.now(timezone.utc) - timedelta(hours=1))
    out = serialize_prediction(recent, plan="free")

    assert out["probabilities"] is None
    assert out["predicted_outcome"] is None
    assert out["predicted_probability"] is None
    assert out["prediction_correct"] is None  # would reveal the pick
    # ...while the match facts are public:
    assert out["score"] == {"home": 2, "away": 1}
    assert out["result"] == "H"


def test_pro_sees_the_pick_before_kickoff_and_nothing_is_guessed() -> None:
    out = serialize_prediction(_prediction(), plan="pro")  # upcoming, unsettled

    assert out["predicted_outcome"] == "H"
    assert out["score"] is None
    assert out["result"] is None
    assert out["prediction_correct"] is None


def test_unsettled_prediction_has_no_result_even_if_actual_outcome_is_set() -> None:
    out = serialize_prediction(
        _finished(), plan="pro"
    )  # sanity: settled -> result present
    assert out["result"] == "H"

    unsettled = _finished()
    unsettled.result_settled = False
    out = serialize_prediction(unsettled, plan="pro")
    assert out["result"] is None
    assert out["prediction_correct"] is None


def test_tied_probabilities_pick_home_then_draw_then_away() -> None:
    out = serialize_prediction(
        _finished(home_prob=0.3, draw_prob=0.4, away_prob=0.4), plan="pro"
    )

    assert out["predicted_outcome"] == "D"
    assert out["predicted_probability"] == 0.4


# --- both stored forms of actual_outcome give the same, correct answer ----------
# settle_bets.py / main.py write 'H'/'D'/'A'; older writers wrote 'home'/'draw'/'away'.


@pytest.mark.parametrize(
    "stored, result, correct",
    [
        ("H", "H", True), ("home", "H", True),      # the model's pick (home, 0.45) was right
        ("A", "A", False), ("away", "A", False),
        ("D", "D", False), ("draw", "D", False),
        ("Home", "H", True), (" h ", "H", True),   # tolerant of case/whitespace
    ],
)  # fmt: skip
def test_result_and_prediction_correct_read_both_stored_forms(
    stored, result, correct
) -> None:
    out = serialize_prediction(_finished(stored), plan="free")

    assert out["result"] == result
    assert out["predicted_outcome"] == "H"
    assert out["prediction_correct"] is correct


@pytest.mark.parametrize("stored", ["", "X", "1", "winner"])
def test_an_unrecognised_stored_outcome_is_null_not_a_guess(stored) -> None:
    out = serialize_prediction(_finished(stored), plan="free")

    assert out["result"] is None
    assert out["prediction_correct"] is None
