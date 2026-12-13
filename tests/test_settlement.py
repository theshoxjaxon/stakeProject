"""Outcome codes, settlement, and the fetch-then-settle cycle (no network)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.api.serializers import serialize_prediction
from src.models import Base, Bet, Match, Prediction
from src.outcomes import normalize_outcome, outcome_from_scores


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# --- src/outcomes.py -----------------------------------------------------------


@pytest.mark.parametrize(
    "value, code",
    [
        ("H", "H"), ("home", "H"), ("HOME", "H"), (" Home ", "H"),
        ("D", "D"), ("draw", "D"), ("A", "A"), ("away", "A"),
        (None, None), ("", None), ("X", None), ("1", None), (1, None),
    ],
)  # fmt: skip
def test_normalize_outcome(value, code) -> None:
    assert normalize_outcome(value) == code


def test_outcome_from_scores() -> None:
    assert outcome_from_scores(2, 1) == "H"
    assert outcome_from_scores(1, 1) == "D"
    assert outcome_from_scores(0, 3) == "A"


# --- fixtures --------------------------------------------------------------------


@pytest.fixture()
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(
        eng, tables=[Match.__table__, Prediction.__table__, Bet.__table__]
    )
    return eng


def _add(
    session,
    key,
    *,
    selection="H",
    status="completed",
    score=(2, 1),
    kickoff_ago=timedelta(hours=5),
    sport="soccer_epl",
    settled=False,
    stake=10.0,
):
    kickoff = _now() - kickoff_ago
    session.add(
        Match(
            id=key,
            date=kickoff,
            home_team=f"Home {key}",
            away_team=f"Away {key}",
            status=status,
            home_score=score[0] if score else None,
            away_score=score[1] if score else None,
            sport_key=sport,
        )
    )
    pred = Prediction(
        match_id=key,
        kickoff=kickoff,
        league=sport,
        home_prob=0.5, draw_prob=0.3, away_prob=0.2,
        market_home=2.0, market_draw=3.5, market_away=5.0,
        recommended_selection=selection,
        recommended_stake_amount=stake if selection else 0.0,
        result_settled=settled,
    )  # fmt: skip
    session.add(pred)
    session.flush()
    return pred


# --- settlement writes the canonical code, whichever form the pick was stored in --


@pytest.mark.parametrize("selection", ["H", "home"])
def test_a_winning_pick_settles_as_a_win_in_either_stored_form(
    engine, selection
) -> None:
    from src.settle_bets import settle_pending

    with Session(engine) as session:
        pred = _add(session, "m1", selection=selection, score=(2, 1), stake=10.0)
        assert settle_pending(session) == 1

        assert pred.actual_outcome == "H"
        assert pred.was_win is True
        assert pred.profit == pytest.approx(10.0 * (2.0 - 1))
        assert pred.result_settled is True
        # ...and the API reads it back correctly (this was the H/D/A bug):
        out = serialize_prediction(pred, "free")
        assert out["result"] == "H"
        assert (
            out["predicted_outcome"] is None
        )  # kicked off <24h ago: pick hidden for free
        # pro sees the pick, so correctness is visible:
        pro = serialize_prediction(pred, "pro")
        assert pro["result"] == "H"
        assert pro["predicted_outcome"] == "H"
        assert pro["prediction_correct"] is True


@pytest.mark.parametrize("selection", ["A", "away"])
def test_a_losing_pick_settles_as_a_loss_in_either_stored_form(
    engine, selection
) -> None:
    from src.settle_bets import settle_pending

    with Session(engine) as session:
        pred = _add(session, "m2", selection=selection, score=(2, 1), stake=10.0)
        settle_pending(session)

        assert pred.actual_outcome == "H"
        assert pred.was_win is False
        assert pred.profit == pytest.approx(-10.0)
        pro = serialize_prediction(pred, "pro")
        assert pro["result"] == "H"
        assert (
            pro["prediction_correct"] is True
        )  # the MODEL's most likely side (H) was right


@pytest.mark.parametrize("score, code", [((1, 1), "D"), ((0, 2), "A"), ((3, 0), "H")])
def test_every_result_is_written_as_h_d_or_a(engine, score, code) -> None:
    from src.settle_bets import settle_pending

    with Session(engine) as session:
        pred = _add(session, "m3", selection=None, score=score)
        settle_pending(session)

        assert pred.actual_outcome == code
        assert pred.was_win is None  # no bet recommended: outcome recorded, no win/loss


def test_unfinished_matches_are_left_unsettled(engine) -> None:
    from src.settle_bets import settle_pending

    with Session(engine) as session:
        pred = _add(session, "m4", status="scheduled", score=None)
        assert settle_pending(session) == 0
        assert pred.result_settled is False and pred.actual_outcome is None


# --- the legacy writers use the same codes ----------------------------------------


def test_legacy_prediction_saver_stores_and_settles_with_canonical_codes(
    engine,
) -> None:
    from src.prediction_saver import save_prediction, update_prediction_result

    with Session(engine) as session:
        match = Match(
            id="legacy", date=_now(), home_team="A", away_team="B", status="scheduled"
        )
        session.add(match)
        session.flush()
        pred = save_prediction(
            session, match,
            probs={"home": 0.5, "draw": 0.3, "away": 0.2},
            odds={"home": 2.0, "draw": 3.5, "away": 5.0},
            fair_odds={"home": 2.0, "draw": 3.5, "away": 5.0},
            edges={"home": 0.08, "draw": -0.01, "away": -0.02},
            stake_percent=3.0, selected_side="home", edge_threshold=0.05,
        )  # fmt: skip
        assert pred.recommended_selection == "H"
        assert pred.bet.selection == "H"

        assert update_prediction_result(session, "legacy", 2, 0) is True
        assert pred.actual_outcome == "H"
        assert pred.bet.status == "won"
