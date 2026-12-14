"""Outcome codes, settlement, and the fetch-then-settle cycle (no network)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.api.serializers import serialize_prediction
from src.models import Base, Bet, Match, Prediction, TeamRating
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
        eng,
        tables=[
            Match.__table__,
            Prediction.__table__,
            Bet.__table__,
            TeamRating.__table__,
        ],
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


# --- the fetch-then-settle cycle ---------------------------------------------------


def test_sports_needing_scores_only_lists_finished_looking_unsettled_predictions(
    engine,
) -> None:
    from src.settle_cycle import sports_needing_scores

    with Session(engine) as session:
        _add(session, "due", status="scheduled", score=None, sport="soccer_epl")
        _add(session, "playing", status="scheduled", score=None,
             kickoff_ago=timedelta(hours=1), sport="soccer_spain_la_liga")  # fmt: skip
        _add(session, "too_old", status="scheduled", score=None,
             kickoff_ago=timedelta(days=9), sport="soccer_germany_bundesliga")  # fmt: skip
        _add(session, "done", status="completed", sport="soccer_uefa_champs_league")
        _add(session, "settled", status="scheduled", score=None, settled=True,
             sport="soccer_uefa_europa_league")  # fmt: skip
        _add(session, "nokey", status="scheduled", score=None, sport=None)
        session.commit()

        assert sports_needing_scores(session) == ["soccer_epl"]


def _patch_cycle(monkeypatch, engine, fetch):
    monkeypatch.setattr("src.settle_cycle.get_engine", lambda *_a, **_k: engine)
    monkeypatch.setattr("src.settle_cycle.init_db", lambda *_a, **_k: None)
    monkeypatch.setattr("src.fetch_data.fetch_historical_scores", fetch)


def test_cycle_fetches_only_the_sports_that_need_it_then_settles(
    engine, monkeypatch
) -> None:
    from src.settle_cycle import run_settle_cycle

    with Session(engine) as session:
        _add(session, "due", status="scheduled", score=None, sport="soccer_epl")
        _add(session, "idle", status="scheduled", score=None,
             kickoff_ago=timedelta(hours=1), sport="soccer_spain_la_liga")  # fmt: skip
        session.commit()
    calls = []

    def fake_fetch(sport_keys):
        calls.append(list(sport_keys))
        with Session(engine) as s:  # the scores arrive
            m = s.get(Match, "due")
            m.status, m.home_score, m.away_score = "completed", 1, 0
            s.commit()
        return {"matches_updated": 1, "sports_processed": len(sport_keys)}

    _patch_cycle(monkeypatch, engine, fake_fetch)
    result = run_settle_cycle()

    assert calls == [["soccer_epl"]]  # not La Liga: nothing there is finished yet
    assert result["settled"] == 1 and result["fetch_error"] is None
    with Session(engine) as session:
        pred = session.query(Prediction).filter_by(match_id="due").one()
        assert pred.result_settled and pred.actual_outcome == "H"


def test_cycle_spends_no_credits_when_nothing_is_pending(engine, monkeypatch) -> None:
    from src.settle_cycle import run_settle_cycle

    def must_not_be_called(_sports):
        raise AssertionError("scores fetched with nothing pending")

    _patch_cycle(monkeypatch, engine, must_not_be_called)

    assert run_settle_cycle()["settled"] == 0


def test_cycle_with_fetch_false_only_settles(engine, monkeypatch) -> None:
    from src.settle_cycle import run_settle_cycle

    with Session(engine) as session:
        _add(session, "due", status="scheduled", score=None)
        _add(session, "have", status="completed", score=(0, 0), selection=None)
        session.commit()

    def must_not_be_called(_sports):
        raise AssertionError("fetch=False must not call the API")

    _patch_cycle(monkeypatch, engine, must_not_be_called)
    result = run_settle_cycle(fetch=False)

    assert result["settled"] == 1 and result["sports_fetched"] == []


def test_a_failed_fetch_is_reported_and_stored_results_still_settle(
    engine, monkeypatch
) -> None:
    from src.settle_cycle import run_settle_cycle

    with Session(engine) as session:
        _add(session, "due", status="scheduled", score=None, sport="soccer_epl")
        _add(
            session,
            "have",
            status="completed",
            score=(1, 0),
            selection="H",
            sport="soccer_epl",
        )
        session.commit()

    def boom(_sports):
        raise RuntimeError("Odds API authentication failed (401)")

    _patch_cycle(monkeypatch, engine, boom)
    result = run_settle_cycle()

    assert result["fetch_error"].startswith("RuntimeError")
    assert result["settled"] == 1  # the already-finished match


def test_predictions_beyond_the_scores_window_are_counted_not_dropped(
    engine, monkeypatch
) -> None:
    from src.settle_cycle import run_settle_cycle

    with Session(engine) as session:
        _add(
            session,
            "old",
            status="scheduled",
            score=None,
            kickoff_ago=timedelta(days=9),
        )
        session.commit()
    _patch_cycle(monkeypatch, engine, lambda _s: pytest.fail("nothing fetchable"))

    assert run_settle_cycle()["beyond_lookback"] == 1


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
