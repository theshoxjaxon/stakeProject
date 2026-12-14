"""Walk-forward backtest: no leakage from the future, correct windows and baselines."""

from __future__ import annotations

import dataclasses
import random
from datetime import datetime, timedelta

import pytest

from src import backtest as bt

TEAMS = ["Arsenal", "Chelsea", "Everton", "Fulham", "Liverpool", "Brentford"]


def _season(seed=1, start=datetime(2025, 1, 4), rounds=18) -> list[bt.Game]:
    """A small round-robin league with fixed, reproducible scores."""
    rng = random.Random(seed)
    games, day = [], start
    for r in range(rounds):
        order = TEAMS[:]
        rng.shuffle(order)
        for i in range(0, len(order), 2):
            games.append(
                bt.Game("E0", day + timedelta(hours=15), order[i], order[i + 1],
                        rng.choice([0, 1, 1, 2, 3]), rng.choice([0, 0, 1, 2]),
                        (2.0, 3.4, 3.8))
            )  # fmt: skip
        day += timedelta(days=7)
    return games


EVAL_FROM = datetime(2025, 3, 1)


def _walk(games, **kw):
    return bt.walk_forward(games, EVAL_FROM, refit="weekly", min_matches=0, **kw)


def _forecasts(rows):
    return {
        (r["kickoff"], r["home"]): {
            m: r[m] for m in ("elo_poisson", "dixon_coles", "dixon_coles_features")
        }
        for r in rows
    }


def test_a_future_result_never_changes_an_earlier_or_same_window_forecast() -> None:
    games = _season()
    changed_game = games[-1]  # the very last match of the season
    altered = [
        dataclasses.replace(g, home_score=9, away_score=0) if g is changed_game else g
        for g in games
    ]

    base, _ = _walk(games)
    moved, _ = _walk(altered)
    before, after = _forecasts(base), _forecasts(moved)

    window_start = max(
        w0
        for w0, _ in bt.windows(EVAL_FROM, changed_game.kickoff, "weekly")
        if w0 <= changed_game.kickoff
    )
    same_or_earlier = [k for k in before if k[0] < window_start + timedelta(days=7)]
    assert same_or_earlier  # the check is not vacuous
    for key in same_or_earlier:
        assert (
            before[key] == after[key]
        ), f"forecast for {key} moved when a later result changed"


def test_a_past_result_does_change_later_forecasts() -> None:
    """The mirror image: proves the comparison above could detect a difference."""
    games = _season()
    early = games[0]
    altered = [
        dataclasses.replace(g, home_score=9, away_score=0) if g is early else g
        for g in games
    ]

    before, after = _forecasts(_walk(games)[0]), _forecasts(_walk(altered)[0])

    assert any(before[k] != after[k] for k in before)


def test_training_data_is_strictly_before_the_window(monkeypatch) -> None:
    seen = []
    real = bt.run_window

    def spy(job):
        training, test, w0, *_ = job
        seen.append(
            (max(g.kickoff for g in training), min(g.kickoff for g in test), w0)
        )
        return real(job)

    monkeypatch.setattr(bt, "run_window", spy)
    _walk(_season())

    assert seen and all(
        latest_train < w0 <= first_test for latest_train, first_test, w0 in seen
    )


def test_run_window_refuses_training_data_that_reaches_into_the_window() -> None:
    games = _season()
    w0 = datetime(2025, 3, 1)
    leaky = [g for g in games if g.kickoff < w0 + timedelta(days=3)]
    test = [g for g in games if w0 <= g.kickoff < w0 + timedelta(days=7)]

    with pytest.raises(AssertionError, match="reaches into the window"):
        bt.run_window((leaky, test, w0, 0, None))


def test_windows_cover_the_period_without_gaps_or_overlap() -> None:
    weekly = list(bt.windows(datetime(2025, 7, 1), datetime(2025, 7, 20), "weekly"))
    assert [w[0] for w in weekly] == [
        datetime(2025, 7, 1),
        datetime(2025, 7, 8),
        datetime(2025, 7, 15),
    ]
    assert all(a[1] == b[0] for a, b in zip(weekly, weekly[1:]))

    monthly = list(bt.windows(datetime(2025, 7, 1), datetime(2025, 9, 15), "monthly"))
    assert [w[0] for w in monthly] == [
        datetime(2025, 7, 1),
        datetime(2025, 8, 1),
        datetime(2025, 9, 1),
    ]


def test_market_probabilities_remove_the_margin() -> None:
    p = bt.market_probs((2.0, 3.0, 6.0))  # 1/2 + 1/3 + 1/6 = 1.0, no margin
    assert p == pytest.approx((0.5, 1 / 3, 1 / 6))
    q = bt.market_probs((1.9, 3.4, 4.2))  # a margin: raw inverse odds sum above 1
    assert sum(q) == pytest.approx(1.0) and q[0] > q[1] > q[2]
    assert bt.market_probs(None) is None


def test_base_rates_come_from_the_training_data_only() -> None:
    games = _season()
    rows, _ = _walk(games)
    first_window = min(r["kickoff"] for r in rows)
    w0 = max(
        w for w, _ in bt.windows(EVAL_FROM, first_window, "weekly") if w <= first_window
    )
    train = [g for g in games if g.kickoff < w0]
    expected = tuple(sum(g.outcome == k for g in train) / len(train) for k in range(3))

    assert rows[0]["base_rates"] == pytest.approx(expected)


def test_teams_with_too_few_training_matches_are_flagged_excluded() -> None:
    rows, _ = bt.walk_forward(_season(), EVAL_FROM, refit="weekly", min_matches=10_000)
    assert rows and all(r["excluded"] for r in rows)
    rows, _ = bt.walk_forward(_season(), EVAL_FROM, refit="weekly", min_matches=1)
    assert not any(r["excluded"] for r in rows)


def test_the_report_renders_with_every_model_and_a_calibration_table() -> None:
    import argparse

    rows, infos = _walk(_season())
    args = argparse.Namespace(
        leagues=["E0"],
        eval_from="2025-03-01",
        seasons=["2324"],
        refit="weekly",
        workers=1,
    )
    text = bt.render_report(rows, infos, args=args, runtime=1.0, min_matches=0)

    for label in bt.LABEL.values():
        assert label in text
    assert "## Verdict" in text and "Calibration" in text and "excluded" in text
