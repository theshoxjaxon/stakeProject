"""Scoring rules, checked against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import scoring as sc

P = (0.5, 0.3, 0.2)


@pytest.mark.parametrize(
    "outcome, expected",
    [(0, -math.log(0.5)), (1, -math.log(0.3)), (2, -math.log(0.2))],
)
def test_log_loss(outcome, expected) -> None:
    assert sc.log_loss(P, outcome) == pytest.approx(expected)
    assert sc.log_loss(P, 0) == pytest.approx(0.693147, abs=1e-6)


@pytest.mark.parametrize(
    "outcome, expected",
    [
        (0, 0.25 + 0.09 + 0.04),  # (.5-1)^2 + .3^2 + .2^2
        (1, 0.25 + 0.49 + 0.04),  # .5^2 + (.3-1)^2 + .2^2
        (2, 0.25 + 0.09 + 0.64),  # .5^2 + .3^2 + (.2-1)^2
    ],
)
def test_brier(outcome, expected) -> None:
    assert sc.brier(P, outcome) == pytest.approx(expected)


@pytest.mark.parametrize(
    "outcome, expected",
    [
        (0, (0.25 + 0.04) / 2),  # cum P (.5,.8) vs cum O (1,1)
        (1, (0.25 + 0.04) / 2),  # cum P (.5,.8) vs cum O (0,1)
        (2, (0.25 + 0.64) / 2),  # cum P (.5,.8) vs cum O (0,0)
    ],
)
def test_rps(outcome, expected) -> None:
    assert sc.rps(P, outcome) == pytest.approx(expected)


def test_rps_cares_about_the_order_of_outcomes() -> None:
    # Home wins: leaning towards the draw is closer than leaning towards the away win.
    assert sc.rps((0.2, 0.6, 0.2), 0) < sc.rps((0.2, 0.2, 0.6), 0)
    # The other two rules cannot tell those apart.
    assert sc.brier((0.2, 0.6, 0.2), 0) == pytest.approx(sc.brier((0.2, 0.2, 0.6), 0))


def test_a_perfect_forecast_scores_zero() -> None:
    for outcome in range(3):
        probs = tuple(1.0 if k == outcome else 0.0 for k in range(3))
        assert sc.rps(probs, outcome) == pytest.approx(0.0)
        assert sc.brier(probs, outcome) == pytest.approx(0.0)
        assert sc.log_loss(probs, outcome) == pytest.approx(0.0, abs=1e-12)


def test_the_uniform_forecast_when_the_home_side_wins() -> None:
    third = (1 / 3, 1 / 3, 1 / 3)
    assert sc.log_loss(third, 0) == pytest.approx(math.log(3))
    assert sc.brier(third, 0) == pytest.approx(6 / 9)
    assert sc.rps(third, 0) == pytest.approx(5 / 18)  # ((2/3)^2 + (1/3)^2) / 2


def test_a_zero_probability_on_the_real_outcome_is_large_not_infinite() -> None:
    assert math.isfinite(sc.log_loss((0.0, 0.5, 0.5), 0))


def test_top_pick_breaks_ties_home_draw_away() -> None:
    assert sc.top_pick((0.4, 0.4, 0.2)) == 0
    assert sc.top_pick((0.2, 0.4, 0.4)) == 1
    assert sc.top_pick((0.1, 0.3, 0.6)) == 2


def test_summarize_aggregates_by_hand() -> None:
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    outcomes = np.array(
        [0, 1]
    )  # first forecast right, second wrong (picks away, draw happened)
    s = sc.summarize(probs, outcomes)

    assert s["n"] == 2
    assert s["rps"] == pytest.approx((0.145 + sc.rps((0.2, 0.3, 0.5), 1)) / 2)
    assert s["log_loss"] == pytest.approx((-math.log(0.5) - math.log(0.3)) / 2)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["draw_rate"] == 0.0
    assert sc.summarize(np.empty((0, 3)), np.empty(0, dtype=int))["n"] == 0


def test_calibration_bins_compare_predicted_with_actual_frequency() -> None:
    probs = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    outcomes = np.array([0, 1])  # the 90% call came in once out of twice
    table = {row["bin"]: row for row in sc.calibration_table(probs, outcomes, bins=10)}

    top = table["0.9-1.0"]
    assert top["n"] == 2 and top["predicted"] == pytest.approx(0.9)
    assert top["actual"] == pytest.approx(0.5)
    low = table["0.0-0.1"]
    assert low["n"] == 4 and low["actual"] == pytest.approx(
        0.25
    )  # draw/away hit once in 4
    assert sum(r["n"] for r in table.values()) == 6
