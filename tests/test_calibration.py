"""Temperature scaling, checked against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import calibration as cal


def test_temperature_one_is_a_no_op() -> None:
    assert cal.apply_temperature((0.5, 0.3, 0.2), 1.0) == (0.5, 0.3, 0.2)


def test_temperature_two_takes_the_square_root_and_renormalises() -> None:
    roots = [math.sqrt(0.5), math.sqrt(0.3), math.sqrt(0.2)]
    total = sum(roots)  # 1.702044
    got = cal.apply_temperature((0.5, 0.3, 0.2), 2.0)

    assert got == pytest.approx(tuple(r / total for r in roots))
    assert got == pytest.approx((0.41545, 0.32181, 0.26275), abs=1e-5)
    assert sum(got) == pytest.approx(1.0)


def test_higher_temperature_flattens_lower_sharpens() -> None:
    p = (0.6, 0.25, 0.15)
    assert (
        max(cal.apply_temperature(p, 3.0)) < max(p) < max(cal.apply_temperature(p, 0.5))
    )
    assert cal.apply_temperature(p, 1e6) == pytest.approx(
        (1 / 3, 1 / 3, 1 / 3), abs=1e-4
    )


def test_a_non_positive_temperature_is_refused() -> None:
    with pytest.raises(ValueError):
        cal.apply_temperature((0.5, 0.3, 0.2), 0.0)


def _forecasts(forecast, outcome_counts):
    outcomes = np.repeat([0, 1, 2], outcome_counts)
    return np.tile(forecast, (len(outcomes), 1)), outcomes


def test_fit_finds_t_above_one_for_an_overconfident_model() -> None:
    probs, outcomes = _forecasts((0.9, 0.05, 0.05), (70, 15, 15))
    assert cal.fit_temperature(probs, outcomes) > 1.5


def test_fit_finds_t_below_one_for_an_underconfident_model() -> None:
    probs, outcomes = _forecasts((0.5, 0.25, 0.25), (90, 5, 5))
    assert cal.fit_temperature(probs, outcomes) < 0.8


def test_fit_leaves_a_calibrated_model_alone() -> None:
    probs, outcomes = _forecasts((0.7, 0.2, 0.1), (70, 20, 10))
    assert cal.fit_temperature(probs, outcomes) == pytest.approx(1.0, abs=0.02)


# --- the report section built on it ------------------------------------------------


def _rows(n_before, n_after, forecast=(0.8, 0.1, 0.1), outcome_cycle=(0, 0, 0, 1, 2)):
    from datetime import datetime, timedelta

    rows = []
    for i in range(n_before + n_after):
        kickoff = (
            datetime(2026, 6, 1) + timedelta(days=i - n_before) + timedelta(hours=12)
        )
        rows.append({"kickoff": kickoff, "outcome": outcome_cycle[i % len(outcome_cycle)],
                     "elo_poisson": forecast, "dixon_coles": forecast, "dixon_coles_features": forecast,
                     "base_rates": (0.45, 0.25, 0.30), "market": forecast, "excluded": False})  # fmt: skip
    return rows


def test_temperature_study_fits_before_the_split_and_scores_after_it() -> None:
    from datetime import datetime

    from src import backtest

    # 60% home wins against an 80% forecast: overconfident, so T must come out above 1.
    lines, study = backtest.calibration_section(_rows(100, 50), datetime(2026, 6, 1))

    assert (study["n_fit"], study["n_held"]) == (100, 50)
    assert study["temperature"] > 1.0
    assert (
        study["improved"] and study["after"]["log_loss"] < study["before"]["log_loss"]
    )
    assert any("MODEL_TEMPERATURE=" in line for line in lines)


def test_the_held_out_rows_play_no_part_in_the_fit() -> None:
    from datetime import datetime

    from src import backtest

    split = datetime(2026, 6, 1)
    base = _rows(100, 50)
    changed = [
        dict(r, outcome=2) if r["kickoff"] >= split else r for r in base
    ]  # rewrite only the held-out outcomes

    assert backtest.calibration_section(base, split)[1]["temperature"] == pytest.approx(
        backtest.calibration_section(changed, split)[1]["temperature"]
    )


def test_a_temperature_that_does_not_help_the_held_out_part_is_not_adopted() -> None:
    from datetime import datetime

    from src import backtest

    # Before the split the model is overconfident (T > 1 fits); after it, it is underconfident.
    early = _rows(100, 0)
    late = [dict(r, outcome=0) for r in _rows(0, 50)]
    for r in late:
        r["kickoff"] = r["kickoff"].replace(year=2026, month=7)
    _, study = backtest.calibration_section(early + late, datetime(2026, 6, 15))

    assert study["temperature"] > 1.0 and study["improved"] is False
