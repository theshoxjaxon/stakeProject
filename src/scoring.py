"""Probabilistic scoring rules for 1X2 forecasts (ordered H, D, A).

A forecast is a triple ``(p_home, p_draw, p_away)``; the outcome is the index of what
happened: 0 = home win, 1 = draw, 2 = away win. Lower is better for every score here.

- log_loss: -ln(probability given to what happened).
- brier:    sum over the three outcomes of (p - indicator)^2 (0 = perfect, 2 = worst).
- rps:      ranked probability score. Unlike the other two it knows H < D < A is ordered,
            so putting mass on a draw when the home side wins hurts less than on an away win.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

HOME, DRAW, AWAY = 0, 1, 2
_EPS = 1e-15  # a zero probability on the real outcome would otherwise be infinite


def log_loss(probs: Sequence[float], outcome: int) -> float:
    return -math.log(min(max(probs[outcome], _EPS), 1.0))


def brier(probs: Sequence[float], outcome: int) -> float:
    return sum((p - (1.0 if k == outcome else 0.0)) ** 2 for k, p in enumerate(probs))


def rps(probs: Sequence[float], outcome: int) -> float:
    """Mean squared gap between the cumulative forecast and the cumulative outcome."""
    n = len(probs)
    return sum(
        (sum(probs[: k + 1]) - (1.0 if outcome <= k else 0.0)) ** 2
        for k in range(n - 1)
    ) / (n - 1)


def top_pick(probs: Sequence[float]) -> int:
    """Most likely outcome; ties go home, draw, away."""
    return max(range(len(probs)), key=lambda k: (probs[k], -k))


def summarize(probs: np.ndarray, outcomes: np.ndarray) -> dict:
    """Aggregate scores over N forecasts (probs: N x 3, outcomes: N ints)."""
    n = len(outcomes)
    if n == 0:
        return {"n": 0, "rps": None, "log_loss": None, "brier": None,
                "accuracy": None, "draw_rate": None}  # fmt: skip
    picks = np.array([top_pick(p) for p in probs])
    return {
        "n": n,
        "rps": float(np.mean([rps(p, o) for p, o in zip(probs, outcomes)])),
        "log_loss": float(np.mean([log_loss(p, o) for p, o in zip(probs, outcomes)])),
        "brier": float(np.mean([brier(p, o) for p, o in zip(probs, outcomes)])),
        "accuracy": float(np.mean(picks == outcomes)),
        "draw_rate": float(np.mean(picks == DRAW)),
    }


def per_match_rps(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return np.array([rps(p, o) for p, o in zip(probs, outcomes)])


def calibration_table(
    probs: np.ndarray, outcomes: np.ndarray, bins: int = 10
) -> list[dict]:
    """Predicted vs actual frequency in equal-width probability bins.

    Every forecast contributes three (probability, happened?) pairs, one per outcome,
    so the table answers "when the model says 30%, how often does it happen?".
    """
    p = np.asarray(probs, dtype=float).ravel()
    hit = np.array(
        [[1.0 if k == o else 0.0 for k in range(3)] for o in outcomes]
    ).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.minimum(np.digitize(p, edges[1:-1]), bins - 1)  # 1.0 falls in the last bin
    rows = []
    for b in range(bins):
        sel = idx == b
        rows.append(
            {
                "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                "n": int(sel.sum()),
                "predicted": float(p[sel].mean()) if sel.any() else None,
                "actual": float(hit[sel].mean()) if sel.any() else None,
            }
        )
    return rows
