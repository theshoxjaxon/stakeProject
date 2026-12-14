"""Temperature scaling for 1X2 probabilities: p_k ∝ p_k^(1/T), renormalised.

T > 1 flattens an overconfident model, T < 1 sharpens an underconfident one, T = 1 is a
no-op. One parameter, fitted by minimising log loss, so it cannot overfit the way a
per-outcome recalibration could.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

_EPS = 1e-12


def apply_temperature(
    probs: Sequence[float], temperature: float
) -> tuple[float, float, float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if temperature == 1.0:
        return tuple(float(p) for p in probs)
    powered = [max(float(p), _EPS) ** (1.0 / temperature) for p in probs]
    total = sum(powered)
    return tuple(p / total for p in powered)


def _mean_log_loss(
    probs: np.ndarray, outcomes: np.ndarray, temperature: float
) -> float:
    scaled = [apply_temperature(p, temperature) for p in probs]
    return float(
        np.mean([-math.log(max(s[o], _EPS)) for s, o in zip(scaled, outcomes)])
    )


def fit_temperature(
    probs: np.ndarray, outcomes: np.ndarray, bounds=(0.5, 3.0)
) -> float:
    """The T in `bounds` that minimises log loss on (probs: N x 3, outcomes: N ints)."""
    res = minimize_scalar(
        lambda t: _mean_log_loss(probs, outcomes, t), bounds=bounds, method="bounded"
    )
    return float(res.x)
