"""The served 1X2 forecast: one entry point for main.py and /predict.

MODEL_PATH picks the model:
  elo  Elo -> expected goals -> independent Poisson (src/predict.py). Default.
  dc   the fitted Dixon-Coles GoalEngine (src/poisson_model.py), the challenger.
MODEL_TEMPERATURE (elo path only) rescales the three probabilities, see calibration.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy.orm import Session

from src import config
from src.calibration import apply_temperature
from src.poisson_model import GoalEngine
from src.predict import (
    get_model_probabilities,
    prob_both_teams_to_score,
    prob_over_under_25,
)


@dataclass(frozen=True)
class Forecast:
    matrix: np.ndarray
    p_home: float
    p_draw: float
    p_away: float
    p_over_2_5: float
    p_btts: float
    features_applied: bool


def predict(
    session: Session,
    home_team: str,
    away_team: str,
    kickoff: datetime | None = None,
    goal_engine: GoalEngine | None = None,
) -> Forecast:
    if config.MODEL_PATH == "dc":
        if goal_engine is None:
            raise ValueError("MODEL_PATH=dc needs a GoalEngine")
        features = bool(config.FEATURES_ENABLED and kickoff is not None)
        matrix, p_h, p_d, p_a, p_over, p_btts = goal_engine.predict_match(
            home_team,
            away_team,
            session=session,
            kickoff=kickoff,
            use_features=features,
        )
        return Forecast(matrix, p_h, p_d, p_a, p_over, p_btts, features)

    p_h, p_d, p_a, matrix = get_model_probabilities(session, home_team, away_team)
    matrix = matrix / matrix.sum()
    p_h, p_d, p_a = apply_temperature((p_h, p_d, p_a), config.MODEL_TEMPERATURE)
    return Forecast(
        matrix, float(p_h), float(p_d), float(p_a),
        float(prob_over_under_25(matrix)[0]), float(prob_both_teams_to_score(matrix)), False,
    )  # fmt: skip
