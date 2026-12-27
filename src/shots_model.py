"""A third view of a match: shots, shots on target and corners, not only goals.

Goals are few, so luck hides how well a team plays; shots are many. For goals, shots on
target, shots and corners, every team keeps an attack and a defence rating that moves by
RATE of the surprise after each match. The gaps between the two teams, with the Elo gap,
go through a fitted three-way logistic formula (COEF).

    python -m src.shots_model      # refit COEF on 2015/16-2024/25, score it on what came after

Input: the football-data.co.uk files the daily job already downloads (no Odds API credits).
How well it does: HOW_IT_CALCULATES.md.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from src import config
from src import football_data as fd
from src.elo import EloEngine

DIVISIONS = ("E0", "SP1", "D1")  # the leagues it was tested on
RATE = 0.10  # how far one match moves a rating
KEEP = 0.85  # what a rating keeps over the summer
STATS = (("FTHG", "FTAG"), ("HST", "AST"), ("HS", "AS"), ("HC", "AC"))
START = ((1.5, 1.2), (4.8, 4.0), (14.0, 11.5), (5.5, 4.6))  # home, away averages
# Home, draw, away; each: constant, Elo gap / 100, then gap and total per STATS entry.
COEF = np.array([
    [0.06791, 0.20118, 0.07098, 0.02355, 0.03237, 0.00129, 0.0307, -0.00506, 0.01115, 0.01689],
    [0.12877, 0.00927, 0.00906, -0.00408, -0.00606, -0.00282, -0.00635, -0.00353, 0.01729, -0.01839],
    [-0.19667, -0.21046, -0.08004, -0.01947, -0.02631, 0.00153, -0.02435, 0.0086, -0.02845, 0.0015],
])  # fmt: skip


def _season(day: date) -> int:
    return day.year - (day.month < 7)


class ShotsModel:
    def __init__(self) -> None:
        self.elo = EloEngine()
        self.played: dict[str, int] = defaultdict(int)
        self.season: dict[str, int] = {}
        self.attack: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4))
        self.defence: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4))
        self.mean = np.array(START)

    def _new_season(self, team: str, season: int) -> None:
        if self.season.setdefault(team, season) != season:
            self.season[team] = season
            self.attack[team] = self.attack[team] * KEEP
            self.defence[team] = self.defence[team] * KEEP

    def _expected(self, home: str, away: str) -> np.ndarray:
        return self.mean + np.column_stack(
            (
                self.attack[home] + self.defence[away],
                self.attack[away] + self.defence[home],
            )
        )

    def features(self, home: str, away: str, season: int) -> np.ndarray:
        for team in (home, away):
            self._new_season(team, season)
        want = self._expected(home, away)
        gap = self.elo.get_rating(home) - self.elo.get_rating(away)
        pairs = np.column_stack((want[:, 0] - want[:, 1], want.sum(axis=1)))
        return np.array([1.0, gap / 100, *pairs.ravel()])

    def update(self, home: str, away: str, season: int, seen: np.ndarray) -> None:
        """`seen`: a (home, away) row per STATS entry; a missing number is nan."""
        for team in (home, away):
            self._new_season(team, season)
        self.elo.update_ratings(home, away, (int(seen[0, 0]), int(seen[0, 1])))
        miss = np.nan_to_num(seen - self._expected(home, away))
        self.attack[home] = self.attack[home] + RATE * miss[:, 0]
        self.defence[away] = self.defence[away] + RATE * miss[:, 0]
        self.attack[away] = self.attack[away] + RATE * miss[:, 1]
        self.defence[home] = self.defence[home] + RATE * miss[:, 1]
        self.mean = self.mean + 0.003 * miss
        self.played[home] += 1
        self.played[away] += 1

    def predict(self, home: str, away: str, day: date) -> tuple[float, ...] | None:
        """(home, draw, away), or None when a team has too little history here."""
        if min(self.played.get(t, 0) for t in (home, away)) < config.MIN_TEAM_MATCHES:
            return None
        return tuple(softmax(COEF @ self.features(home, away, _season(day))).tolist())


def softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def read_rows(path: Path, division: str, aliases: dict) -> list[tuple]:
    """(day, time, home, away, season, seen) for every finished match in one file."""

    def number(text: str | None) -> float:
        try:
            return float(text or "nan")
        except ValueError:
            return float("nan")

    out = []
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("HomeTeam") or not (row.get("FTHG") or "").strip():
                continue
            seen = np.array([[number(row.get(c)) for c in pair] for pair in STATS])
            if np.isnan(seen[0]).any():
                continue
            home, away = (row[c].strip() for c in ("HomeTeam", "AwayTeam"))
            home, away = (aliases.get((division, t), t) for t in (home, away))
            season = 2000 + int(path.stem.split("_")[1][:2])
            out.append(
                (
                    fd._local_date(row["Date"]),
                    row.get("Time") or "",
                    home,
                    away,
                    season,
                    seen,
                )
            )
    return out


def load_rows(seasons=fd.SEASONS, cache_dir: Path = fd.CACHE_DIR) -> list[tuple]:
    aliases = fd.load_aliases()
    files = [(cache_dir / f"{d}_{s}.csv", d) for d in DIVISIONS for s in seasons]
    rows = [
        r for path, d in files if path.exists() for r in read_rows(path, d, aliases)
    ]
    return sorted(rows, key=lambda r: r[:3])


def fit_from_files(**where) -> ShotsModel:
    model = ShotsModel()
    for _, _, home, away, season, seen in load_rows(**where):
        model.update(home, away, season, seen)
    return model


def _refit() -> None:
    from scipy.optimize import minimize

    seasons = [f"{y:02d}{y + 1:02d}" for y in range(14, 27)]
    for division in DIVISIONS:
        for s in seasons:
            fd.fetch_csv(division, s)
    model, xs, ys, when = ShotsModel(), [], [], []
    for _, _, home, away, season, seen in load_rows(seasons):
        if min(model.played[home], model.played[away]) >= 10 and season > 2014:
            xs.append(model.features(home, away, season))
            ys.append(
                0 if seen[0, 0] > seen[0, 1] else 2 if seen[0, 0] < seen[0, 1] else 1
            )
            when.append(season)
        model.update(home, away, season, seen)
    x, y, train = np.array(xs), np.array(ys), np.array(when) < 2025
    centre, scale = x[train].mean(axis=0), x[train].std(axis=0)
    centre[0], scale[0] = 0.0, 1.0
    z = (x - centre) / scale
    hit = np.eye(3)[y]

    def loss(w):
        w = w.reshape(3, 10)
        p = softmax(z[train] @ w.T)
        grad = (p - hit[train]).T @ z[train] + np.c_[np.zeros(3), w[:, 1:] / 0.05]
        return (
            -np.log((p * hit[train]).sum(axis=1)).sum() + (w[:, 1:] ** 2).sum() / 0.1,
            grad.ravel(),
        )

    w = (
        minimize(loss, np.zeros(30), jac=True, method="L-BFGS-B").x.reshape(3, 10)
        / scale
    )
    w[:, 0] -= w[:, 1:] @ centre[1:]
    w -= w.mean(axis=0)  # only differences between the three rows matter
    print(
        "COEF =", np.array2string(w, separator=", ", precision=5, suppress_small=True)
    )
    for name, part in (("fitted on", train), ("unseen", ~train)):
        p = softmax(x[part] @ w.T)
        error = -np.log((p * hit[part]).sum(axis=1)).mean()
        print(
            f"{name}: {part.sum()} matches, log loss {error:.4f}, right {(p.argmax(1) == y[part]).mean():.1%}"
        )


if __name__ == "__main__":
    _refit()
