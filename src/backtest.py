"""Walk-forward backtest of the prediction paths against real results (no model changes).

    python -m src.backtest --leagues E0 SP1 D1 --eval-from 2025-07-01

For each window (a week by default) the models are rebuilt from ONLY the matches that
kicked off before the window's start, then asked to predict that window's matches, which
are scored against the real results. Nothing in or after the window can reach the fit.

Models, all scored on the same matches:
  elo_poisson          src/predict.py: Elo -> xG -> independent Poisson
  dixon_coles          src/poisson_model.py GoalEngine, as fitted
  dixon_coles_features the same with the form/H2H/rest multipliers main.py also applies
  blend                the average of elo_poisson (with MODEL_TEMPERATURE) and dixon_coles: served
  base_rates           H/D/A frequencies in the training data
  market               de-margined average closing odds. A BENCHMARK only, not an input here.

Data comes from the football-data.co.uk CSV cache (src/football_data.py) and an
in-memory SQLite database per window: the real database is not touched.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src import football_data as fd
from src import scoring
from src.calibration import apply_temperature, fit_temperature
from src.config import MIN_TEAM_MATCHES, MODEL_TEMPERATURE
from src.outcomes import outcome_from_scores

FITTED_MODELS = ("elo_poisson", "dixon_coles", "dixon_coles_features", "blend")
MODELS = (*FITTED_MODELS, "base_rates", "market")
LABEL = {
    "blend": "(a+b) average of (a) with its temperature and (b): served",
    "elo_poisson": "(a) Elo → xG → Poisson (predict.py)",
    "dixon_coles": "(b) Dixon-Coles, fitted (poisson_model.py)",
    "dixon_coles_features": "(b+) Dixon-Coles + form/H2H/rest, as main.py runs it",
    "base_rates": "(c) base rates (training H/D/A)",
    "market": "(d) market, de-margined closing odds",
}
SHORT = {
    "blend": "the blend (a+b)",
    "elo_poisson": "the Elo→Poisson path (a)",
    "dixon_coles": "plain Dixon-Coles (b)",
    "dixon_coles_features": "Dixon-Coles with features (b+)",
}
_IDX = {"H": 0, "D": 1, "A": 2}


@dataclasses.dataclass(frozen=True)
class Game:
    division: str
    kickoff: datetime  # naive UTC
    home: str
    away: str
    home_score: int
    away_score: int
    odds: tuple[float, float, float] | None

    @property
    def outcome(self) -> int:
        return _IDX[outcome_from_scores(self.home_score, self.away_score)]


# --- data -------------------------------------------------------------------------


def load_games(divisions, seasons, aliases=None, cache_dir=fd.CACHE_DIR) -> list[Game]:
    """Scored matches from the CSV cache with Odds API team names, oldest first."""
    aliases = aliases or fd.load_aliases()
    raw = []
    for division in divisions:
        for season in seasons:
            rows, _ = fd.read_matches(
                fd.fetch_csv(division, season, cache_dir=cache_dir), division
            )
            raw += rows
    missing = sorted(
        {
            (m.division, n)
            for m in raw
            for n in (m.home, m.away)
            if (m.division, n) not in aliases
        }
    )
    if missing:
        raise fd.UnmappedTeams(missing)
    games = [
        Game(m.division, m.kickoff, aliases[(m.division, m.home)], aliases[(m.division, m.away)],
             m.home_score, m.away_score, m.odds)
        for m in raw
    ]  # fmt: skip
    return sorted(games, key=lambda g: (g.kickoff, g.home))


def windows(start: datetime, end: datetime, refit: str):
    """(window_start, window_end) pairs covering [start, end]: 7-day blocks or calendar months."""
    cur = start
    while cur <= end:
        if refit == "weekly":
            nxt = cur + timedelta(days=7)
        else:
            nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield cur, nxt
        cur = nxt


def market_probs(odds) -> tuple[float, float, float] | None:
    """Normalise 1/odds so the three sum to 1 (removes the bookmaker's margin)."""
    if not odds:
        return None
    inv = [1.0 / o for o in odds]
    total = sum(inv)
    return tuple(i / total for i in inv)


def blend(elo, dixon_coles) -> tuple[float, float, float]:
    """The served forecast (src/predictor.py, MODEL_PATH=blend) from its two halves."""
    scaled = apply_temperature(elo, MODEL_TEMPERATURE)
    return tuple(float(a + b) / 2 for a, b in zip(scaled, dixon_coles))


# --- one window -------------------------------------------------------------------


def _build_db(training: list[Game]) -> Session:
    from src.models import Base, Match

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # Only the tables the models read (the user tables use Postgres-only column types).
    needed = {
        "teams",
        "matches",
        "odds",
        "team_ratings",
        "team_stats",
        "match_advanced",
        "player_injuries",
    }
    Base.metadata.create_all(
        engine, tables=[tb for n, tb in Base.metadata.tables.items() if n in needed]
    )
    session = Session(engine)
    session.add_all(
        Match(id=f"t{i}", date=g.kickoff, home_team=g.home, away_team=g.away,
              home_score=g.home_score, away_score=g.away_score, status="completed",
              sport_key=fd.LEAGUES[g.division])
        for i, g in enumerate(training)
    )  # fmt: skip
    session.commit()
    return session


def run_window(args) -> dict:
    """Rebuild every model from `training`, predict `test`. Pure function of its inputs."""
    training, test, win_start, min_matches, maxiter = args
    # The leakage guard: whatever else changes, nothing at or after the window start may
    # be in the training set, and everything predicted must be in the window.
    assert all(
        g.kickoff < win_start for g in training
    ), "training data reaches into the window"
    assert all(g.kickoff >= win_start for g in test), "a test match precedes the window"
    logging.getLogger("src").setLevel(logging.ERROR)

    from src import poisson_model
    from src.backfill import rebuild_elo_ratings
    from src.poisson_model import GoalEngine
    from src.predict import get_model_probabilities

    if maxiter:  # diagnostic only: raise SLSQP's default iteration cap, model unchanged
        real = poisson_model.minimize
        poisson_model.minimize = lambda *a, **k: real(
            *a, **{**k, "options": {"maxiter": maxiter}}
        )
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    fit_log = logging.getLogger("src.poisson_model")
    handler = _Capture(level=logging.ERROR)
    fit_log.addHandler(handler)
    session = _build_db(training)
    try:
        rebuild_elo_ratings(session)
        session.commit()
        ge = GoalEngine()
        t0 = time.perf_counter()
        ge.fit_from_matches(session)
        fit_seconds = time.perf_counter() - t0
        fit_ok = bool(ge.teams)

        n = Counter()
        for g in training:
            n[g.home] += 1
            n[g.away] += 1
        base = np.bincount([g.outcome for g in training], minlength=3) / max(
            len(training), 1
        )

        rows = []
        for g in test:
            e = get_model_probabilities(session, g.home, g.away)[:3]
            plain = ge.predict_match(
                g.home, g.away, session=session, kickoff=g.kickoff, use_features=False
            )[1:4]
            feat = ge.predict_match(
                g.home, g.away, session=session, kickoff=g.kickoff, use_features=True
            )[1:4]
            rows.append(
                {
                    "kickoff": g.kickoff, "division": g.division, "home": g.home, "away": g.away,
                    "outcome": g.outcome, "fit_ok": fit_ok,
                    "min_team_matches": min(n[g.home], n[g.away]),
                    "excluded": min(n[g.home], n[g.away]) < min_matches,
                    "elo_poisson": tuple(float(x) for x in e),
                    "dixon_coles": tuple(float(x) for x in plain),
                    "dixon_coles_features": tuple(float(x) for x in feat),
                    "blend": blend(e, plain),
                    "base_rates": tuple(float(x) for x in base),
                    "market": market_probs(g.odds),
                }
            )  # fmt: skip
        info = {
            "win_start": win_start, "n_train": len(training), "n_test": len(test), "teams": len(n),
            "fit_ok": fit_ok, "fit_seconds": fit_seconds,
            "fit_message": next((m for m in captured if "fitting failed" in m), None),
            "home_advantage": float(ge.home_advantage) if fit_ok else None,
            "rho": float(ge.rho) if fit_ok else None,
        }  # fmt: skip
        return {"rows": rows, "info": info}
    finally:
        fit_log.removeHandler(handler)
        session.close()
        if maxiter:
            poisson_model.minimize = real


# --- the walk ---------------------------------------------------------------------


def walk_forward(games, eval_from, eval_to=None, *, refit="weekly", min_matches=MIN_TEAM_MATCHES,
                 workers=1, maxiter=None, progress=None):  # fmt: skip
    """Run every window; returns (rows, infos), rows ordered by kickoff."""
    last = max(g.kickoff for g in games)
    end = min(eval_to, last) if eval_to else last
    jobs = []
    for w0, w1 in windows(eval_from, end, refit):
        test = [g for g in games if w0 <= g.kickoff < w1 and g.kickoff <= end]
        if test:
            jobs.append(
                ([g for g in games if g.kickoff < w0], test, w0, min_matches, maxiter)
            )
    out = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            for i, res in enumerate(pool.map(run_window, jobs), 1):
                out.append(res)
                if progress:
                    progress(i, len(jobs), res["info"])
    else:
        for i, job in enumerate(jobs, 1):
            res = run_window(job)
            out.append(res)
            if progress:
                progress(i, len(jobs), res["info"])
    rows = sorted(
        (r for res in out for r in res["rows"]), key=lambda r: (r["kickoff"], r["home"])
    )
    return rows, [res["info"] for res in out]


# --- summary & report -------------------------------------------------------------


def _arrays(rows, model):
    keep = [r for r in rows if r.get(model) is not None]
    return np.array([r[model] for r in keep]), np.array([r["outcome"] for r in keep])


def summarize_models(rows) -> dict:
    return {m: scoring.summarize(*_arrays(rows, m)) for m in MODELS}


def bootstrap_diff(rows, model_a, model_b, n=2000, seed=0):
    """Mean per-match RPS(model_a) - RPS(model_b) with a 95% paired-bootstrap interval."""
    both = [r for r in rows if r[model_a] is not None and r[model_b] is not None]
    d = np.array(
        [
            scoring.rps(r[model_a], r["outcome"])
            - scoring.rps(r[model_b], r["outcome"])
            for r in both
        ]
    )
    rng = np.random.default_rng(seed)
    means = np.sort([rng.choice(d, len(d)).mean() for _ in range(n)])
    return float(d.mean()), float(means[int(0.025 * n)]), float(means[int(0.975 * n)])


def _table(summary: dict) -> list[str]:
    lines = [
        "| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        s = summary[m]
        if not s["n"]:
            continue
        lines.append(
            f"| {LABEL[m]} | {s['n']} | {s['rps']:.4f} | {s['log_loss']:.4f} | {s['brier']:.4f} "
            f"| {s['accuracy']:.1%} | {s['draw_rate']:.1%} |"
        )
    return lines


def verdict(rows, summary, extra: str = "") -> str:
    def ci(a, b):
        d, lo, hi = bootstrap_diff(rows, a, b)
        return d, lo, hi

    parts = []
    base = summary["base_rates"]["rps"]
    for m in FITTED_MODELS:
        d, lo, hi = ci(m, "base_rates")
        name = SHORT[m][0].upper() + SHORT[m][1:]
        if hi < 0:
            parts.append(
                f"{name} beats the base rates (RPS {summary[m]['rps']:.4f} vs {base:.4f}, a gap of {-d:.4f}, 95% interval {-hi:.4f} to {-lo:.4f})"
            )
        elif lo > 0:
            parts.append(
                f"{name} is WORSE than the base rates (RPS {summary[m]['rps']:.4f} vs {base:.4f})"
            )
        else:
            parts.append(
                f"{name} is not distinguishable from the base rates (RPS {summary[m]['rps']:.4f} vs {base:.4f}, interval on the gap {lo:+.4f} to {hi:+.4f})"
            )
    best = min(FITTED_MODELS, key=lambda m: summary[m]["rps"])
    d, lo, hi = ci(best, "market")
    text = "; ".join(parts) + ". "
    text += (
        f"The best of them is {SHORT[best]} at RPS {summary[best]['rps']:.4f}; the market scores "
        f"{summary['market']['rps']:.4f}, so it trails the market by {d:.4f} RPS (95% interval {lo:.4f} to {hi:.4f}). "
    )
    others = [m for m in FITTED_MODELS if m != best]
    ties = [SHORT[m] for m in others if ci(best, m)[1] <= 0 <= ci(best, m)[2]]
    text += "By default (MODEL_PATH=blend) the daily job stores the blend (a+b) mixed with shots and pre-match odds, which this backtest does not score (HOW_IT_CALCULATES.md). "
    text += f"On this evidence the best path is {SHORT[best]}" + (
        f", although it is not statistically separable from {', '.join(ties)}."
        if ties
        else "."
    )
    return text + extra


def read_predictions_csv(path) -> list[dict]:
    """Rows written by this module's CLI (probabilities as floats, '' as None)."""
    import csv

    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {
                "kickoff": datetime.fromisoformat(r["kickoff"]),
                "home": r["home"], "away": r["away"], "outcome": int(r["outcome"]),
                "excluded": r["excluded"] == "True",
            }  # fmt: skip
            for m in MODELS:
                vals = [
                    r.get(f"{m}_{s}", "") for s in "HDA"
                ]  # older files have no blend
                row[m] = None if vals[0] == "" else tuple(float(v) for v in vals)
            rows.append(row)
    return rows


def before_after_section(kept, before_rows) -> list[str]:
    """Dixon-Coles before (earlier run's CSV) vs after (this run), on the same matches."""

    def key(r):
        return (r["kickoff"], r["home"], r["away"])

    old = {key(r): r for r in before_rows if not r["excluded"]}
    common = [r for r in kept if key(r) in old]
    out = ["## Dixon-Coles fix, before and after", "",
           f"Same {len(common)} matches, scored before (default SLSQP iteration cap, rho clipped after the fit) and after "
           "(iteration cap raised, rho bounded inside the optimiser).", "",
           "| Model | Run | RPS | Log loss | Brier | Top-pick accuracy |", "|---|---|---|---|---|---|"]  # fmt: skip
    for m in ("dixon_coles", "dixon_coles_features"):
        for run, rows in (
            ("before", [old[key(r)] for r in common]),
            ("after", common),
        ):
            s = scoring.summarize(*_arrays(rows, m))
            out.append(
                f"| {LABEL[m]} | {run} | {s['rps']:.4f} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.1%} |"
            )
    return out


def _bin_cells(row) -> str:
    return f"{row['predicted']:.3f} | {row['actual']:.3f}" if row["n"] else "– | –"


def calibration_section(kept, split: datetime):
    """Fit one temperature on matches before `split`, score it on matches from `split` on.

    Returns (markdown lines, study dict). Only path (a) is rescaled.
    """
    fit = [r for r in kept if r["kickoff"] < split]
    held = [r for r in kept if r["kickoff"] >= split]
    fit_p, fit_o = _arrays(fit, "elo_poisson")
    temperature = fit_temperature(fit_p, fit_o)
    held_p, held_o = _arrays(held, "elo_poisson")
    scaled_p = np.array([apply_temperature(p, temperature) for p in held_p])
    before, after = scoring.summarize(held_p, held_o), scoring.summarize(
        scaled_p, held_o
    )
    improved = after["log_loss"] < before["log_loss"]
    study = {"temperature": temperature, "improved": improved, "n_fit": len(fit), "n_held": len(held),
             "before": before, "after": after}  # fmt: skip

    out = [f"## Temperature calibration of path (a), fitted before {split:%Y-%m-%d}", "",
           f"p ∝ p^(1/T), renormalised, one parameter. T is fitted by minimising log loss on the {len(fit)} matches before "
           f"{split:%Y-%m-%d} (walk-forward forecasts, so out-of-sample) and scored on the {len(held)} matches from that date on, "
           "which played no part in the fit.", "",
           f"**Fitted T = {temperature:.3f}** (T > 1 flattens an overconfident model).", "",
           "| Held-out (a) | N | RPS | Log loss | Brier | Top-pick accuracy |", "|---|---|---|---|---|---|"]  # fmt: skip
    for name, s in (("T = 1 (as is)", before), (f"T = {temperature:.3f}", after)):
        out.append(
            f"| {name} | {s['n']} | {s['rps']:.4f} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.1%} |"
        )
    out += ["", "**Decision:** " + (
        f"held-out log loss improves ({before['log_loss']:.4f} → {after['log_loss']:.4f}); serve with MODEL_TEMPERATURE={temperature:.3f}."
        if improved else
        f"held-out log loss does not improve ({before['log_loss']:.4f} → {after['log_loss']:.4f}); MODEL_TEMPERATURE stays 1.0."
    ), "", "### Calibration of (a) on the held-out matches", "",
        "| Predicted bin | N | Predicted (T = 1) | Actual | Predicted (fitted T) | Actual |", "|---|---|---|---|---|---|"]  # fmt: skip
    raw, scaled = scoring.calibration_table(held_p, held_o), scoring.calibration_table(
        scaled_p, held_o
    )
    for a, b in zip(raw, scaled):
        if a["n"] or b["n"]:
            out.append(
                f"| {a['bin']} | {a['n']} / {b['n']} | {_bin_cells(a)} | {_bin_cells(b)} |"
            )
    held_models = {m: scoring.summarize(*_arrays(held, m)) for m in MODELS}
    out += ["", "### Final serving configuration against the rest, held-out matches only", "",
            "| Model | N | RPS | Log loss | Brier | Top-pick accuracy |", "|---|---|---|---|---|---|"]  # fmt: skip
    rows_out = [("(a) Elo → Poisson, T = 1", before)]
    if improved:
        rows_out.append((f"**(a) + T = {temperature:.3f} (serving)**", after))
    rows_out += [
        (LABEL[m], held_models[m])
        for m in MODELS
        if m != "elo_poisson" and held_models[m]["n"]
    ]
    for name, s in rows_out:
        out.append(
            f"| {name} | {s['n']} | {s['rps']:.4f} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.1%} |"
        )
    return out, study


def render_report(
    rows, infos, *, args, runtime: float, min_matches: int, before=None, split=None
) -> str:
    kept = [r for r in rows if not r["excluded"]]
    n_excl = len(rows) - len(kept)
    summary = summarize_models(kept)
    best = min(FITTED_MODELS, key=lambda m: summary[m]["rps"])
    ok = sum(i["fit_ok"] for i in infos)
    secs = [i["fit_seconds"] for i in infos]
    rhos = [i["rho"] for i in infos if i["rho"] is not None]
    out = [
        f"# Walk-forward backtest, {date.today().isoformat()}",
        "",
        f"- Leagues: {', '.join(args.leagues)}; evaluation from {args.eval_from} to {max(r['kickoff'] for r in rows):%Y-%m-%d}; "
        f"training data from {args.seasons[0]} onwards (every match before the window).",
        f"- Refit schedule: **{args.refit}**, {len(infos)} windows; total runtime {runtime / 60:.1f} min "
        f"({args.workers} worker(s)); fit time per window median {np.median(secs):.1f}s, max {max(secs):.1f}s.",
        f"- Dixon-Coles fits that converged: {ok} of {len(infos)}. A failed fit leaves the engine unfitted, so those windows' "
        "(b)/(b+) forecasts are the Elo fallback, exactly as main.py would produce.",
        (
            f"- rho across converged fits: {min(rhos):+.3f} to {max(rhos):+.3f}; on the ±0.19 optimiser bound in "
            f"{sum(abs(r) >= 0.1899 for r in rhos)} of {len(rhos)}."
            if rhos
            else "- No fit converged."
        ),
        f"- MIN_TEAM_MATCHES = {min_matches}: **{n_excl} of {len(rows)} matches excluded** ({n_excl / len(rows):.1%}) "
        "because a team had fewer completed matches in the training data. Tables below use the remaining "
        f"{len(kept)}; every model and baseline is scored on exactly those matches.",
        f"- The form/H2H/rest multipliers changed the Dixon-Coles forecast in "
        f"{np.mean([r['dixon_coles'] != r['dixon_coles_features'] for r in kept]):.0%} of matches (0% would mean they silently did nothing).",
        "- Which path the API serves: `MODEL_PATH` (default `blend`, (a+b)) in `main.py` and `/predict`; `elo` serves (a), `dc` the fitted "
        "Dixon-Coles engine; `FEATURES_ENABLED` (default false) switches the multipliers of (b+). `MODEL_TEMPERATURE` rescales (a).",
        "- The market here is the closing odds, a benchmark only: no model in this report uses it.",
        "",
        "## Verdict",
        "",
        verdict(
            kept,
            summary,
            extra=(
                (
                    f" Caveats: the Dixon-Coles fit failed to converge in {len(infos) - ok} of {len(infos)} weekly windows "
                    f"(forecasts there fall back to Elo), and rho sat on its ±0.19 bound in {sum(abs(r) >= 0.1899 for r in rhos)} of "
                    f"{len(rhos)} converged fits, so its draw adjustment is not stable."
                )
                if rhos
                else ""
            ),
        ),
        "",
        "## All leagues",
        "",
        *_table(summary),
        "",
        "Lower is better for RPS, log loss and Brier. Base rates are the floor any model must beat.",
        "",
        "### Paired RPS differences (negative = first is better; 95% bootstrap interval)",
        "",
        "| Comparison | Mean difference | 95% interval |",
        "|---|---|---|",
    ]
    for a, b in (
        [(m, "base_rates") for m in FITTED_MODELS]
        + [(best, "market")]
        + [(best, m) for m in FITTED_MODELS if m != best]
    ):
        d, lo, hi = bootstrap_diff(kept, a, b)
        out.append(f"| {a} vs {b} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} |")
    for division in args.leagues:
        sub = [r for r in kept if r["division"] == division]
        out += [
            "",
            f"## {division} ({fd.LEAGUES[division]})",
            "",
            *_table(summarize_models(sub)),
        ]
    out += ["", f"## Calibration, {LABEL[best]}", "",
            "Each match contributes its three probabilities; \"actual\" is how often that outcome happened.", "",
            "| Predicted bin | N | Mean predicted | Actual frequency |", "|---|---|---|---|"]  # fmt: skip
    probs, outcomes = _arrays(kept, best)
    for row in scoring.calibration_table(probs, outcomes):
        if row["n"]:
            out.append(
                f"| {row['bin']} | {row['n']} | {row['predicted']:.3f} | {row['actual']:.3f} |"
            )
    converged = [r for r in kept if r["fit_ok"]]
    failed_windows = [i for i in infos if not i["fit_ok"]]
    out += ["", "## Only windows where the Dixon-Coles fit converged", "",
            f"{len(converged)} of the {len(kept)} matches above sit in windows whose Dixon-Coles fit converged. In the other "
            f"{len(kept) - len(converged)} matches the (b)/(b+) forecasts are the Elo fallback, which makes them look like path (a). "
            "This table is the cleaner comparison of the fitted model itself.", "",
            *_table(summarize_models(converged))]  # fmt: skip
    if failed_windows:
        out += [
            "",
            "### Windows where the fit failed",
            "",
            "| Window start | Training matches | Optimiser message |",
            "|---|---|---|",
        ]
        for i in failed_windows:
            out.append(
                f"| {i['win_start']:%Y-%m-%d} | {i['n_train']} | {i.get('fit_message') or 'n/a'} |"
            )
    if before:
        out += ["", *before_after_section(kept, before)]
    if split:
        out += ["", *calibration_section(kept, split)[0]]
    unfiltered = summarize_models(rows)
    out += [
        "",
        "## Reference: without the MIN_TEAM_MATCHES rule",
        "",
        *_table(unfiltered),
        "",
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.backtest")
    ap.add_argument(
        "--leagues", nargs="+", default=list(fd.LEAGUES), choices=list(fd.LEAGUES)
    )
    ap.add_argument("--seasons", nargs="+", default=list(fd.SEASONS))
    ap.add_argument("--eval-from", default="2025-07-01")
    ap.add_argument("--eval-to", default=None)
    ap.add_argument("--refit", choices=["weekly", "monthly"], default="weekly")
    ap.add_argument("--min-team-matches", type=int, default=MIN_TEAM_MATCHES)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--maxiter",
        type=int,
        default=None,
        help="diagnostic: raise SLSQP's iteration cap",
    )
    ap.add_argument(
        "--max-windows", type=int, default=None, help="stop early (timing runs)"
    )
    ap.add_argument("--out", default="reports")
    ap.add_argument(
        "--name", default=None, help="report file stem (default backtest_<today>)"
    )
    ap.add_argument(
        "--before-csv",
        default=None,
        help="an earlier run's predictions CSV, for the before/after table",
    )
    ap.add_argument("--calibrate-from", default="2026-07-01",
                    help="fit the temperature on matches before this date, score it from this date on")  # fmt: skip
    args = ap.parse_args(argv)

    games = load_games(args.leagues, args.seasons)
    eval_from = datetime.fromisoformat(args.eval_from)
    eval_to = datetime.fromisoformat(args.eval_to) if args.eval_to else None
    if args.max_windows:
        eval_to = eval_from + timedelta(days=7 * args.max_windows - 1)

    def progress(i, total, info):
        print(f"[{i}/{total}] {info['win_start']:%Y-%m-%d} train={info['n_train']} test={info['n_test']} "
              f"fit_ok={info['fit_ok']} fit={info['fit_seconds']:.1f}s", file=sys.stderr, flush=True)  # fmt: skip

    t0 = time.perf_counter()
    rows, infos = walk_forward(games, eval_from, eval_to, refit=args.refit, min_matches=args.min_team_matches,
                               workers=args.workers, maxiter=args.maxiter, progress=progress)  # fmt: skip
    runtime = time.perf_counter() - t0
    before = read_predictions_csv(args.before_csv) if args.before_csv else None
    report = render_report(
        rows, infos, args=args, runtime=runtime, min_matches=args.min_team_matches,
        before=before, split=datetime.fromisoformat(args.calibrate_from),
    )  # fmt: skip
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"backtest_{date.today().isoformat()}"
    path = out_dir / f"{stem}.md"
    path.write_text(report, encoding="utf-8")
    import csv

    with open(
        out_dir / f"{stem}_predictions.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as fh:
        w = csv.writer(fh)
        w.writerow(["kickoff", "division", "home", "away", "outcome", "excluded", "fit_ok"]
                   + [f"{m}_{s}" for m in MODELS for s in "HDA"])  # fmt: skip
        for r in rows:
            w.writerow([r["kickoff"], r["division"], r["home"], r["away"], r["outcome"], r["excluded"], r["fit_ok"]]
                       + [("" if r[m] is None else f"{r[m][k]:.6f}") for m in MODELS for k in range(3)])  # fmt: skip
    print(f"wrote {path} ({len(rows)} matches, {runtime / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
