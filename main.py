"""Main CLI orchestrator for the modular football prediction engine.

Pipeline: (optional xG sync) → backfill if empty → fetch odds (leagues +
in-season tournaments) → fetch recent scores + settle finished predictions →
fit Dixon-Coles → predict every upcoming match with odds → save/update one
Prediction row per match → print the value table.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.ai_advisor import advisor_enabled, get_ai_betting_advice
from src import config, predictor
from src.backfill import rebuild_elo_ratings, run_backfill
from src.elo_model import BASE_RATING, get_elo_ratings
from src.config import (
    DATABASE_URL,
    EDGE_THRESHOLD,
    SHOW_ONLY_VALUE_BETS,
    XG_SYNC_ENABLED,
)
from src.database import get_engine, init_db
from src.fetch_data import run_update_cycle
from src.logger import get_logger
from src.match_queries import matches_for_prediction, utc_now
from src.models import Match, Odds, Prediction
from src.numeric import py_float
from src.poisson_model import GoalEngine
from src.team_history import completed_match_counts, drifting_teams, summary_line
from src.settle_cycle import run_settle_cycle
from src.shots_model import ShotsModel, fit_from_files
from src.tournaments import sport_title
from src.value_detector import ValueQuant

logger = get_logger(__name__)

# Odds API sport key -> soccerdata/FBref league id (used only for xG sync).
SPORT_LEAGUE_MAP = {
    "soccer_epl": "ENG-Premier League",
    "soccer_spain_la_liga": "ESP-La Liga",
    "soccer_germany_bundesliga": "GER-Bundesliga",
    "soccer_italy_serie_a": "ITA-Serie A",
    "soccer_france_ligue_one": "FRA-Ligue 1",
}

_SIDES = ("H", "D", "A")


def _fmt_kickoff(dt: datetime | None) -> str:
    """Format kickoff for logs (stored times treated as UTC if naive)."""
    if dt is None:
        return "?"
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return dt.strftime("%Y-%m-%d %H:%M") + " UTC"


def _db_is_empty() -> bool:
    """Return True if the matches table has no rows."""
    init_db(DATABASE_URL)
    engine = get_engine(DATABASE_URL)
    with Session(engine) as session:
        row = session.execute(select(Match.id).limit(1)).first()
        return row is None


def _get_latest_odds(
    session: Session, match_id: str
) -> tuple[float, float, float] | None:
    """Average (h_odds, d_odds, a_odds) over the bookmakers of the last sync, or None."""
    rows = session.execute(
        select(Odds.h_odds, Odds.d_odds, Odds.a_odds, Odds.timestamp).where(
            Odds.match_id == match_id,
            Odds.h_odds > 1, Odds.d_odds > 1, Odds.a_odds > 1,
        )
    ).all()  # fmt: skip
    if not rows:
        return None
    # A bookmaker that stopped quoting keeps its old row: leave it out.
    newest = max(r.timestamp for r in rows)
    fresh = [r[:3] for r in rows if newest - r.timestamp < timedelta(hours=1)]
    return tuple(sum(side) / len(fresh) for side in zip(*fresh))


def _load_shots_model() -> ShotsModel | None:
    """The shots half of the blend, or None: the other models then answer without it."""
    if config.MODEL_PATH != "blend":
        return None
    try:
        model = fit_from_files()
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        logger.warning("Shots model unavailable (%s): this run goes without it.", exc)
        return None
    if not model.played:
        logger.warning("Shots model has no match files: this run goes without it.")
        return None
    logger.info("Shots model: %d teams.", len(model.played))
    return model


def _sync_xg_if_enabled() -> None:
    """Scrape FBref xG when XG_SYNC_ENABLED=true (slow; off by default)."""
    if not XG_SYNC_ENABLED:
        return
    from src.config import DEFAULT_SPORTS
    from src.fetch_advanced import sync_league_xg

    leagues = [SPORT_LEAGUE_MAP[s] for s in DEFAULT_SPORTS if s in SPORT_LEAGUE_MAP]
    year = datetime.now(timezone.utc).year
    try:
        sync_league_xg(leagues=leagues, seasons=[year, year - 1])
    except Exception as e:
        logger.error("Failed to sync xG data: %s", e, exc_info=True)


def _consult_ai_advisor(
    match: Match,
    probs: dict[str, float],
    odds: dict[str, float],
    matrix: np.ndarray,
) -> tuple[str, str | None, str]:
    """
    Ask Gemini for a verdict on a value candidate.

    Returns (verdict, side, reasoning) where verdict is one of:
    - "bet":   AI confirms; side is 'H' | 'D' | 'A'
    - "skip":  AI vetoes the bet
    - "error": AI unavailable / unusable response — caller should fail open
    """
    payload = {
        "home_team": match.home_team,
        "away_team": match.away_team,
        "model_prob_h": probs["H"],
        "model_prob_d": probs["D"],
        "model_prob_a": probs["A"],
        "market_odds_h": odds["H"],
        "market_odds_d": odds["D"],
        "market_odds_a": odds["A"],
    }
    raw = get_ai_betting_advice(payload, matrix)
    try:
        advice = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.warning("AI advisor returned invalid JSON, ignoring: %.200s", raw)
        return "error", None, "invalid AI response"

    command = advice.get("final_command")
    side = advice.get("recommended_side")
    reasoning = " ".join(str(advice.get("reasoning", "")).split())[:120]
    if command == "Bet" and side in _SIDES:
        return "bet", side, reasoning
    if command == "Skip":
        return "skip", None, reasoning
    return "error", None, reasoning


def _probs_are_finite(probs: dict[str, float]) -> bool:
    """False when any 1X2 probability is NaN/inf (e.g. a diverged fit underflowing the matrix)."""
    return all(math.isfinite(float(p)) for p in probs.values())


def _has_kicked_off(match: Match, now: datetime | None = None) -> bool:
    """True once the match's kickoff has passed: its prediction is frozen from then on."""
    now = (now or utc_now()).replace(tzinfo=None)
    kickoff = match.date.replace(tzinfo=None) if match.date.tzinfo else match.date
    return kickoff <= now


def _discard_unpublishable_prediction(session: Session, match_id: str) -> bool:
    """Delete the live (unsettled) prediction of a match that can no longer be predicted.

    A row stored by an earlier run with unusable probabilities must not linger:
    the pipeline is what cleans it up. Settled rows are history and never touched.
    """
    stale = session.execute(
        select(Prediction).where(
            Prediction.match_id == match_id, Prediction.result_settled.is_(False)
        )
    ).scalars().all()
    for row in stale:
        session.delete(row)
    return bool(stale)


def _upsert_prediction(
    session: Session,
    match: Match,
    probs: dict[str, float],
    market: dict[str, float],
    fair_probs: dict[str, float | None],
    edges: dict[str, float | None],
    recommended_side: str | None,
    stake_percent: float,
) -> bool:
    """One live Prediction row per match: update the unsettled one or insert.

    Predictions are frozen at kickoff: once a match has started nothing is written
    (the pipeline would otherwise rewrite a "pre-match" forecast with in-play knowledge
    if a long run crossed a kickoff). Returns False when the write was refused.
    """
    if _has_kicked_off(match):
        logger.warning(
            "Not writing a prediction for %s vs %s (match %s): it has kicked off.",
            match.home_team, match.away_team, match.id,
        )
        return False
    existing = session.execute(
        select(Prediction)
        .where(Prediction.match_id == match.id, Prediction.result_settled.is_(False))
        .order_by(Prediction.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()

    # Plain floats only: numpy scalars can't be written through psycopg2 (src/numeric.py).
    values = dict(
        kickoff=match.date,
        league=match.sport_key,
        home_prob=py_float(probs["H"]),
        draw_prob=py_float(probs["D"]),
        away_prob=py_float(probs["A"]),
        market_home=py_float(market["H"]),
        market_draw=py_float(market["D"]),
        market_away=py_float(market["A"]),
        fair_home=py_float(fair_probs["H"]),
        fair_draw=py_float(fair_probs["D"]),
        fair_away=py_float(fair_probs["A"]),
        edge_home=py_float(edges["H"]),
        edge_draw=py_float(edges["D"]),
        edge_away=py_float(edges["A"]),
        recommended_selection=recommended_side,
        recommended_stake_percent=py_float(stake_percent),
        edge_used=py_float(edges.get(recommended_side)) if recommended_side else None,
    )

    if existing is not None:
        for key, val in values.items():
            setattr(existing, key, val)
    else:
        session.add(Prediction(match_id=match.id, **values))
    return True


def run_pipeline() -> None:
    """
    Run the full flow:

    1. Optional xG sync (XG_SYNC_ENABLED).
    2. If DB is empty — backfill recent results to seed matches and Elo.
    3. Fetch current odds for leagues + in-season tournaments.
    4. Fetch recent scores (only for sports with a pending prediction) and settle
       finished predictions, so the ratings below see the newest results.
    5. Rebuild Elo ratings from ALL completed matches (deterministic), and, unless
       MODEL_PATH=elo, fit the Dixon-Coles engine.
    6. Predict every upcoming match with odds (MODEL_PATH picks the model); save
       predictions (never after kickoff); print table.
    """
    init_db(DATABASE_URL)
    engine = get_engine(DATABASE_URL)

    _sync_xg_if_enabled()

    scores_just_fetched = False
    if _db_is_empty():
        logger.info("Database empty — running backfill to seed matches and Elo...")
        n = run_backfill()
        logger.info("Backfill updated %s matches.", n)
        scores_just_fetched = True

    # Fetch odds before opening the long-lived read session below — SQLite
    # write transactions and an open read snapshot don't mix well.
    result = run_update_cycle()
    logger.info(
        "Odds sync: %s matches, %s odds inserted, %s updated, %s sport(s) fresh from cache, %s sport(s) total.",
        result["matches_processed"],
        result["odds_inserted"],
        result["odds_updated"],
        result["sports_skipped_cache"],
        result["sports_processed"],
    )

    # Settle finished predictions (and pull the scores they need). Right after a
    # backfill the last days' scores were just fetched, so only settle.
    run_settle_cycle(fetch=not scores_just_fetched)

    use_ai = advisor_enabled()
    if not use_ai:
        logger.info("AI advisor disabled — running pure quant recommendations.")

    with Session(engine) as session:
        rated = rebuild_elo_ratings(session)
        session.commit()
        logger.info("Elo ratings rebuilt from all completed matches: %s team(s).", rated)

        history = completed_match_counts(session)
        drift = drifting_teams(session, config.MIN_TEAM_MATCHES, counts=history)
        for d in drift:
            logger.warning(
                "Team-name drift: %s: %r has no alias row and only %s completed match(es).",
                d.league, d.team, d.completed,
            )  # fmt: skip

        goal_engine = GoalEngine()
        if config.MODEL_PATH != "elo":
            try:
                goal_engine.fit_from_matches(session)
            except RuntimeError as exc:
                logger.warning("%s — continuing with Elo fallback only.", exc)
            if not goal_engine.teams:
                logger.warning("Dixon-Coles is not fitted: this run serves Elo only.")
        else:
            logger.info("MODEL_PATH=elo: serving the Elo model; Dixon-Coles is not fitted.")

        matches = list(session.execute(matches_for_prediction()).scalars().all())
        if not matches:
            logger.info("No upcoming matches found.")
            return

        shots_model = _load_shots_model()
        quant = ValueQuant()
        skipped_no_odds = 0
        skipped_unusable = 0
        skipped_started = 0
        shown = 0
        value_bets = 0
        ai_consecutive_errors = 0
        _AI_ERROR_LIMIT = 2  # circuit breaker: stop calling a failing AI API

        logger.info("")
        logger.info(
            "Upcoming matches: %s (sorted by kickoff). Edge threshold: %.1f%%.",
            len(matches),
            EDGE_THRESHOLD * 100,
        )

        if SHOW_ONLY_VALUE_BETS:
            logger.info(
                "SHOW_ONLY_VALUE_BETS=true — listing only sides with edge > %.1f%%",
                EDGE_THRESHOLD * 100,
            )
            logger.info(
                "%-34s %-22s %-4s %7s %7s %7s %7s",
                "Match", "Competition", "Side", "Model%", "Fair%", "Edge%", "Stake%",
            )
            logger.info("-" * 96)

        hidden: dict[str, list[str]] = {}  # team below MIN_TEAM_MATCHES -> the fixtures it hides

        for m in matches:
            if _has_kicked_off(m):  # a long run can cross a kickoff: freeze, don't update
                skipped_started += 1
                continue
            odds_row = _get_latest_odds(session, m.id)
            if odds_row is None:
                skipped_no_odds += 1
                continue
            h_odds, d_odds, a_odds = odds_row

            thin = [t for t in (m.home_team, m.away_team) if history[t] < config.MIN_TEAM_MATCHES]
            if thin:  # too little history to publish a forecast: none is stored or kept
                _discard_unpublishable_prediction(session, m.id)
                for team in thin:
                    hidden.setdefault(team, []).append(f"{m.home_team} v {m.away_team}")
                continue

            fair_odds = quant.remove_margin([h_odds, d_odds, a_odds])
            forecast = predictor.predict(
                session, m.home_team, m.away_team, m.date, goal_engine,
                shots=shots_model and shots_model.predict(m.home_team, m.away_team, m.date.date()),
                market=tuple(1 / o for o in fair_odds),
            )  # fmt: skip
            matrix, p_h, p_d, p_a = (
                forecast.matrix, forecast.p_home, forecast.p_draw, forecast.p_away
            )  # fmt: skip
            if not isinstance(matrix, np.ndarray) or matrix.shape != (6, 6):
                logger.warning("Skipping match %s — invalid score matrix.", m.id)
                continue

            probs = {"H": p_h, "D": p_d, "A": p_a}
            if not _probs_are_finite(probs):
                removed = _discard_unpublishable_prediction(session, m.id)
                skipped_unusable += 1
                logger.warning(
                    "Skipping %s vs %s (match %s): the model produced non-finite "
                    "probabilities, so no prediction is stored%s.",
                    m.home_team, m.away_team, m.id,
                    " and its stale stored prediction was removed" if removed else "",
                )
                continue
            market = {"H": h_odds, "D": d_odds, "A": a_odds}
            fair_probs: dict[str, float | None] = {}
            edges: dict[str, float | None] = {}
            for side, fair in zip(_SIDES, fair_odds):
                if fair and fair > 0:
                    fair_probs[side] = 1.0 / fair
                    edges[side] = probs[side] - fair_probs[side]
                else:
                    fair_probs[side] = None
                    edges[side] = None

            # Cold start with no rating history at all (typical for national
            # teams the first time a tournament appears): the probabilities
            # are close to uninformative priors, so any "edge" against the
            # market is noise. Show the numbers, but never recommend a bet.
            if config.MODEL_PATH == "dc":
                home_known = m.home_team in goal_engine.teams
                away_known = m.away_team in goal_engine.teams
            else:  # Elo path: the rating check below decides whether there is any history
                home_known = away_known = False
            no_information = False
            if not home_known or not away_known:
                r_h, r_a = get_elo_ratings(session, m.home_team, m.away_team)
                no_information = r_h == BASE_RATING and r_a == BASE_RATING

            # Best quant side above the edge threshold (if any).
            quant_side = None
            best_edge = EDGE_THRESHOLD
            if not no_information:
                for side in _SIDES:
                    if edges[side] is not None and edges[side] > best_edge:
                        quant_side = side
                        best_edge = edges[side]

            # AI advisor is consulted only for value candidates — it can veto
            # the quant pick but never invent a bet the quant model didn't find.
            # If the AI API itself fails, fail open to the quant pick.
            recommended_side = quant_side
            ai_note = ""
            if quant_side and use_ai and ai_consecutive_errors < _AI_ERROR_LIMIT:
                verdict, ai_side, reasoning = _consult_ai_advisor(
                    m, probs, market, matrix
                )
                if verdict == "bet" and edges.get(ai_side) is not None:
                    recommended_side = ai_side
                    ai_note = f"AI: {reasoning}" if reasoning else "AI confirmed"
                    ai_consecutive_errors = 0
                elif verdict == "skip":
                    recommended_side = None
                    ai_note = f"AI veto: {reasoning}" if reasoning else "AI veto"
                    ai_consecutive_errors = 0
                else:
                    ai_note = "AI unavailable — quant only"
                    ai_consecutive_errors += 1
                    if ai_consecutive_errors == _AI_ERROR_LIMIT:
                        logger.warning(
                            "AI advisor failed %d times in a row — skipping it for the rest of this run.",
                            _AI_ERROR_LIMIT,
                        )

            stake = 0.0
            if recommended_side:
                stake = quant.stake_from_prob(
                    probs[recommended_side], market[recommended_side]
                )
                value_bets += 1

            _upsert_prediction(
                session, m, probs, market, fair_probs, edges,
                recommended_side, stake * 100,
            )

            competition = sport_title(m.sport_key)

            if SHOW_ONLY_VALUE_BETS:
                if recommended_side:
                    logger.info(
                        "%-34s %-22s %-4s %6.1f %6.1f %+6.1f %6.1f",
                        f"{m.home_team} vs {m.away_team}"[:34],
                        competition[:22],
                        recommended_side,
                        probs[recommended_side] * 100,
                        (fair_probs[recommended_side] or 0) * 100,
                        (edges[recommended_side] or 0) * 100,
                        stake * 100,
                    )
                    shown += 1
                continue

            # Full per-match report
            logger.info("")
            logger.info("=" * 96)
            logger.info(
                "%s | %s | %s vs %s",
                _fmt_kickoff(m.date), competition, m.home_team, m.away_team,
            )
            logger.info(
                "Model 1X2:  Home %5.1f%%  Draw %5.1f%%  Away %5.1f%%",
                p_h * 100, p_d * 100, p_a * 100,
            )
            logger.info(
                "%-4s %7s %7s %7s %7s  %s",
                "Side", "Mkt", "Fair%", "Edge%", "Stake%", "Note",
            )
            logger.info("-" * 96)
            for side in _SIDES:
                if fair_probs[side] is None:
                    logger.info(
                        "%-4s %7.2f %7s %7s %7s  %s",
                        side, market[side], "—", "—", "—", "bad fair odds",
                    )
                    continue
                note = ""
                if side == recommended_side:
                    note = "BET" + (f" — {ai_note}" if ai_note else "")
                elif side == quant_side and recommended_side is None:
                    note = ai_note or "value (vetoed)"
                elif edges[side] is not None and edges[side] > EDGE_THRESHOLD:
                    note = (
                        "edge ignored — no team history (cold start)"
                        if no_information
                        else "value"
                    )
                logger.info(
                    "%-4s %7.2f %7.1f %+7.1f %7.1f  %s",
                    side,
                    market[side],
                    fair_probs[side] * 100,
                    edges[side] * 100,
                    (stake * 100 if side == recommended_side else 0.0),
                    note,
                )
            shown += 1

        session.commit()

        logger.info("")
        logger.info("=" * 96)
        if skipped_no_odds:
            logger.info(
                "Skipped %s upcoming match(es) with no usable 1X2 odds in DB.",
                skipped_no_odds,
            )
        (logger.warning if drift else logger.info)(
            summary_line(drift, config.MIN_TEAM_MATCHES)
        )
        if hidden:
            logger.warning(
                "Hid %s upcoming match(es): a team has fewer than %s completed matches.",
                len({f for fixtures in hidden.values() for f in fixtures}),
                config.MIN_TEAM_MATCHES,
            )
            for team, fixtures in sorted(hidden.items()):
                logger.warning(
                    "  %s: %s completed match(es), hides %s fixture(s).",
                    team, history[team], len(fixtures),
                )  # fmt: skip
        if skipped_started:
            logger.info(
                "Left %s match(es) alone: kickoff passed during the run (predictions are frozen).",
                skipped_started,
            )
        if skipped_unusable:
            logger.warning(
                "Skipped %s match(es) whose model probabilities were not finite.",
                skipped_unusable,
            )
        logger.info(
            "Listed %s match(es); %s bet recommendation(s) above the %.1f%% edge threshold.",
            shown, value_bets, EDGE_THRESHOLD * 100,
        )


def main() -> None:
    """Entry point: run the prediction pipeline."""
    run_pipeline()


if __name__ == "__main__":
    main()
