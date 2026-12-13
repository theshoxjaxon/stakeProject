"""Settle outstanding predictions by comparing them to completed match results."""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database import get_engine
from src.models import Match, Prediction
from src.outcomes import normalize_outcome, outcome_from_scores


def settle_pending(session: Session) -> int:
    """
    Settle every unsettled prediction whose match has a final score.

    Outcomes are stored as the canonical 'H' / 'D' / 'A' (src/outcomes.py); a
    recommended_selection written in the older 'home'/'draw'/'away' form is
    read correctly. Returns the number of predictions settled. The caller commits.
    """
    # 1. Grab all predictions that haven't been settled yet
    stmt = select(Prediction).where(Prediction.result_settled.is_(False))
    pending_preds = list(session.execute(stmt).scalars().all())

    if not pending_preds:
        print("✅ No pending bets to settle.")
        return 0

    print(f"🧐 Processing {len(pending_preds)} pending bets...")
    settled = 0

    for pred in pending_preds:
        # 2. Look for the corresponding match result
        match = session.get(Match, pred.match_id)

        if (
            not match
            or match.status not in ("completed", "finished")
            or match.home_score is None
            or match.away_score is None
        ):
            continue

        h_score = match.home_score
        a_score = match.away_score

        # 3. Determine actual outcome
        actual_outcome = outcome_from_scores(h_score, a_score)

        # Predictions with no recommended side ("Skip") carry no stake:
        # record the outcome but keep them out of win/loss accounting.
        selection = normalize_outcome(pred.recommended_selection)
        if selection is None:
            pred.actual_outcome = actual_outcome
            pred.result_settled = True
            pred.settled_at = datetime.utcnow()
            settled += 1
            continue

        # 4. Logic: Did the prediction win?
        won = selection == actual_outcome

        market_odds = {
            "H": pred.market_home,
            "D": pred.market_draw,
            "A": pred.market_away,
        }.get(selection) or 0.0

        # 5. Calculate profit
        profit = -pred.recommended_stake_amount
        if won and market_odds > 0:
            profit = pred.recommended_stake_amount * (market_odds - 1)

        # 6. Update the Prediction record
        pred.actual_outcome = actual_outcome
        pred.was_win = won
        pred.profit = profit
        pred.result_settled = True
        pred.settled_at = datetime.utcnow()
        settled += 1

        status = "WIN ✅" if won else "LOSS ❌"
        print(
            f"Match: {match.home_team} vs {match.away_team} | Result: {h_score}-{a_score} | "
            f"Prediction: {selection} @ {market_odds:.2f} | "
            f"Stake: {pred.recommended_stake_amount:.0f} | "
            f"Profit: {profit:.0f} | {status}"
        )

    return settled


def settle_bets() -> int:
    """
    Matches saved predictions with actual results and updates the database.
    This function processes unsettled predictions, determines their outcomes based on
    final match scores, and updates their status, win/loss record, and profit.
    Returns the number of predictions settled.
    """
    engine = get_engine()
    with Session(engine) as session:
        settled = settle_pending(session)
        session.commit()
        if settled:
            print("💾 Database updated. You can now run the Accountant Report.")
        return settled


if __name__ == "__main__":
    settle_bets()
