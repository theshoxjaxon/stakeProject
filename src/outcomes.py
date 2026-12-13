"""Canonical 1X2 outcome codes: 'H' (home win), 'D' (draw), 'A' (away win).

One form is stored in ``predictions.recommended_selection``,
``predictions.actual_outcome`` and ``bets.selection``, and one form is served by
the API. Older writers used 'home' / 'draw' / 'away'; ``normalize_outcome`` reads
both so a row written either way is understood, and the
``normalize_outcome_codes`` Alembic data migration rewrites existing rows.
"""

from __future__ import annotations

HOME, DRAW, AWAY = "H", "D", "A"
OUTCOME_CODES = (HOME, DRAW, AWAY)

_ALIASES = {
    "h": HOME,
    "home": HOME,
    "d": DRAW,
    "draw": DRAW,
    "a": AWAY,
    "away": AWAY,
}


def normalize_outcome(value: object) -> str | None:
    """'home' / 'Home' / 'H' -> 'H' (likewise D and A); None or anything else -> None.

    Unknown values are None, never guessed: a wrong result is worse than a missing one.
    """
    if not isinstance(value, str):
        return None
    return _ALIASES.get(value.strip().lower())


def outcome_from_scores(home_score: int, away_score: int) -> str:
    """The 1X2 code of a final score."""
    if home_score > away_score:
        return HOME
    if home_score < away_score:
        return AWAY
    return DRAW
