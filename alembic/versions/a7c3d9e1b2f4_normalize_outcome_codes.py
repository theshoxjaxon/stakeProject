"""normalize_outcome_codes

Revision ID: a7c3d9e1b2f4
Revises: 061f399509fd
Create Date: 2026-12-14 00:00:00.000000

Data migration. Outcomes are stored as 'H' / 'D' / 'A' (src/outcomes.py). Rows
written by the older code path used 'home' / 'draw' / 'away'; rewrite them in
predictions.recommended_selection, predictions.actual_outcome and bets.selection.
Values that are neither form (and NULLs) are left untouched. Idempotent.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a7c3d9e1b2f4'
down_revision: Union[str, Sequence[str], None] = '061f399509fd'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = (
    ("predictions", "recommended_selection"),
    ("predictions", "actual_outcome"),
    ("bets", "selection"),
)
# lower-cased legacy spelling -> canonical code
_LEGACY = {"home": "H", "h": "H", "draw": "D", "d": "D", "away": "A", "a": "A"}


def _normalize(connection) -> None:
    for table, column in _COLUMNS:
        for legacy, code in _LEGACY.items():
            connection.execute(
                sa.text(
                    f"UPDATE {table} SET {column} = :code "
                    f"WHERE LOWER(TRIM({column})) = :legacy AND {column} <> :code"
                ),
                {"code": code, "legacy": legacy},
            )


def upgrade() -> None:
    """Rewrite 'home'/'draw'/'away' to 'H'/'D'/'A'."""
    _normalize(op.get_bind())


def downgrade() -> None:
    """No-op: the old spelling carried no extra information, and a mixed table
    cannot be restored to what it was. The readers accept both forms."""
