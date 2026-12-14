"""add predictions.updated_at

Revision ID: d4e8f1a2b3c5
Revises: a7c3d9e1b2f4
Create Date: 2026-12-14

A prediction row is updated in place until kickoff and again when it settles, but only
created_at was recorded, so "was this forecast changed after kickoff?" could not be
audited. updated_at is the time of the last write to the row.

Rows that already exist get created_at: when they were last written before this
migration is unknown, so that is the only honest lower bound.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd4e8f1a2b3c5'
down_revision: Union[str, Sequence[str], None] = 'a7c3d9e1b2f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'predictions',
        sa.Column('updated_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
    )
    op.execute("UPDATE predictions SET updated_at = created_at")


def downgrade() -> None:
    op.drop_column('predictions', 'updated_at')
