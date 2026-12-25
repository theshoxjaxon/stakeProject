"""user_picks: a signed-in user's own 1X2 calls

Revision ID: h8d4f0a2e6c5
Revises: g7c3e9d1f5b4
Create Date: 2026-12-25
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'h8d4f0a2e6c5'
down_revision: Union[str, Sequence[str], None] = 'g7c3e9d1f5b4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'user_picks',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('prediction_id', sa.Integer(), nullable=False),
        sa.Column('outcome', sa.String(length=1), nullable=False),
        sa.Column(
            'created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.CheckConstraint("outcome IN ('H', 'D', 'A')", name='ck_user_picks_outcome'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['prediction_id'], ['predictions.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id', 'prediction_id', name='uq_user_picks_user_prediction'),
    )
    op.create_index('ix_user_picks_prediction_id', 'user_picks', ['prediction_id'])


def downgrade() -> None:
    op.drop_index('ix_user_picks_prediction_id', table_name='user_picks')
    op.drop_table('user_picks')
