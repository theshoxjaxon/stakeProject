"""Telegram Stars prices, and what the channel has already posted

Revision ID: k1a7c3d5b9f8
Revises: j0f6b2c4a8e7
Create Date: 2026-12-27
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'k1a7c3d5b9f8'
down_revision: Union[str, Sequence[str], None] = 'j0f6b2c4a8e7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# UZS price + 10%, at what a Star pays out: 0.013 USD x 12,186 UZS = 158.4 UZS
# (27 Dec 2026), rounded up. A new price is a new row: deactivate the old one.
_STARS = (
    ('pro', 'week', 7, 470),
    ('pro', 'month', 30, 1400),
    ('max', 'week', 7, 1050),
    ('max', 'month', 30, 3500),
)


def upgrade() -> None:
    for plan, period, days, stars in _STARS:
        op.execute(
            "INSERT INTO plan_prices (plan, period, days, currency, amount_minor, active) "
            f"VALUES ('{plan}', '{period}', {days}, 'XTR', {stars}, true)"
        )
    op.create_table(
        'channel_posts',
        sa.Column('prediction_id', sa.Integer(), nullable=False),
        sa.Column('kind', sa.String(length=10), nullable=False),
        sa.Column('posted_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('prediction_id', 'kind'),
        sa.ForeignKeyConstraint(['prediction_id'], ['predictions.id'], ondelete='CASCADE'),
    )


def downgrade() -> None:
    op.drop_table('channel_posts')
    # Orders may point at these rows, so they are switched off, not deleted.
    op.execute("UPDATE plan_prices SET active = false WHERE currency = 'XTR'")
