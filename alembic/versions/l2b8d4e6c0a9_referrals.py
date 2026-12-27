"""referrals: who invited whom, and the payment that earned both a free week

Revision ID: l2b8d4e6c0a9
Revises: k1a7c3d5b9f8
Create Date: 2026-12-27
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'l2b8d4e6c0a9'
down_revision: Union[str, Sequence[str], None] = 'k1a7c3d5b9f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'referrals',
        sa.Column('friend_telegram_id', sa.String(length=64), nullable=False),
        sa.Column('inviter_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('order_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('friend_telegram_id'),
        sa.ForeignKeyConstraint(['inviter_id'], ['users.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['order_id'], ['orders.id']),
    )
    op.create_index('ix_referrals_inviter_id', 'referrals', ['inviter_id'])


def downgrade() -> None:
    op.drop_table('referrals')
