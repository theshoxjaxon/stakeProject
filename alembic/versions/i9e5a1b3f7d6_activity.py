"""activity: who opened the apps per day, and when a user was last seen

Revision ID: i9e5a1b3f7d6
Revises: h8d4f0a2e6c5
Create Date: 2026-12-25
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'i9e5a1b3f7d6'
down_revision: Union[str, Sequence[str], None] = 'h8d4f0a2e6c5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'activity',
        sa.Column('day', sa.Date(), nullable=False),
        sa.Column('source', sa.String(length=3), nullable=False),
        sa.Column('kind', sa.String(length=10), nullable=False),
        sa.Column('who', sa.String(length=64), nullable=False),
        sa.Column('n', sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint('day', 'source', 'kind', 'who'),
    )
    op.add_column('users', sa.Column('last_seen_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('ix_users_last_seen_at', 'users', ['last_seen_at'])
    # Until now a new refresh token was the only trace a visit left. It lives 30 days from
    # the visit, and its creation time is not stored.
    op.execute(
        "UPDATE users SET last_seen_at = t.seen FROM "
        "(SELECT user_id, max(expires_at) - interval '30 days' AS seen "
        "FROM refresh_tokens GROUP BY user_id) t WHERE t.user_id = users.id"
    )


def downgrade() -> None:
    op.drop_index('ix_users_last_seen_at', table_name='users')
    op.drop_column('users', 'last_seen_at')
    op.drop_table('activity')
