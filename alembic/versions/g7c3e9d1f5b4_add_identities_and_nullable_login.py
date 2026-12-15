"""identities, and users.email / password_hash become nullable

Revision ID: g7c3e9d1f5b4
Revises: f6b2d8c0e4a3
Create Date: 2026-12-15

A user who signs in through Telegram has no e-mail and no password: both columns are
NULL rather than made up. (The unique index on email allows many NULLs in Postgres.)
`identities` maps (provider, provider_subject) to a user.

Downgrade restores NOT NULL and therefore fails, by design, while any Telegram-only
user exists: delete or give them credentials first.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'g7c3e9d1f5b4'
down_revision: Union[str, Sequence[str], None] = 'f6b2d8c0e4a3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column('users', 'email', existing_type=postgresql.CITEXT(), nullable=True)
    op.alter_column(
        'users', 'password_hash', existing_type=sa.String(length=255), nullable=True
    )
    op.create_table(
        'identities',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('provider', sa.String(length=20), nullable=False),
        sa.Column('provider_subject', sa.String(length=64), nullable=False),
        sa.Column('first_name', sa.String(length=64), nullable=True),
        sa.Column('language_code', sa.String(length=16), nullable=True),
        sa.Column(
            'created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('provider', 'provider_subject', name='uq_identities_subject'),
    )
    op.create_index('ix_identities_user_id', 'identities', ['user_id'])


def downgrade() -> None:
    op.drop_index('ix_identities_user_id', table_name='identities')
    op.drop_table('identities')
    op.alter_column(
        'users', 'password_hash', existing_type=sa.String(length=255), nullable=False
    )
    op.alter_column('users', 'email', existing_type=postgresql.CITEXT(), nullable=False)
