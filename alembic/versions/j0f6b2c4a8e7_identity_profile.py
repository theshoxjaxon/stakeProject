"""identities: the Telegram profile a website sign-in brings

Revision ID: j0f6b2c4a8e7
Revises: i9e5a1b3f7d6
Create Date: 2026-12-26
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'j0f6b2c4a8e7'
down_revision: Union[str, Sequence[str], None] = 'i9e5a1b3f7d6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('identities', sa.Column('last_name', sa.String(length=64), nullable=True))
    op.add_column('identities', sa.Column('username', sa.String(length=32), nullable=True))
    op.add_column('identities', sa.Column('phone', sa.String(length=16), nullable=True))
    op.add_column('identities', sa.Column('photo', sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    for name in ('photo', 'phone', 'username', 'last_name'):
        op.drop_column('identities', name)
