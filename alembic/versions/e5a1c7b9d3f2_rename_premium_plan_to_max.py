"""rename the premium plan to max

Revision ID: e5a1c7b9d3f2
Revises: d4e8f1a2b3c5
Create Date: 2026-12-14

The top tier is now called "max". organizations.plan is replaced by subscriptions in
the next revision, but until then its check constraint must allow the new name.
"""
from typing import Sequence, Union

from alembic import op


revision: str = 'e5a1c7b9d3f2'
down_revision: Union[str, Sequence[str], None] = 'd4e8f1a2b3c5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint('ck_organizations_plan', 'organizations', type_='check')
    op.execute("UPDATE organizations SET plan = 'max' WHERE plan = 'premium'")
    op.create_check_constraint(
        'ck_organizations_plan', 'organizations', "plan IN ('free', 'pro', 'max')"
    )


def downgrade() -> None:
    op.drop_constraint('ck_organizations_plan', 'organizations', type_='check')
    op.execute("UPDATE organizations SET plan = 'premium' WHERE plan = 'max'")
    op.create_check_constraint(
        'ck_organizations_plan', 'organizations', "plan IN ('free', 'pro', 'premium')"
    )
