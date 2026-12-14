"""billing: plan_prices, orders, payments, subscriptions, users.free_league

Revision ID: f6b2d8c0e4a3
Revises: e5a1c7b9d3f2
Create Date: 2026-12-14

What an org is entitled to now comes from `subscriptions`, computed at read time.
organizations.plan / plan_expires_at stay in the schema but nothing reads them; a
later cleanup migration drops them.

Existing paid orgs get an equivalent subscription so nobody loses access:
  - plan_expires_at in the future  -> that expiry
  - plan_expires_at NULL (no end)  -> 30 days from this migration, never permanent
  - plan_expires_at in the past    -> nothing (they were already on free)
All of them start at the migration time, source 'manual', reason 'pre-billing migration'.
The old data has no record of when each plan was really granted, so the start is
the honest "as of" time.

Money is BIGINT in minor units (UZS tiyin: 1 UZS = 100 tiyin).
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'f6b2d8c0e4a3'
down_revision: Union[str, Sequence[str], None] = 'e5a1c7b9d3f2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# (plan, period, days, amount in UZS) — stored below as tiyin.
_UZS_PRICES = [
    ('pro', 'week', 7, 67_000),
    ('pro', 'month', 30, 200_000),
    ('max', 'week', 7, 150_000),
    ('max', 'month', 30, 500_000),
]


def upgrade() -> None:
    op.add_column('users', sa.Column('free_league', sa.String(length=50), nullable=True))
    op.add_column(
        'users',
        sa.Column('free_league_changed_at', sa.DateTime(timezone=True), nullable=True),
    )
    op.alter_column(
        'organizations', 'plan',
        existing_type=sa.String(length=20), existing_nullable=False,
        existing_server_default='free',
        comment='DEPRECATED: not read; see subscriptions',
    )
    op.alter_column(
        'organizations', 'plan_expires_at',
        existing_type=sa.DateTime(timezone=True), existing_nullable=True,
        comment='DEPRECATED: not read; see subscriptions',
    )

    plan_prices = op.create_table(
        'plan_prices',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('plan', sa.String(length=20), nullable=False),
        sa.Column('period', sa.String(length=10), nullable=False),
        sa.Column('days', sa.Integer(), nullable=False),
        sa.Column('currency', sa.String(length=3), nullable=False),
        sa.Column('amount_minor', sa.BigInteger(), nullable=False),
        sa.Column('active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.CheckConstraint("plan IN ('pro', 'max')", name='ck_plan_prices_plan'),
        sa.CheckConstraint("period IN ('week', 'month')", name='ck_plan_prices_period'),
        sa.CheckConstraint("currency IN ('UZS', 'XTR')", name='ck_plan_prices_currency'),
        sa.CheckConstraint('days > 0 AND amount_minor > 0', name='ck_plan_prices_positive'),
    )
    op.create_index(
        'uq_plan_prices_active', 'plan_prices', ['plan', 'period', 'currency'],
        unique=True, postgresql_where=sa.text('active'),
    )
    op.bulk_insert(
        plan_prices,
        [
            {'plan': plan, 'period': period, 'days': days, 'currency': 'UZS',
             'amount_minor': uzs * 100, 'active': True}
            for plan, period, days, uzs in _UZS_PRICES
        ],
    )

    op.create_table(
        'orders',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('plan_price_id', sa.Integer(), nullable=False),
        sa.Column('amount_minor', sa.BigInteger(), nullable=False),
        sa.Column('currency', sa.String(length=3), nullable=False),
        sa.Column('provider', sa.String(length=30), nullable=False),
        sa.Column('status', sa.String(length=10), server_default='pending', nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('paid_at', sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.ForeignKeyConstraint(['org_id'], ['organizations.id']),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['plan_price_id'], ['plan_prices.id']),
        sa.CheckConstraint(
            "status IN ('pending', 'paid', 'cancelled', 'expired', 'refunded')",
            name='ck_orders_status',
        ),
        sa.CheckConstraint('amount_minor > 0', name='ck_orders_amount_positive'),
    )
    op.create_index('ix_orders_org_id', 'orders', ['org_id'])

    op.create_table(
        'payments',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('order_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('provider', sa.String(length=30), nullable=False),
        sa.Column('provider_txn_id', sa.String(length=128), nullable=False),
        sa.Column('state', sa.String(length=30), nullable=False),
        sa.Column('amount_minor', sa.BigInteger(), nullable=False),
        sa.Column('raw_event', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.ForeignKeyConstraint(['order_id'], ['orders.id']),
        sa.UniqueConstraint('provider', 'provider_txn_id', name='uq_payments_provider_txn'),
    )
    op.create_index('ix_payments_order_id', 'payments', ['order_id'])

    op.create_table(
        'subscriptions',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('plan', sa.String(length=20), nullable=False),
        sa.Column('starts_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('ends_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('source', sa.String(length=20), nullable=False),
        sa.Column('source_order', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('granted_by', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('reason', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.ForeignKeyConstraint(['org_id'], ['organizations.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['source_order'], ['orders.id']),
        sa.ForeignKeyConstraint(['granted_by'], ['users.id'], ondelete='SET NULL'),
        sa.CheckConstraint("plan IN ('pro', 'max')", name='ck_subscriptions_plan'),
        sa.CheckConstraint(
            "source IN ('purchase', 'upgrade_credit', 'manual', 'invite')",
            name='ck_subscriptions_source',
        ),
        sa.CheckConstraint('ends_at >= starts_at', name='ck_subscriptions_period'),
    )
    op.create_index('ix_subscriptions_org_ends', 'subscriptions', ['org_id', 'ends_at'])

    # Existing paid orgs keep their access (see the module docstring).
    op.execute(
        """
        INSERT INTO subscriptions (id, org_id, plan, starts_at, ends_at, source, reason)
        SELECT gen_random_uuid(), id, plan, now(),
               COALESCE(plan_expires_at, now() + interval '30 days'),
               'manual', 'pre-billing migration'
        FROM organizations
        WHERE plan IN ('pro', 'max')
          AND (plan_expires_at IS NULL OR plan_expires_at > now())
        """
    )


def downgrade() -> None:
    # Put each org's currently active plan back on the old columns, so a rollback to
    # the previous code does not silently turn paying orgs into free ones.
    op.execute(
        """
        UPDATE organizations o SET
            plan = COALESCE(a.plan, 'free'),
            plan_expires_at = a.ends_at
        FROM organizations o2
        LEFT JOIN LATERAL (
            SELECT s.plan, s.ends_at FROM subscriptions s
            WHERE s.org_id = o2.id AND s.starts_at <= now() AND now() < s.ends_at
            ORDER BY CASE s.plan WHEN 'max' THEN 2 ELSE 1 END DESC, s.ends_at DESC
            LIMIT 1
        ) a ON TRUE
        WHERE o.id = o2.id
        """
    )
    op.drop_index('ix_subscriptions_org_ends', table_name='subscriptions')
    op.drop_table('subscriptions')
    op.drop_index('ix_payments_order_id', table_name='payments')
    op.drop_table('payments')
    op.drop_index('ix_orders_org_id', table_name='orders')
    op.drop_table('orders')
    op.drop_index('uq_plan_prices_active', table_name='plan_prices')
    op.drop_table('plan_prices')
    op.alter_column(
        'organizations', 'plan_expires_at',
        existing_type=sa.DateTime(timezone=True), existing_nullable=True, comment=None,
    )
    op.alter_column(
        'organizations', 'plan',
        existing_type=sa.String(length=20), existing_nullable=False,
        existing_server_default='free', comment=None,
    )
    op.drop_column('users', 'free_league_changed_at')
    op.drop_column('users', 'free_league')
