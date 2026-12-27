"""The billing migration against real Postgres: seed, data migration, and rollback.

Needs a scratch database whose name ends in `_migtest`; set MIGRATION_TEST_DATABASE_URL
to its URL. The test wipes that database's public schema, so it refuses any other name.
Skipped when the variable is unset (the default test run uses in-memory SQLite, which
can't run these migrations: they use CITEXT, JSONB and gen_random_uuid()).
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest
from sqlalchemy import create_engine, text

URL = os.getenv("MIGRATION_TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not URL, reason="set MIGRATION_TEST_DATABASE_URL to a *_migtest database"
)

BEFORE = "e5a1c7b9d3f2"  # the revision just below the billing migration
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture()
def engine():
    assert URL.rsplit("/", 1)[-1].endswith(
        "_migtest"
    ), "refusing: not a scratch database"
    eng = create_engine(URL)
    with eng.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    yield eng
    eng.dispose()


def _alembic(*args: str) -> None:
    """Run the alembic CLI in a subprocess: its env.py reconfigures logging, which would
    otherwise leak into every later test in the same session."""
    subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": URL, "JWT_SECRET": "migration-test"},
        check=True,
        capture_output=True,
    )


def _org(conn, name, plan, expires_sql):
    org_id = uuid.uuid4()
    conn.execute(
        text(
            f"INSERT INTO organizations (id, name, plan, plan_expires_at) "
            f"VALUES (:id, :n, :p, {expires_sql})"
        ),
        {"id": org_id, "n": name, "p": plan},
    )
    return org_id


def test_paid_orgs_get_equivalent_subscriptions_and_rollback_restores_plans(engine):
    _alembic("upgrade", BEFORE)
    with engine.begin() as conn:
        pro_open = _org(conn, "pro-open", "pro", "NULL")
        max_dated = _org(conn, "max-dated", "max", "now() + interval '10 days'")
        _org(conn, "pro-expired", "pro", "now() - interval '1 day'")
        _org(conn, "free", "free", "NULL")

    _alembic("upgrade", "head")

    with engine.connect() as conn:
        subs = conn.execute(
            text(
                "SELECT org_id, plan, source, reason, "
                "extract(epoch FROM ends_at - starts_at) / 86400.0 AS days "
                "FROM subscriptions ORDER BY plan"
            )
        ).all()
        assert len(subs) == 2  # the expired and the free org get nothing
        by_org = {s.org_id: s for s in subs}
        open_sub = by_org[pro_open]
        assert open_sub.plan == "pro" and open_sub.source == "manual"
        assert open_sub.reason == "pre-billing migration"
        assert round(open_sub.days) == 30  # never a permanent grant
        assert round(by_org[max_dated].days) == 10  # keeps its real expiry

        prices = conn.execute(
            text(
                "SELECT plan, period, days, currency, amount_minor FROM plan_prices "
                "ORDER BY currency, plan, days"
            )
        ).all()
        assert [tuple(p) for p in prices] == [
            ("max", "week", 7, "UZS", 15_000_000),
            ("max", "month", 30, "UZS", 50_000_000),
            ("pro", "week", 7, "UZS", 6_700_000),
            ("pro", "month", 30, "UZS", 20_000_000),
            ("max", "week", 7, "XTR", 1050),
            ("max", "month", 30, "XTR", 3500),
            ("pro", "week", 7, "XTR", 470),
            ("pro", "month", 30, "XTR", 1400),
        ]

    _alembic("downgrade", BEFORE)
    with engine.connect() as conn:
        plans = dict(conn.execute(text("SELECT name, plan FROM organizations")).all())
        assert plans == {
            "pro-open": "pro",
            "max-dated": "max",
            "pro-expired": "free",  # it was already expired; rolling back shows that
            "free": "free",
        }
        assert (
            conn.execute(text("SELECT to_regclass('public.subscriptions')")).scalar()
            is None
        )

    _alembic("upgrade", "head")  # and it applies cleanly again
