"""Shared pytest setup and fixtures.

Env must be set before anything imports ``src``: ``src.core.security`` fails
loudly without JWT_SECRET, and ``src.config`` calls load_dotenv() (which never
overrides variables already present) — so an empty ODDS_API_KEY here stops a
developer's real .env from making tests hit the live Odds API.
"""

import os

os.environ.setdefault(
    "JWT_SECRET", "pytest-jwt-secret-not-for-production-use-0123456789"
)
os.environ["ODDS_API_KEY"] = ""
# Force the settings tests assume, so a developer's real .env can't change them.
os.environ.update(
    {
        "ENVIRONMENT": "development",
        "MODEL_PATH": "elo",  # no Dixon-Coles fit on every app start; the blend has its own tests
        "TRUSTED_PROXY_HOPS": "1",
        "BETTING_FIELDS_ENABLED": "false",
        "DASHBOARD_ORIGINS": "http://localhost:5173,https://app.example.com",
        "PLATFORM_ADMIN_ORG_ID": "",
        "TELEGRAM_BOT_TOKEN": "",
        "ADMIN_TELEGRAM_ID": "0",
        "PAYMENT_CARD": "",
        "PAYMENT_CLICK_URL": "",
        "MINI_APP_URL": "",
        "CHANNEL_ID": "0",
        "ADMIN_PHONE": "",
        "ADMIN_PASSWORD": "",
        "LOGIN_RATE_LIMIT": "5",
        "LOGIN_IP_RATE_LIMIT": "20",
        "LOGIN_RATE_WINDOW_SECONDS": "60",
        "REGISTER_RATE_LIMIT": "3",
        "REGISTER_RATE_WINDOW_SECONDS": "3600",
        "REFIT_RATE_LIMIT": "1",
        "REFIT_RATE_WINDOW_SECONDS": "600",
    }
)

import secrets  # noqa: E402
import uuid  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import fakeredis  # noqa: E402
import jwt  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.dialects.postgresql import CITEXT, JSONB  # noqa: E402
from sqlalchemy.ext.compiler import compiles  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402


# In-memory SQLite can't render the Postgres-only CITEXT/JSONB types used by
# User.email / ApiKey.scopes; these shims are test-only.
@compiles(CITEXT, "sqlite")
def _compile_citext_sqlite(element, compiler, **kw):
    return "VARCHAR"


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(element, compiler, **kw):
    return "JSON"


# caller name -> (plan, role, is_platform_operator). Plan and role are separate
# axes on purpose: "pro" is a member of a pro-plan org, "admin" is an admin of
# a free-plan org — never one field standing in for both.
CALLERS = {
    "free": ("free", "member", False),
    "pro": ("pro", "member", False),
    "max": ("max", "member", False),
    "admin": ("free", "admin", False),
    "owner": ("free", "owner", False),
    "operator": ("max", "admin", True),  # admin of the platform operator's org
    "jwt_expired": (
        "pro",
        "member",
        False,
    ),  # a real user whose token expired an hour ago
}
# "key" / "key_revoked" belong to a pro-plan org (role is forced to member for keys).
# "key_unknown" is a well-formed sk_live_ string that was never issued.


@pytest.fixture()
def client(monkeypatch):
    from src import config
    from src.api import app
    from src.api.deps import get_db, get_redis
    from src.models import (
    ChannelPost,
        ApiKey,
        Activity,
        Base,
        Identity,
        Match,
        Order,
        Organization,
        Payment,
        PlanPrice,
        Prediction,
        Referral,
        RefreshToken,
        Subscription,
        Team,
        TeamRating,
        User,
        UserPick,
    )
    from src.poisson_model import GoalEngine

    tables = [
        Organization.__table__,
        User.__table__,
        Identity.__table__,
        ApiKey.__table__,
        RefreshToken.__table__,
        Match.__table__,
        Prediction.__table__,
        ChannelPost.__table__,
        Team.__table__,
        TeamRating.__table__,
        PlanPrice.__table__,
        Order.__table__,
        Payment.__table__,
        Subscription.__table__,
        UserPick.__table__,
        Activity.__table__,
        Referral.__table__,
    ]
    # StaticPool: every session shares the ONE connection, or each new
    # connection gets its own separate, empty :memory: database.
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=tables)
    session_local = sessionmaker(bind=engine)

    def _override_get_db():
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_redis] = lambda: fake_redis
    # Deliberately not `with TestClient(app)`: that runs the real lifespan,
    # which fits the model against the configured Postgres. Set the state it
    # would have set (an unfitted engine) so routes that read it don't 500.
    app.state.goal_engine = GoalEngine()
    monkeypatch.setattr(config, "EMAIL_SIGNUP", True)  # how most tests get an account
    # One endless free-sample window, or "3 hours from now" would sometimes be in the next
    # one. tests/test_free_sample.py covers the real windows.
    monkeypatch.setattr("src.billing.sample.window_of", lambda moment: 0)
    try:
        c = TestClient(app)
        c.test_sessionmaker = session_local
        c.fake_redis = fake_redis
        yield c
    finally:
        app.dependency_overrides.clear()


@pytest.fixture()
def give_plan(client):
    """``give_plan(access_token, "max")``: a running 30-day subscription for that
    token's org, written straight to the DB (the way an admin grant would)."""
    from src.core.security import decode_access_token
    from src.models import Subscription

    def _give(access_token: str, plan: str, days: int = 30) -> None:
        org_id = uuid.UUID(decode_access_token(access_token)["org"])
        now = datetime.now(timezone.utc)
        with client.test_sessionmaker() as session:
            session.add(
                Subscription(
                    org_id=org_id,
                    plan=plan,
                    starts_at=now - timedelta(minutes=1),
                    ends_at=now + timedelta(days=days),
                    source="manual",
                )
            )
            session.commit()

    return _give


@pytest.fixture()
def auth_headers(client, monkeypatch):
    """``auth_headers("pro")`` -> Authorization header for a caller in a fresh org.

    Users start with free_league="soccer_epl", which only matters to a plan whose
    entitlements say leagues == "one" (tests/test_free_league.py); pass ``free_league=None`` for one who hasn't chosen.

    Rows are written straight to the DB (not via /register, which would force
    free/owner) and the JWT is minted directly. A paid plan is a running subscription
    row, which is what the API reads — the token carries no plan.
    """
    from src.core.security import (
        API_KEY_PREFIX,
        JWT_SECRET,
        create_access_token,
        generate_api_key,
    )
    from src.models import ApiKey, Organization, Subscription, User

    def _make(caller, free_league="soccer_epl"):
        if caller in (None, "anonymous"):
            return {}
        if caller == "key_unknown":
            return {
                "Authorization": "Bearer " + API_KEY_PREFIX + secrets.token_urlsafe(32)
            }
        with client.test_sessionmaker() as session:
            plan, role, operator = CALLERS.get(caller, ("pro", "member", False))
            org = Organization(id=uuid.uuid4(), name=f"{caller} org")
            session.add(org)
            session.flush()
            if plan != "free":  # the plan comes from a running subscription
                now = datetime.now(timezone.utc)
                session.add(
                    Subscription(
                        org_id=org.id,
                        plan=plan,
                        starts_at=now - timedelta(days=1),
                        ends_at=now + timedelta(days=30),
                        source="manual",
                    )
                )
            if caller in ("key", "key_revoked"):
                raw, hashed = generate_api_key()
                revoked = (
                    datetime.now(timezone.utc) if caller == "key_revoked" else None
                )
                session.add(
                    ApiKey(
                        org_id=org.id,
                        key_hash=hashed,
                        prefix=raw[:12],
                        scopes=[],
                        revoked_at=revoked,
                    )
                )
                session.commit()
                return {"Authorization": f"Bearer {raw}"}
            user = User(
                id=uuid.uuid4(),
                org_id=org.id,
                email=f"{caller}@matrix.dev",
                password_hash="not-a-real-hash",
                role=role,
                free_league=free_league,
            )
            session.add(user)
            session.commit()
            if operator:
                monkeypatch.setattr(
                    "src.api.deps.PLATFORM_ADMIN_ORG_ID", str(org.id), raising=False
                )
            if caller == "jwt_expired":
                now = datetime.now(timezone.utc)
                token = jwt.encode(
                    {
                        "sub": str(user.id), "org": str(org.id), "role": role,
                        "plan": plan, "typ": "access", "jti": str(uuid.uuid4()),
                        "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1),
                    },
                    JWT_SECRET,
                    algorithm="HS256",
                )  # fmt: skip
            else:
                token = create_access_token(
                    sub=str(user.id), org=str(org.id), role=role
                )
        return {"Authorization": f"Bearer {token}"}

    return _make
