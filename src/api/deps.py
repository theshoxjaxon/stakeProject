"""FastAPI dependencies: authentication, authorization, plan gating, rate limiting.

- current_principal: resolves EITHER a dashboard JWT OR a server-to-server
  ``sk_live_`` API key into one Principal.
- require_role(*roles): 403 if the principal's role isn't one of these.
- require_plan(minimum): 402 if the org's *current* plan (re-read from the
  DB, Redis-cached for 60s — the JWT's plan claim is never trusted) ranks
  below ``minimum``.
- enforce_daily_rate_limit: 429 once the org's plan-based daily quota is
  exhausted, with X-RateLimit-* and Retry-After headers.

401 is used for "who are you" (missing/invalid credential) — distinct from
402/403/429, which assume a resolved principal and gate what it can do.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
import redis as redis_lib
from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import config
from src.config import DATABASE_URL, PLATFORM_ADMIN_ORG_ID, REDIS_URL
from src.core.security import API_KEY_PREFIX, decode_access_token, hash_token
from src.database import get_engine
from src.billing.access import Access, UserContext
from src.billing.entitlements import PLAN_RANK, entitlements_for, lowest_plan_with
from src.billing.plans import plan_state
from src.billing.sample import free_sample
from src.billing.service import plan_cache_key
from src.models import ApiKey, User

logger = logging.getLogger(__name__)

_PLAN_CACHE_TTL_SECONDS = 60
# Key TTL outlives one UTC day so a key created just before midnight is still
# cleaned up automatically, without depending on a second write to set it.
_RATE_LIMIT_KEY_TTL_SECONDS = 2 * 24 * 60 * 60

# ---------------------------------------------------------------------------
# DB / Redis — shared, pooled clients. src/api/__init__.py imports these
# rather than creating its own, so there's exactly one engine and one Redis
# connection pool per process.
# ---------------------------------------------------------------------------

db_engine = get_engine(DATABASE_URL)


def get_db():
    """Request-scoped SQLAlchemy session (sync). Safe for lazy-loaded relationships."""
    with Session(db_engine) as session:
        yield session


# Timeouts matter: without them a hung (not refused) Redis blocks the worker
# forever instead of raising RedisError, so no failure policy below ever runs.
_redis_client = redis_lib.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_timeout=config.REDIS_SOCKET_TIMEOUT,
    socket_connect_timeout=config.REDIS_CONNECT_TIMEOUT,
)


def get_redis() -> redis_lib.Redis:
    """Shared Redis client (connection-pooled by redis-py itself)."""
    return _redis_client


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """One resolved caller, however they authenticated."""

    user_id: str | None  # None for API-key callers — keys aren't tied to a user
    org_id: str
    role: str
    scopes: list[str]


_bearer_scheme = HTTPBearer(auto_error=False)


def current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Principal:
    """Resolve the bearer credential to a Principal — a JWT or an sk_live_ API key."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail={"error": "not_authenticated"})

    token = credentials.credentials
    if token.startswith(API_KEY_PREFIX):
        return _resolve_api_key_principal(db, token)
    return _resolve_jwt_principal(token)


def _resolve_jwt_principal(token: str) -> Principal:
    try:
        claims = decode_access_token(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail={"error": "invalid_token"}) from exc

    # Dashboard users have no API scopes — scopes are an API-key concept.
    return Principal(
        user_id=claims["sub"], org_id=claims["org"], role=claims["role"], scopes=[]
    )


def _resolve_api_key_principal(db: Session, raw_key: str) -> Principal:
    key_hash = hash_token(raw_key)
    api_key = db.execute(
        select(ApiKey).where(ApiKey.key_hash == key_hash)
    ).scalar_one_or_none()

    if api_key is None or api_key.revoked_at is not None:
        raise HTTPException(status_code=401, detail={"error": "invalid_api_key"})

    api_key.last_used_at = datetime.now(timezone.utc)
    db.flush()

    # API keys have no user and no role hierarchy of their own, so they get the
    # least-privileged role. `scopes` is carried on the Principal but NOT enforced
    # anywhere yet: do not treat it as access control.
    return Principal(
        user_id=None,
        org_id=str(api_key.org_id),
        role="member",
        scopes=list(api_key.scopes or []),
    )


# ---------------------------------------------------------------------------
# require_role
# ---------------------------------------------------------------------------


def require_role(*roles: str):
    """Dependency factory: 403 unless the principal's role is one of `roles`."""

    def _dependency(principal: Principal = Depends(current_principal)) -> Principal:
        if principal.role not in roles:
            raise HTTPException(
                status_code=403,
                detail={"error": "forbidden", "allowed_roles": list(roles)},
            )
        return principal

    return _dependency


def require_platform_admin(
    principal: Principal = Depends(require_role("owner", "admin")),
) -> Principal:
    """403 unless the caller is an owner/admin of the platform operator's org."""
    if not PLATFORM_ADMIN_ORG_ID or principal.org_id.lower() != PLATFORM_ADMIN_ORG_ID:
        raise HTTPException(status_code=403, detail={"error": "platform_admin_only"})
    return principal


# ---------------------------------------------------------------------------
# require_plan
# ---------------------------------------------------------------------------


def _effective_org_plan(db: Session, redis_client: redis_lib.Redis, org_id: str) -> str:
    """
    The org's plan right now — computed from its subscriptions (the source of truth),
    with Redis as a cache of at most 60 seconds.

    Never derived from a JWT claim (there is none), and never from a stored "current
    plan" flag: it is the highest plan whose subscription period contains now. The cache
    is dropped on every grant (src/billing/service.py) and its lifetime stops at the next
    moment the answer can change, so an expiry is seen on time, not up to 60s late.
    """
    # The cache is an optimisation, never a dependency: a Redis failure on
    # either side falls through to the DB read, which is the source of truth.
    cache_key = plan_cache_key(org_id)
    try:
        cached = redis_client.get(cache_key)
    except redis_lib.RedisError as exc:
        logger.warning(
            "plan cache read failed (%s); reading the DB", type(exc).__name__
        )
        cached = None
    if cached is not None:
        return cached

    now = datetime.now(timezone.utc)
    state = plan_state(db, uuid.UUID(org_id), now)
    ttl = _PLAN_CACHE_TTL_SECONDS
    if state.valid_until is not None:
        seconds_left = math.ceil((state.valid_until - now).total_seconds())
        ttl = max(1, min(ttl, seconds_left))

    try:
        redis_client.set(cache_key, state.plan, ex=ttl)
    except redis_lib.RedisError as exc:
        logger.warning(
            "plan cache write failed (%s); serving uncached", type(exc).__name__
        )
    return state.plan


def get_current_plan(
    principal: Principal = Depends(current_principal),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> str:
    """
    The caller's current plan, for FIELD-level tier gating inside a response.

    Distinct from require_plan: this never raises. Routes that gate by field
    (not by endpoint) depend on this instead of require_plan.
    """
    return _effective_org_plan(db, redis_client, principal.org_id)


def require_entitlement(key: str):
    """Dependency factory: 402 unless the org's plan has the boolean entitlement `key`.

    The 402 names the cheapest plan that does, read from the entitlement table — so the
    answer follows the table, not a plan name written here.
    """
    required = lowest_plan_with(lambda e: bool(e.get(key)))

    def _dependency(
        principal: Principal = Depends(current_principal),
        db: Session = Depends(get_db),
        redis_client: redis_lib.Redis = Depends(get_redis),
    ) -> Principal:
        plan = _effective_org_plan(db, redis_client, principal.org_id)
        if not entitlements_for(plan).get(key):
            raise HTTPException(
                status_code=402,
                detail={"error": "upgrade_required", "required_plan": required},
            )
        return principal

    return _dependency


def get_access(
    principal: Principal = Depends(current_principal),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> Access:
    """The caller's plan, entitlements and per-user gating facts, for the serializers."""
    plan = _effective_org_plan(db, redis_client, principal.org_id)
    entitlements = entitlements_for(plan)
    free_league = None
    if entitlements["leagues"] == "one" and principal.user_id is not None:
        free_league = db.execute(
            select(User.free_league).where(
                User.id == uuid.UUID(principal.user_id),
                User.org_id == uuid.UUID(principal.org_id),
            )
        ).scalar_one_or_none()
    sample = free_sample(db) if entitlements["leagues"] == "sample" else frozenset()
    return Access(plan, entitlements, UserContext(free_league, sample))


def require_plan(minimum: str):
    """Dependency factory: 402 unless the org's current plan ranks >= minimum."""
    minimum_rank = PLAN_RANK[minimum]

    def _dependency(
        principal: Principal = Depends(current_principal),
        db: Session = Depends(get_db),
        redis_client: redis_lib.Redis = Depends(get_redis),
    ) -> Principal:
        plan = _effective_org_plan(db, redis_client, principal.org_id)
        # An unrecognized cached plan value (e.g. a stale/renamed tier) never
        # grants access — only a known, sufficiently-ranked plan does.
        if PLAN_RANK.get(plan, 0) < minimum_rank:
            raise HTTPException(
                status_code=402,
                detail={"error": "upgrade_required", "required_plan": minimum},
            )
        return principal

    return _dependency


# ---------------------------------------------------------------------------
# Fixed-window counter shared by every Redis limiter below.
# ---------------------------------------------------------------------------


def _fixed_window_hit(
    redis_client: redis_lib.Redis, key: str, window: int
) -> tuple[int, int]:
    """Count one hit on `key`; returns (count_in_window, seconds_to_reset).

    INCR + EXPIRE NX + TTL in one MULTI/EXEC round trip: atomic, and only the
    call that creates the key starts its window (NX). Raises RedisError when
    Redis is unavailable — each caller decides whether that fails open or closed.
    NX needs Redis >= 7.0; on older servers it raises ResponseError (a RedisError).
    """
    pipe = redis_client.pipeline()
    pipe.incr(key)
    pipe.expire(key, window, nx=True)
    pipe.ttl(key)
    count, _, ttl = pipe.execute()
    return count, ttl


# ---------------------------------------------------------------------------
# enforce_daily_rate_limit
# ---------------------------------------------------------------------------


def _seconds_until_next_utc_midnight() -> int:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return int((tomorrow - now).total_seconds())


def enforce_daily_rate_limit(
    response: Response,
    principal: Principal = Depends(current_principal),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> Principal:
    """429 once the org's plan-based daily request quota is exhausted.

    Fails OPEN: the quota is a fairness/cost control, not a security boundary
    (authentication already happened), so a Redis outage serves the request
    unmetered rather than taking every data route down. Contrast rate_limit(),
    which guards login/register/refit and fails closed.
    """
    plan = _effective_org_plan(db, redis_client, principal.org_id)
    limit = entitlements_for(plan)["requests_per_day"]

    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    key = f"rl:{principal.org_id}:{day}"

    try:
        count, _ = _fixed_window_hit(redis_client, key, _RATE_LIMIT_KEY_TTL_SECONDS)
    except redis_lib.RedisError as exc:
        logger.error(
            "daily quota unavailable (%s); allowing the request unmetered",
            type(exc).__name__,
        )
        return principal

    if count > limit:
        raise HTTPException(
            status_code=429,
            detail={"error": "rate_limit_exceeded", "limit": limit},
            headers={
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
                "Retry-After": str(_seconds_until_next_utc_midnight()),
            },
        )

    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(max(0, limit - count))
    return principal


# ---------------------------------------------------------------------------
# Request limits for routes with no org to key on (login, register) and for a
# shared resource (refit). enforce_daily_rate_limit is per-org-per-day and
# needs a resolved principal, so it can't cover these.
#
# rate_limit() is the helper for these principal-less limits; both it and the
# daily quota count with _fixed_window_hit. Limits come from src.config
# (env-configurable) and are read at call time. Every dependency takes
# Depends(get_redis), so tests swap the client like everywhere else.
# ---------------------------------------------------------------------------


def forwarded_chain(request: Request) -> list[str]:
    """The X-Forwarded-For entries, left (claimed origin) to right (last proxy)."""
    raw = request.headers.get("x-forwarded-for", "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def client_ip(request: Request) -> str:
    """The caller's address, for rate limiting.

    Each trusted proxy APPENDS the address it received the request from, so the
    entry `TRUSTED_PROXY_HOPS` from the RIGHT is the one our own proxy chain
    vouches for. Anything to its left is client-supplied and spoofable, so it
    is never read. Run uvicorn with --no-proxy-headers: with
    --forwarded-allow-ips='*' it would instead pick the LEFTMOST (forgeable)
    entry and overwrite request.client before this function sees the header.

    With 0 hops (no proxy), or fewer entries than hops (the request did not
    arrive through the proxy chain we expect), fall back to the socket peer.

    `CLIENT_IP_HEADER`, when set, is read instead: one address the edge overwrites.
    """
    peer = request.client.host if request.client else "unknown"
    if config.CLIENT_IP_HEADER:
        return request.headers.get(config.CLIENT_IP_HEADER, "").strip()[:64] or peer
    hops = config.TRUSTED_PROXY_HOPS
    chain = forwarded_chain(request)
    if hops == 0 or len(chain) < hops:
        return peer
    return chain[-hops][:64]  # bounded: this string becomes part of a Redis key


def rate_limit(
    redis_client: redis_lib.Redis, scope: str, identity: str, limit: int, window: int
) -> None:
    """Allow `limit` calls per `window` seconds for (scope, identity); else 429.

    Fails CLOSED: if Redis is unavailable the request is refused with 503 rather
    than served unlimited. The error log names the scope and exception type
    only — never the identity (IP/email) or anything from the request body.
    """
    key = f"rlim:{scope}:{identity}"
    try:
        count, ttl = _fixed_window_hit(redis_client, key, window)
    except redis_lib.RedisError as exc:
        logger.error(
            "rate limiter unavailable for scope=%s (%s); failing closed",
            scope,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={"error": "rate_limiter_unavailable"},
            headers={"Retry-After": "5"},
        ) from exc
    if count > limit:
        raise HTTPException(
            status_code=429,
            detail={"error": "too_many_requests"},
            headers={"Retry-After": str(max(ttl, 1))},
        )


def login_ip_ceiling(
    request: Request, redis_client: redis_lib.Redis = Depends(get_redis)
) -> None:
    """One IP trying many emails. (The per-IP+email limit runs in the handler: the
    typed body is validated after dependencies run, so no dependency can read
    body.email.)"""
    rate_limit(
        redis_client, "login-ip", client_ip(request),
        config.LOGIN_IP_RATE_LIMIT, config.LOGIN_RATE_WINDOW_SECONDS,
    )  # fmt: skip


def register_limit(
    request: Request, redis_client: redis_lib.Redis = Depends(get_redis)
) -> None:
    rate_limit(
        redis_client, "register", client_ip(request),
        config.REGISTER_RATE_LIMIT, config.REGISTER_RATE_WINDOW_SECONDS,
    )  # fmt: skip


def refit_limit(redis_client: redis_lib.Redis = Depends(get_redis)) -> None:
    """One global counter: the refit is a shared, CPU-heavy resource."""
    rate_limit(
        redis_client, "refit", "global",
        config.REFIT_RATE_LIMIT, config.REFIT_RATE_WINDOW_SECONDS,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# The web feed: readable signed out. No credential = a visitor: every upcoming row is
# served locked, and only the free sample's finished matches are open.
# A credential that IS sent must be valid: a bad one is 401, never a silent downgrade.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Viewer:
    user_id: uuid.UUID | None  # None when signed out
    access: Access


def get_viewer(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> Viewer:
    if credentials is None:
        _web_limit(redis_client, f"ip:{client_ip(request)}")
        finished = UserContext(sample=free_sample(db, settled_only=True))
        return Viewer(None, Access("free", entitlements_for("free"), finished))
    principal = current_principal(credentials, db)
    if principal.user_id is None:  # API keys use the metered /v1/predictions routes
        raise HTTPException(
            status_code=403, detail={"error": "not_available_for_api_keys"}
        )
    _web_limit(redis_client, f"user:{principal.user_id}")
    return Viewer(uuid.UUID(principal.user_id), get_access(principal, db, redis_client))


def require_viewer(viewer: Viewer = Depends(get_viewer)) -> Viewer:
    """A signed-in dashboard user."""
    if viewer.user_id is None:
        raise HTTPException(status_code=401, detail={"error": "not_authenticated"})
    return viewer


def _web_limit(redis_client: redis_lib.Redis, identity: str) -> None:
    """Fails OPEN, like the daily quota: a Redis outage must not take the site down."""
    try:
        count, ttl = _fixed_window_hit(
            redis_client, f"rlim:web:{identity}", config.WEB_RATE_WINDOW_SECONDS
        )
    except redis_lib.RedisError as exc:
        logger.error("web limiter unavailable (%s); allowing", type(exc).__name__)
        return
    if count > config.WEB_RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail={"error": "too_many_requests"},
            headers={"Retry-After": str(max(ttl, 1))},
        )
