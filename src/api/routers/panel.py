"""The owner's panel inside the Mini App. Mounted at /v1 by src/api/__init__.py.

Two locks. First, every route answers 404 unless the caller is signed in as the Telegram
account ADMIN_TELEGRAM_ID (Telegram signs that login, so it cannot be claimed). Then all
but the login need a session from POST /v1/panel/login (phone number + password), sent as
`X-Panel-Session`. The password may be short: only that one account can even try it, five
times per 15 minutes.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import uuid
from datetime import datetime, time, timedelta, timezone
from typing import Literal

import redis as redis_lib
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import exists, func, or_, select, true, update
from sqlalchemy.orm import Session

from src import activity, config
from src.api import health
from src.api.deps import (
    Viewer,
    get_db,
    get_redis,
    rate_limit,
    refit_limit,
    require_viewer,
)
from src.api.routers.matches import accuracy
from src.api.routers.payments import is_owner
from src.api.serializers import _as_utc
from src.billing.catalog import format_amount
from src.billing.plans import plan_state
from src.billing.service import grant_and_commit
from src.core import telegram_bot
from src.leagues import display_name
from src.models import (
    Activity,
    ApiKey,
    Identity,
    Order,
    Organization,
    Payment,
    Prediction,
    Subscription,
    User,
)

logger = logging.getLogger(__name__)
router = APIRouter()

SESSION_SECONDS = 8 * 3600
PAGE = 50
Source = Literal["all", "bot", "web", "api"]
_PAID_SOURCES = ("purchase", "upgrade_credit")


# --- what the apps report -------------------------------------------------------


class Event(BaseModel):
    kind: Literal["open", "locked", "plans"]
    source: Literal["bot", "web"]


@router.post("/me/events", status_code=204, response_class=Response)
def event(
    body: Event,
    viewer: Viewer = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> None:
    db.execute(
        update(User)
        .where(User.id == viewer.user_id)
        .values(last_seen_at=datetime.now(timezone.utc))
    )
    activity.record(db, body.source, body.kind, str(viewer.user_id))


# --- the two locks --------------------------------------------------------------


def owner(
    viewer: Viewer = Depends(require_viewer), db: Session = Depends(get_db)
) -> uuid.UUID:
    subject = db.execute(
        select(Identity.provider_subject).where(
            Identity.user_id == viewer.user_id, Identity.provider == "telegram"
        )
    ).scalar_one_or_none()
    if subject is None or not is_owner(int(subject)):
        raise HTTPException(status_code=404, detail="Not Found")
    return viewer.user_id


def _session_key(token: str) -> str:
    return f"panel:{hashlib.sha256(token.encode()).hexdigest()}"


def unlocked(
    user_id: uuid.UUID = Depends(owner),
    x_panel_session: str = Header(""),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> uuid.UUID:
    try:
        holder = x_panel_session and redis_client.get(_session_key(x_panel_session))
    except redis_lib.RedisError:
        raise HTTPException(status_code=503, detail={"error": "panel_unavailable"})
    if holder != str(user_id):
        # 403, not 401: the Telegram login is fine, only the panel is locked
        raise HTTPException(status_code=403, detail={"error": "panel_locked"})
    return user_id


@router.get("/panel", status_code=204, response_class=Response)
def panel_exists(_: uuid.UUID = Depends(owner)) -> None:
    """204 for the owner, 404 for everyone else: whether to show the login at all."""


class PanelLogin(BaseModel):
    phone: str = Field(..., max_length=40)
    password: str = Field(..., max_length=200)


@router.post("/panel/login")
def panel_login(
    body: PanelLogin,
    user_id: uuid.UUID = Depends(owner),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    if len(config.ADMIN_PHONE) < 9 or not config.ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail={"error": "panel_not_configured"})
    rate_limit(redis_client, "panel", str(user_id), 5, 900)
    # The last nine digits: with or without +998, spaces and brackets.
    phone = "".join(c for c in body.phone if c.isdigit())[-9:]
    phone_ok = hmac.compare_digest(phone.encode(), config.ADMIN_PHONE[-9:].encode())
    password_ok = hmac.compare_digest(
        body.password.strip().encode(), config.ADMIN_PASSWORD.encode()
    )
    if not (phone_ok and password_ok):
        logger.warning("owner panel: wrong number or password")
        raise HTTPException(status_code=403, detail={"error": "wrong_code"})
    token = secrets.token_urlsafe(32)
    redis_client.set(_session_key(token), str(user_id), ex=SESSION_SECONDS)
    redis_client.delete(f"rlim:panel:{user_id}")
    return {"token": token, "expires_in": SESSION_SECONDS}


# --- dashboard ------------------------------------------------------------------


def _running(now: datetime, plan: str | None = None, sources=None):
    """EXISTS: the organization of the outer query has a running subscription."""
    return exists().where(
        Subscription.org_id == Organization.id,
        Subscription.starts_at <= now,
        Subscription.ends_at > now,
        Subscription.plan == plan if plan else true(),
        Subscription.source.in_(sources) if sources else true(),
    )


def _plan_is(plan: str, now: datetime):
    if plan == "max":
        return _running(now, "max")
    if plan == "pro":
        return _running(now, "pro") & ~_running(now, "max")
    return ~_running(now)


def _in_source(source: str):
    """Accounts by where they come from: Telegram, the website, or holding an API key."""
    telegram = exists().where(
        User.org_id == Organization.id,
        Identity.user_id == User.id,
        Identity.provider == "telegram",
    )
    return {
        "all": true(),
        "bot": telegram,
        "web": ~telegram,
        "api": exists().where(
            ApiKey.org_id == Organization.id, ApiKey.revoked_at.is_(None)
        ),
    }[source]


@router.get("/panel/overview", dependencies=[Depends(unlocked)])
def overview(
    period: Literal["1", "7", "30"] = Query("7", alias="days"),
    source: Source = Query("all"),
    db: Session = Depends(get_db),
) -> dict:
    days, now = int(period), datetime.now(timezone.utc)
    today = activity.local_day(now)
    first = today - timedelta(days=days - 1)
    start = datetime.combine(first, time(), activity.LOCAL).astimezone(timezone.utc)
    scope = _in_source(source)

    def count(*where) -> int:
        return db.scalar(select(func.count()).select_from(Organization).where(*where))

    def new_users(since, until, *where) -> int:
        return db.scalar(
            select(func.count())
            .select_from(User)
            .join(Organization, User.org_id == Organization.id)
            .where(User.created_at >= since, User.created_at < until, *where)
        )

    # Opens: this period, the one before it, and at least a week for the chart.
    chart_days = max(days, 7)
    since = min(first - timedelta(days=days), today - timedelta(days=chart_days - 1))
    # ponytail: loads one row per person per day; aggregate in SQL past ~100k rows.
    opens = db.execute(
        select(Activity.day, Activity.source, Activity.who).where(
            Activity.kind == "open", Activity.day >= since
        )
    ).all()
    if source == "api":
        active = count(
            exists().where(
                ApiKey.org_id == Organization.id, ApiKey.last_used_at >= start
            )
        )
        before = None  # a key only remembers its last use
    else:
        mine = [r for r in opens if source in ("all", r.source)]
        active = len({r.who for r in mine if r.day >= first})
        before = len(
            {r.who for r in mine if first - timedelta(days=days) <= r.day < first}
        )
    per_day = {"bot": {}, "web": {}}
    for r in opens:
        per_day[r.source].setdefault(r.day, set()).add(r.who)
    axis = [today - timedelta(days=d) for d in range(chart_days - 1, -1, -1)]

    accounts = count(scope)
    paying = count(scope, _running(now, sources=_PAID_SOURCES))
    first_paid = (
        select(Subscription.org_id)
        .where(Subscription.source.in_(_PAID_SOURCES))
        .group_by(Subscription.org_id)
        .having(func.min(Subscription.starts_at) >= start)
    )
    signups = new_users(start, now + timedelta(days=1), scope)
    return {
        "active": active,
        "active_before": before,
        "signups": signups,
        "signups_telegram": new_users(
            start, now + timedelta(days=1), scope, _in_source("bot")
        ),
        "accounts": accounts,
        "paying": paying,
        "paying_new": count(scope, Organization.id.in_(first_paid)),
        "daily": {
            s: [len(per_day[s].get(d, ())) for d in axis] for s in ("bot", "web")
        },
        "funnel": _funnel(db, first, start),
        "plans": {p: count(scope, _plan_is(p, now)) for p in ("free", "pro", "max")},
        "revenue": _revenue(db, today, scope),
    }


def _funnel(db: Session, first, start: datetime) -> list[dict]:
    """People in the bot, step by step. A /start counts by Telegram id and everything else
    by account, so both are brought to the Telegram id."""
    telegram = {
        str(r.user_id): r.provider_subject
        for r in db.execute(
            select(Identity.user_id, Identity.provider_subject).where(
                Identity.provider == "telegram"
            )
        )
    }
    people: dict[str, set] = {k: set() for k in ("start", "open", "locked", "plans")}
    for kind, who in db.execute(
        select(Activity.kind, Activity.who).where(
            Activity.source == "bot", Activity.day >= first
        )
    ):
        person = who[3:] if who.startswith("tg:") else telegram.get(who)
        if person and kind in people:
            people[kind].add(person)
    paid = {
        telegram.get(str(user_id))
        for user_id in db.scalars(
            select(Order.user_id).where(Order.status == "paid", Order.paid_at >= start)
        )
    } - {None}
    return [
        {"step": "Opened bot", "n": len(people["start"] | people["open"])},
        {"step": "Logged in", "n": len(people["open"])},
        {"step": "Tapped a locked pick", "n": len(people["locked"])},
        {"step": "Opened Plans", "n": len(people["plans"])},
        {"step": "Paid", "n": len(paid)},
    ]


def _revenue(db: Session, today, scope) -> dict:
    """Approved payments since the first of this month, and how they were sent."""
    month = datetime.combine(today.replace(day=1), time(), activity.LOCAL)
    rows = db.execute(
        select(Order.amount_minor, Payment.raw_event)
        .join(Payment, Payment.order_id == Order.id)
        .join(Organization, Organization.id == Order.org_id)
        .where(
            Order.status == "paid",
            Order.currency == "UZS",
            Order.paid_at >= month.astimezone(timezone.utc),
            scope,
        )
    ).all()
    methods = {"card": 0, "click": 0, "qr": 0}
    for _, raw in rows:
        method = (raw or {}).get("method")
        if method in methods:
            methods[method] += 1
    return {
        "month": format_amount(sum(int(r.amount_minor) for r in rows), "UZS"),
        "payments": len(rows),
        "methods": methods,
    }


# --- users ----------------------------------------------------------------------


def _person(user: User, identity: Identity | None, org: Organization) -> dict:
    return {
        "id": str(user.id),
        "name": (identity and identity.first_name) or user.email or org.name,
        "via": "Telegram" if identity else "Website",
        "seen_at": _as_utc(user.last_seen_at),
    }


def _people():
    return (
        select(User, Identity, Organization)
        .join(Organization, User.org_id == Organization.id)
        .outerjoin(
            Identity, (Identity.user_id == User.id) & (Identity.provider == "telegram")
        )
    )


@router.get("/panel/users", dependencies=[Depends(unlocked)])
def users(
    plan: Literal["all", "free", "pro", "max"] = Query("all"),
    q: str = Query("", max_length=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    now = datetime.now(timezone.utc)
    query = _people()
    if plan != "all":
        query = query.where(_plan_is(plan, now))
    if q := q.strip():
        query = query.where(
            or_(
                Identity.first_name.icontains(q, autoescape=True),
                Identity.provider_subject.startswith(q, autoescape=True),
                Identity.username.icontains(q.lstrip("@"), autoescape=True),
                Identity.phone.contains(q, autoescape=True),
                User.email.icontains(q, autoescape=True),
                Organization.name.icontains(q, autoescape=True),
            )
        )
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.execute(
        query.order_by(
            User.last_seen_at.desc().nulls_last(), User.created_at.desc(), User.id
        )
        .offset(offset)
        .limit(PAGE)
    ).all()
    return {
        "total": total,
        "items": [
            {**_person(*row), "plan": plan_state(db, row[2].id, now).plan}
            for row in rows
        ],
    }


def _one(db: Session, user_id: uuid.UUID):
    row = db.execute(_people().where(User.id == user_id)).first()
    if row is None:
        raise HTTPException(status_code=404, detail={"error": "user_not_found"})
    return row


@router.get("/panel/users/{user_id}", dependencies=[Depends(unlocked)])
def one_user(user_id: uuid.UUID, db: Session = Depends(get_db)) -> dict:
    user, identity, org = _one(db, user_id)
    now = datetime.now(timezone.utc)
    state = plan_state(db, org.id, now)
    month_ago = activity.local_day(now) - timedelta(days=29)
    return {
        **_person(user, identity, org),
        "telegram_id": identity.provider_subject if identity else None,
        "language": identity.language_code if identity else None,
        "email": user.email,
        "username": identity.username if identity else None,
        "phone": identity.phone if identity else None,
        "plan": state.plan,
        "ends_at": state.ends_at,
        "joined_at": _as_utc(user.created_at),
        "opens": db.scalar(
            select(func.coalesce(func.sum(Activity.n), 0)).where(
                Activity.who == str(user.id),
                Activity.kind == "open",
                Activity.day >= month_ago,
            )
        ),
        "league": display_name(user.free_league) if user.free_league else None,
        "history": [
            {
                "plan": s.plan,
                "source": s.source,
                "starts_at": _as_utc(s.starts_at),
                "ends_at": _as_utc(s.ends_at),
            }
            for s in db.scalars(
                select(Subscription)
                .where(Subscription.org_id == org.id)
                .order_by(Subscription.starts_at.desc())
                .limit(20)
            )
        ],
    }


class PanelGrant(BaseModel):
    plan: Literal["pro", "max"]
    days: Literal[30, 90, 365]


@router.post("/panel/users/{user_id}/grant")
def grant(
    user_id: uuid.UUID,
    body: PanelGrant,
    admin_id: uuid.UUID = Depends(unlocked),
    db: Session = Depends(get_db),
    redis_client: redis_lib.Redis = Depends(get_redis),
) -> dict:
    org_id = _one(db, user_id)[2].id
    grant_and_commit(
        db, redis_client, org_id, body.plan, body.days, "manual",
        granted_by=admin_id, reason="owner panel",
    )  # fmt: skip
    logger.info(
        "owner panel grant: org=%s plan=%s days=%s", org_id, body.plan, body.days
    )
    return one_user(user_id, db)


# --- health ---------------------------------------------------------------------


@router.get("/panel/health", dependencies=[Depends(unlocked)])
def health_screen(
    db: Session = Depends(get_db), redis_client: redis_lib.Redis = Depends(get_redis)
) -> dict:
    try:
        hook = telegram_bot.call("getWebhookInfo")
        failed_at = hook.get("last_error_date", 0)
        recent = failed_at > datetime.now(timezone.utc).timestamp() - 3600
        bot = {
            "ok": bool(hook.get("url")) and not (recent and hook["pending_update_count"]),
            "waiting": hook["pending_update_count"],
        }  # fmt: skip
    except telegram_bot.TelegramSendError:
        bot = {"ok": False, "waiting": None}
    now = datetime.now(timezone.utc)
    model = accuracy(db, (now - timedelta(days=30)).replace(tzinfo=None))
    return {
        "bot": bot,
        **health.read(redis_client),
        "model": {
            "name": config.MODEL_PATH,
            "settled": model["settled"],
            "leagues": model["by_league"],
            "updated_at": _as_utc(db.scalar(select(func.max(Prediction.created_at)))),
        },
        "checks": [
            {"ok": True, "text": "Private API routes need a login"},
            {"ok": True, "text": "Login and sign-up are rate limited"},
            {
                "ok": not config.DOCS_ENABLED,
                "text": "API documentation is hidden from the public",
            },
            {
                "ok": len(config.ADMIN_PASSWORD) >= 10,
                "text": "Panel password has at least 10 characters",
            },
            # Nothing here can see whether this was done, so it only reminds.
            {"ok": None, "text": "Rotate ODDS_API_KEY (it is in git history)"},
        ],
    }


@router.post("/panel/refit", dependencies=[Depends(unlocked), Depends(refit_limit)])
def refit(request: Request, db: Session = Depends(get_db)) -> dict:
    from src.api import refit_model  # src.api imports this module

    return {"message": refit_model(request, db).message}
