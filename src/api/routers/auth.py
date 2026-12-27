"""Auth router: register, login, refresh, logout, me.

Mounted at /v1/auth by src/api/__init__.py.
"""

from __future__ import annotations

import base64
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src import channel, config
from src.api.deps import (
    Principal,
    client_ip,
    current_principal,
    get_db,
    get_redis,
    login_ip_ceiling,
    rate_limit,
    register_limit,
)
from src.billing.entitlements import entitlements_for
from src.billing.access import UserContext, needs_league_choice
from src.billing.free_league import changeable_at
from src.billing.plans import plan_state
from src.core.telegram import (
    TelegramAuthError,
    TelegramUser,
    validate_init_data,
)
from src.core.security import (
    RefreshTokenInvalidError,
    RefreshTokenReuseError,
    create_access_token,
    hash_password,
    hash_token,
    issue_refresh_token,
    rotate_refresh_token,
    verify_password,
)
from src.leagues import available_leagues, display_name
from src.models import Identity, Organization, RefreshToken, User

logger = logging.getLogger(__name__)
router = APIRouter()


class RegisterRequest(BaseModel):
    org_name: str = Field(..., min_length=1)
    email: EmailStr
    password: str = Field(..., min_length=8)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TelegramLoginRequest(BaseModel):
    # The raw query string Telegram gave the Mini App (window.Telegram.WebApp.initData).
    init_data: str = Field(..., min_length=1, max_length=4096)


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class LeagueOut(BaseModel):
    key: str
    display_name: str


class MeResponse(BaseModel):
    user_id: str
    org_id: str
    email: str | None  # None for a Telegram-only account
    name: str | None  # this and the rest of the block: from Telegram
    telegram_id: str | None
    username: str | None
    language: str | None
    phone: str | None
    photo: str | None  # a data: URL
    role: str
    plan: str
    ends_at: datetime | None  # end of the current paid run; None on free
    entitlements: dict
    free_league: str | None
    free_league_display_name: str | None
    # None = the user may change it right now (or has not chosen yet).
    free_league_changeable_at: datetime | None
    needs_league_choice: bool
    available_leagues: list[LeagueOut]


def _issue_token_pair(db: Session, user: User, org: Organization) -> TokenPair:
    access = create_access_token(sub=str(user.id), org=str(org.id), role=user.role)
    raw_refresh, _ = issue_refresh_token(db, user.id)
    return TokenPair(access_token=access, refresh_token=raw_refresh)


@router.post(
    "/register",
    response_model=TokenPair,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(register_limit)],
)
def register(body: RegisterRequest, db: Session = Depends(get_db)) -> TokenPair:
    """Create an organization and its first (owner) user, and log them in."""
    if not config.EMAIL_SIGNUP:
        raise HTTPException(status_code=403, detail={"error": "telegram_only"})
    existing = db.execute(
        select(User).where(User.email == body.email)
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail={"error": "email_taken"})

    org = Organization(name=body.org_name)
    db.add(org)
    db.flush()  # org.id populated (needed for user.org_id FK below)

    user = User(
        org_id=org.id,
        email=body.email,
        password_hash=hash_password(body.password),
        role="owner",
    )
    db.add(user)
    db.flush()  # user.id populated (needed for the access token + refresh token FK)

    pair = _issue_token_pair(db, user, org)
    db.commit()
    return pair


@router.post(
    "/login", response_model=TokenPair, dependencies=[Depends(login_ip_ceiling)]
)
def login(
    body: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    redis_client=Depends(get_redis),
) -> TokenPair:
    # The per-IP ceiling already ran (dependency). This one is per (IP, email) and
    # counts every attempt. It lives here, not in a dependency, because the typed
    # body is validated after dependencies run, so a dependency can't read the email.
    rate_limit(
        redis_client, "login", f"{client_ip(request)}|{body.email.lower()}",
        config.LOGIN_RATE_LIMIT, config.LOGIN_RATE_WINDOW_SECONDS,
    )  # fmt: skip

    user = db.execute(select(User).where(User.email == body.email)).scalar_one_or_none()
    if (
        user is None
        or not user.is_active
        or user.password_hash
        is None  # a Telegram-only account has no password to check
        or not verify_password(body.password, user.password_hash)
    ):
        raise HTTPException(status_code=401, detail={"error": "invalid_credentials"})

    org = db.get(Organization, user.org_id)
    pair = _issue_token_pair(db, user, org)
    db.commit()
    return pair


def has_telegram_account(db: Session, telegram_id: int) -> bool:
    return (
        db.execute(
            select(Identity.id).where(
                Identity.provider == "telegram",
                Identity.provider_subject == str(telegram_id),
            )
        ).first()
        is not None
    )


def _telegram_user_and_org(
    db: Session, tg: TelegramUser
) -> tuple[User, Organization] | None:
    identity = db.execute(
        select(Identity).where(
            Identity.provider == "telegram", Identity.provider_subject == str(tg.id)
        )
    ).scalar_one_or_none()
    if identity is None:
        return None
    # Keep the display fields fresh.
    identity.first_name, identity.language_code = tg.first_name, tg.language_code
    user = db.get(User, identity.user_id)
    return user, db.get(Organization, user.org_id)


@router.post(
    "/telegram", response_model=TokenPair, dependencies=[Depends(login_ip_ceiling)]
)
def telegram_login(
    body: TelegramLoginRequest,
    db: Session = Depends(get_db),
    redis_client=Depends(get_redis),
) -> TokenPair:
    """Sign in (or sign up) with a Telegram Mini App's signed `initData`.

    The first login creates a user with no e-mail and no password, a personal free
    organization and an identity row; later logins find the same user. The client
    exchanges the payload once for a token pair and then uses /refresh.
    """
    if not config.TELEGRAM_BOT_TOKEN:
        raise HTTPException(
            status_code=503, detail={"error": "telegram_auth_not_configured"}
        )
    try:
        tg = validate_init_data(
            body.init_data,
            config.TELEGRAM_BOT_TOKEN,
            datetime.now(timezone.utc).timestamp(),
        )
    except TelegramAuthError as exc:  # expired and invalid carry different codes
        raise HTTPException(status_code=401, detail={"error": exc.code}) from exc

    # Per Telegram id, and only AFTER the signature checked out: counting unsigned input
    # would let anyone burn a victim's allowance by sending their id in a forged payload.
    rate_limit(
        redis_client, "telegram", str(tg.id),
        config.LOGIN_RATE_LIMIT, config.LOGIN_RATE_WINDOW_SECONDS,
    )  # fmt: skip

    if not has_telegram_account(db, tg.id) and (url := channel.must_join(tg.id)):
        raise HTTPException(
            status_code=403, detail={"error": "subscribe_first", "url": url}
        )
    return sign_in_telegram(db, tg)


def sign_in_telegram(
    db: Session, tg: TelegramUser, profile: dict | None = None
) -> TokenPair:
    """A session for a person Telegram has vouched for; their account is created the first
    time. `profile`: further Identity columns to save."""
    found = _telegram_user_and_org(db, tg)
    if found is None:
        org = Organization(name=(tg.first_name or "Telegram user")[:64])
        db.add(org)
        db.flush()
        user = User(org_id=org.id, email=None, password_hash=None, role="owner")
        db.add(user)
        db.flush()
        db.add(
            Identity(
                user_id=user.id,
                provider="telegram",
                provider_subject=str(tg.id),
                first_name=tg.first_name,
                language_code=tg.language_code,
            )
        )
        try:
            db.flush()
        except IntegrityError:
            # Two first logins raced: the other request created the identity. Use theirs.
            db.rollback()
            found = _telegram_user_and_org(db, tg)
            if found is None:
                raise
            user, org = found
    else:
        user, org = found

    if not user.is_active:
        db.rollback()
        raise HTTPException(status_code=401, detail={"error": "invalid_credentials"})
    if profile:
        db.execute(
            update(Identity)
            .where(
                Identity.provider == "telegram", Identity.provider_subject == str(tg.id)
            )
            .values(**profile)
        )
    pair = _issue_token_pair(db, user, org)
    db.commit()
    return pair


@router.post("/refresh", response_model=TokenPair)
def refresh(body: RefreshRequest, db: Session = Depends(get_db)) -> TokenPair:
    try:
        raw_new, new_token = rotate_refresh_token(db, body.refresh_token)
    except RefreshTokenReuseError as exc:
        # rotate_refresh_token already revoked the chain on this session;
        # persist that before responding.
        db.commit()
        logger.warning(
            "Refresh token reuse detected for user_id=%s (possible theft).", exc.user_id
        )
        raise HTTPException(
            status_code=401, detail={"error": "refresh_token_reused"}
        ) from exc
    except RefreshTokenInvalidError as exc:
        raise HTTPException(
            status_code=401, detail={"error": "invalid_refresh_token"}
        ) from exc

    user = db.get(User, new_token.user_id)
    if user is None or not user.is_active:
        db.rollback()
        raise HTTPException(status_code=401, detail={"error": "invalid_refresh_token"})

    org = db.get(Organization, user.org_id)
    access = create_access_token(sub=str(user.id), org=str(org.id), role=user.role)
    db.commit()
    return TokenPair(access_token=access, refresh_token=raw_new)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(body: LogoutRequest, db: Session = Depends(get_db)) -> None:
    """Revoke one refresh token. Idempotent: always 204, even if unknown."""
    token_hash = hash_token(body.refresh_token)
    token = db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    ).scalar_one_or_none()
    if token is not None and token.revoked_at is None:
        token.revoked_at = datetime.now(timezone.utc)
        db.commit()
    return None


@router.get("/me", response_model=MeResponse)
def me(
    principal: Principal = Depends(current_principal),
    db: Session = Depends(get_db),
) -> MeResponse:
    """The authenticated dashboard user's profile — not available for API keys."""
    if principal.user_id is None:
        raise HTTPException(
            status_code=403, detail={"error": "not_available_for_api_keys"}
        )

    user = db.get(User, uuid.UUID(principal.user_id))
    if user is None:
        raise HTTPException(status_code=401, detail={"error": "invalid_token"})

    now = datetime.now(timezone.utc)
    state = plan_state(db, user.org_id, now)
    entitlements = entitlements_for(state.plan)
    who = db.scalar(
        select(Identity).where(
            Identity.user_id == user.id, Identity.provider == "telegram"
        )
    )
    photo = who.photo if who else None
    return MeResponse(
        user_id=str(user.id),
        org_id=str(user.org_id),
        email=user.email,
        name=" ".join(filter(None, (who.first_name, who.last_name))) if who else None,
        telegram_id=who.provider_subject if who else None,
        username=who.username if who else None,
        language=who.language_code if who else None,
        phone=who.phone if who else None,
        photo=photo and f"data:image/jpeg;base64,{base64.b64encode(photo).decode()}",
        role=user.role,
        plan=state.plan,
        ends_at=state.ends_at,
        entitlements=entitlements,
        free_league=user.free_league,
        free_league_display_name=(
            display_name(user.free_league) if user.free_league else None
        ),
        free_league_changeable_at=changeable_at(user, now),
        needs_league_choice=needs_league_choice(
            entitlements, UserContext(free_league=user.free_league)
        ),
        available_leagues=[LeagueOut(**league) for league in available_leagues(db)],
    )
