"""Configuration for the betting value detection system — load from environment / .env."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _float(name: str, default: str) -> float:
    return float(os.getenv(name, default).strip())


def _int(name: str, default: str) -> int:
    return int(os.getenv(name, default).strip())


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _prediction_horizon_days() -> int | None:
    raw = os.getenv("PREDICTION_HORIZON_DAYS", "").strip()
    if not raw:
        return None
    return max(1, int(raw))


_DEFAULT_DATABASE_URL = (
    "postgresql+psycopg2://postgres:postgres@localhost:5432/stakeproject"
)


def normalize_database_url(raw: str) -> str:
    """A bare ``postgresql://`` (or ``postgres://``) URL, which is what Railway, Neon and
    most hosts hand out, means psycopg2 here. SQLAlchemy 2.1 changed the bare scheme to
    psycopg 3, which is not installed, so say the driver explicitly. A URL that already
    names a driver (``postgresql+psycopg2://``, ``postgresql+psycopg://``) is left alone.
    Raises ValueError for any other database.
    """
    from sqlalchemy.engine.url import make_url

    u = make_url(raw)
    if u.get_backend_name() not in ("postgresql", "postgres"):
        raise ValueError("Only postgresql DATABASE_URL is supported in this project.")
    if u.drivername in ("postgresql", "postgres"):
        return u.set(drivername="postgresql+psycopg2").render_as_string(
            hide_password=False
        )
    return raw


def _database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip() or _DEFAULT_DATABASE_URL
    return normalize_database_url(raw)


DATABASE_URL = _database_url()
PREDICTION_HORIZON_DAYS = _prediction_horizon_days()

# The one organization allowed to run global operations (POST /model/refit).
# Unset = nobody can; the endpoint fails closed rather than trusting every
# customer's admin with a CPU-heavy, all-tenant side effect.
PLATFORM_ADMIN_ORG_ID = os.getenv("PLATFORM_ADMIN_ORG_ID", "").strip().lower()

# /docs, /redoc and /openapi.json publish the whole API surface, so they are
# served ONLY for a recognised dev value. Unset, "prod", a typo, anything else
# counts as production: a forgotten variable must never expose the docs.
_DEV_ENVIRONMENTS = {"development", "dev", "local", "test"}
ENVIRONMENT = os.getenv("ENVIRONMENT", "production").strip().lower()
DOCS_ENABLED = ENVIRONMENT in _DEV_ENVIRONMENTS

# CORS: the dashboard origins allowed to call the API with credentials. An explicit list
# of at most MAX_DASHBOARD_ORIGINS exact origins — never "*" (credentialed requests from
# any site) and no patterns. Parsed by the API at import (src/api), not here, so the
# pipeline jobs (main.py, settle_cycle) never need it. Unset: the local dev origin in
# development, and a refusal to boot anywhere else — a forgotten variable must not
# silently leave production pointing at localhost.
MAX_DASHBOARD_ORIGINS = 3
DEV_DASHBOARD_ORIGIN = "http://localhost:5173"
_ORIGIN_RE = re.compile(
    r"^https?://[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?(:\d{1,5})?$"
)


def parse_dashboard_origins(raw: str | None, environment: str) -> list[str]:
    """DASHBOARD_ORIGINS -> a validated list of exact origins; ValueError otherwise."""
    raw = (raw or "").strip()
    if not raw:
        if environment in _DEV_ENVIRONMENTS:
            return [DEV_DASHBOARD_ORIGIN]
        raise ValueError(
            "DASHBOARD_ORIGINS is not set. Outside development it must list the "
            "dashboard origin(s), e.g. https://app.example.com"
        )
    origins: list[str] = []
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            raise ValueError("DASHBOARD_ORIGINS has an empty entry (stray comma?)")
        if "*" in entry:
            raise ValueError(
                "DASHBOARD_ORIGINS must list exact origins; '*' is never allowed "
                "because CORS is configured with allow_credentials=True"
            )
        if not _ORIGIN_RE.match(entry):
            raise ValueError(
                f"DASHBOARD_ORIGINS entry {entry!r} is not an origin: use "
                "scheme://host[:port] with no path or trailing slash"
            )
        if entry not in origins:
            origins.append(entry)
    if len(origins) > MAX_DASHBOARD_ORIGINS:
        raise ValueError(
            f"DASHBOARD_ORIGINS lists {len(origins)} origins; the maximum is "
            f"{MAX_DASHBOARD_ORIGINS}"
        )
    return origins


def dashboard_origins() -> list[str]:
    return parse_dashboard_origins(os.getenv("DASHBOARD_ORIGINS"), ENVIRONMENT)


# Betting fields in the prediction API (fair odds, edge %, recommended selection,
# kelly stake %). Off for launch: the model's numbers are served, the betting
# advice derived from them is not. Applies to every tier; read per request in
# src/api/serializers.py, the only place tier logic lives.
BETTING_FIELDS_ENABLED = _bool("BETTING_FIELDS_ENABLED", False)

# What each plan includes — the ONLY place plan names meet capabilities. Code gates on
# these keys, never on a plan name (src/billing/entitlements.py), so a plan's contents
# can change here without touching a router.
#   leagues           "sample" (FREE_MATCHES per 48 hours, src/billing/sample.py), a tuple of
#                     league keys, "one" (the league the user picked) or "all"
#   requests_per_day  daily API quota per organisation
#   delay_hours       hours after kickoff before probabilities show (0 = live)
#   deep_stats        model_version + the settlement block
#   betting_fields    fair odds / edge / kelly, still behind BETTING_FIELDS_ENABLED
#   ai_preview        None, or "full"; no preview data exists yet, so nothing is served
#   api_keys          may create API keys
#   early_hours       exposed in /me but NOT enforced yet.
#   TODO(early_access): decide the baseline publish window, then gate on this; until then
#   it must not be advertised.
PLAN_ORDER = ("free", "pro", "max")  # lowest to highest
CORE_LEAGUES = ("soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga")
FREE_MATCHES = 4  # open per 48 hours on the free plan; the apps' texts say "4" too
ENTITLEMENTS = {
    "free": {
        "leagues": "sample",
        "requests_per_day": 100,
        "delay_hours": 0,
        "deep_stats": False,
        "betting_fields": False,
        "ai_preview": None,
        "api_keys": False,
        "early_hours": 0,
    },
    "pro": {
        "leagues": CORE_LEAGUES,
        "requests_per_day": 10_000,
        "delay_hours": 0,
        "deep_stats": False,
        "betting_fields": True,
        "ai_preview": "full",
        "api_keys": False,
        "early_hours": 24,
    },
    "max": {
        "leagues": "all",
        "requests_per_day": 100_000,
        "delay_hours": 0,
        "deep_stats": True,
        "betting_fields": True,
        "ai_preview": "full",
        "api_keys": True,
        "early_hours": 48,
    },
}

# Which model produces the served 1X2 probabilities (main.py and /predict):
#   blend  the average of the two below; main.py adds the shots model and the bookmakers'
#          odds (ODDS_WEIGHT). Default: it won on unseen matches (HOW_IT_CALCULATES.md).
#          Falls back to elo when Dixon-Coles is not fitted.
#   elo    Elo -> expected goals -> independent Poisson (src/predict.py).
#   dc     the fitted Dixon-Coles engine (src/poisson_model.py).
MODEL_PATH = os.getenv("MODEL_PATH", "blend").strip().lower()
if MODEL_PATH not in ("blend", "elo", "dc"):
    raise ValueError(f"MODEL_PATH must be 'blend', 'elo' or 'dc', got {MODEL_PATH!r}")
# Share of the bookmakers' pre-match odds (margin removed) in the stored blend forecasts; the
# rest is our own models. On 2020/21-2024/25 more odds was always better and 0.75 got nearly
# all of the gain (HOW_IT_CALCULATES.md). 0 = our own models only.
ODDS_WEIGHT = _float("ODDS_WEIGHT", "0.75")
if not 0 <= ODDS_WEIGHT <= 1:
    raise ValueError("ODDS_WEIGHT must be between 0 and 1")
# Temperature for the elo probabilities (also inside the blend): p ∝ p^(1/T), renormalised; 1.0 = off. 1.147 was fitted on
# matches before 2026-07-01 and improved log loss on the held-out matches from that date
# (reports/backtest_2026-12-14_serving.md). Refit with `python -m src.backtest`.
MODEL_TEMPERATURE = _float("MODEL_TEMPERATURE", "1.147")
if MODEL_TEMPERATURE <= 0:
    raise ValueError("MODEL_TEMPERATURE must be positive")

# A team needs this many completed matches before a forecast involving it is published:
# main.py stores none for such a fixture, and the backtest scores the same population.
MIN_TEAM_MATCHES = _int("MIN_TEAM_MATCHES", "10")

# Proxies in front of the app that each APPEND to X-Forwarded-For. The client
# is the entry that many hops from the RIGHT (the left side is client-forgeable).
# 0 = no proxy: ignore the header and use the socket peer. Render: 1 — VERIFY ON
# DEPLOY with GET /v1/admin/debug/client-ip (see DOCUMENTATION.md).
TRUSTED_PROXY_HOPS = max(0, _int("TRUSTED_PROXY_HOPS", "1"))

# A header the platform's edge OVERWRITES with the caller's address (Railway:
# X-Real-IP). When set it replaces X-Forwarded-For. Leave empty anywhere the edge
# does not overwrite it: a client could then choose its own address.
CLIENT_IP_HEADER = os.getenv("CLIENT_IP_HEADER", "").strip()

# Fixed-window request limits (Redis). Each is "N calls per WINDOW seconds".
# login: N per (client IP + email); the IP ceiling covers one IP trying many emails.
LOGIN_RATE_LIMIT = max(1, _int("LOGIN_RATE_LIMIT", "5"))
LOGIN_IP_RATE_LIMIT = max(1, _int("LOGIN_IP_RATE_LIMIT", "20"))
LOGIN_RATE_WINDOW_SECONDS = max(1, _int("LOGIN_RATE_WINDOW_SECONDS", "60"))
# Telegram Mini App login (POST /v1/auth/telegram): the bot's token signs the payload the
# client sends; unset, the endpoint answers 503 instead of guessing. It shares the login
# rate limit, counted per verified Telegram id (and per IP through login_ip_ceiling).
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
# The separate bot that signs people in to the website with a 6-digit code
# (src/api/routers/telegram_login.py). Unset: POST /v1/auth/telegram/start answers 503.
LOGIN_BOT_TOKEN = os.getenv("LOGIN_BOT_TOKEN", "").strip()
# Off: nobody can create an account with an e-mail address, only through Telegram.
EMAIL_SIGNUP = _bool("EMAIL_SIGNUP", False)
# Payments by transfer, approved by hand (src/api/routers/payments.py). The customer pays
# to PAYMENT_CARD or PAYMENT_CLICK_URL; the bot asks the person whose Telegram id is
# ADMIN_TELEGRAM_ID to approve. Checkout stays closed until the id and one of the two are set.
ADMIN_TELEGRAM_ID = _int("ADMIN_TELEGRAM_ID", "0")
PAYMENT_CARD = os.getenv("PAYMENT_CARD", "").strip()
PAYMENT_CLICK_URL = os.getenv("PAYMENT_CLICK_URL", "").strip()
# The public channel new people must join and the daily job posts to (src/channel.py). The
# bot must be its admin. 0: no channel, nobody is asked to join.
CHANNEL_ID = _int("CHANNEL_ID", "0")
MINI_APP_URL = os.getenv("MINI_APP_URL", "").strip()  # the button under /start
# The owner's panel inside the Mini App (src/api/routers/panel.py). It exists only for the
# Telegram account ADMIN_TELEGRAM_ID, which must also type this phone number and password.
ADMIN_PHONE = "".join(c for c in os.getenv("ADMIN_PHONE", "") if c.isdigit())
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
ORDER_RATE_LIMIT = max(
    1, _int("ORDER_RATE_LIMIT", "5")
)  # payment claims per user per day
REGISTER_RATE_LIMIT = max(1, _int("REGISTER_RATE_LIMIT", "3"))
REGISTER_RATE_WINDOW_SECONDS = max(1, _int("REGISTER_RATE_WINDOW_SECONDS", "3600"))
# The web feed (/v1/matches, /v1/leaderboard, picks): per user, or per IP when signed out.
WEB_RATE_LIMIT = max(1, _int("WEB_RATE_LIMIT", "120"))
WEB_RATE_WINDOW_SECONDS = max(1, _int("WEB_RATE_WINDOW_SECONDS", "60"))
# refit: ONE global counter — it protects a shared, CPU-heavy resource.
REFIT_RATE_LIMIT = max(1, _int("REFIT_RATE_LIMIT", "1"))
REFIT_RATE_WINDOW_SECONDS = max(1, _int("REFIT_RATE_WINDOW_SECONDS", "600"))

# Redis: plan cache, daily quota, and the login/register/refit limiters. Startup
# does not fail without it (unlike JWT_SECRET); at request time login, register and
# refit fail closed (503) while the plan cache and daily quota degrade (DB read /
# quota not enforced). The timeouts make "Redis is hung" raise instead of block.
REDIS_URL = os.getenv("REDIS_URL", "").strip() or "redis://localhost:6379/0"
REDIS_SOCKET_TIMEOUT = max(0.1, _float("REDIS_SOCKET_TIMEOUT", "2"))
REDIS_CONNECT_TIMEOUT = max(0.1, _float("REDIS_CONNECT_TIMEOUT", "2"))

# API (never commit real keys — use .env)
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
ODDS_API_BASE_URL = os.getenv(
    "ODDS_API_BASE_URL", "https://api.the-odds-api.com/v4"
).strip()

DEFAULT_SPORTS = [
    s.strip()
    for s in os.getenv(
        "DEFAULT_SPORTS",
        "soccer_epl,soccer_spain_la_liga,soccer_germany_bundesliga",
    ).split(",")
    if s.strip()
] or ["soccer_epl"]

# Tournament auto-detection: when a candidate competition is in season
# (World Cup, Euros, UCL, ...) its matches join the update cycle automatically.
TOURNAMENT_AUTO_DETECT = _bool("TOURNAMENT_AUTO_DETECT", True)
TOURNAMENT_SPORT_KEYS = [
    s.strip()
    for s in os.getenv(
        "TOURNAMENT_SPORT_KEYS",
        "soccer_fifa_world_cup,"
        "soccer_uefa_european_championship,"
        "soccer_uefa_champs_league,"
        "soccer_uefa_europa_league,"
        "soccer_conmebol_copa_america",
    ).split(",")
    if s.strip()
]
SPORTS_CACHE_TTL_HOURS = max(1, _int("SPORTS_CACHE_TTL_HOURS", "12"))

# xG scrape (FBref via soccerdata) is slow and easily rate-limited — opt in.
XG_SYNC_ENABLED = _bool("XG_SYNC_ENABLED", False)

# Reporting / BTTS
BTTS_VALUE_THRESHOLD = _float("BTTS_VALUE_THRESHOLD", "0.05")

SCORES_DAYS_FROM = max(1, min(3, _int("SCORES_DAYS_FROM", "3")))

# Value / staking
EDGE_THRESHOLD = _float("EDGE_THRESHOLD", "0.05")
KELLY_FRACTION = _float("KELLY_FRACTION", "0.25")
# If true, main.py prints only sides with edge > EDGE_THRESHOLD (legacy compact view)
SHOW_ONLY_VALUE_BETS = _bool("SHOW_ONLY_VALUE_BETS", False)
DEFAULT_BANKROLL = _float("DEFAULT_BANKROLL", "1000.0")

# Feature engineering (Poisson λ adjustments)
FORM_WINDOW = max(3, _int("FORM_WINDOW", "10"))
# Off by default: in the walk-forward backtest the form/H2H/rest multipliers scored
# slightly worse than the model without them (reports/backtest_2026-12-14.md).
FEATURES_ENABLED = _bool("FEATURES_ENABLED", False)
FORM_WEIGHT = _float("FORM_WEIGHT", "0.08")
H2H_WEIGHT = _float("H2H_WEIGHT", "0.06")
REST_SHORT_DAYS = _int("REST_SHORT_DAYS", "3")
REST_FATIGUE_FACTOR = _float("REST_FATIGUE_FACTOR", "0.97")
MIDWEEK_FATIGUE_FACTOR = _float("MIDWEEK_FATIGUE_FACTOR", "0.99")
XG_WEIGHT = _float("XG_WEIGHT", "1.05")
INJURY_WEIGHT = _float("INJURY_WEIGHT", "0.95")
XG_WINDOW = _int("XG_WINDOW", "5")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_DIR = Path(os.getenv("LOG_DIR", str(DATA_DIR / "logs")))
LOG_FILE = os.getenv("LOG_FILE", "betting_engine.log").strip()
LOG_MAX_BYTES = _int("LOG_MAX_BYTES", str(2 * 1024 * 1024))
LOG_BACKUP_COUNT = _int("LOG_BACKUP_COUNT", "3")
