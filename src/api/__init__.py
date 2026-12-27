"""FastAPI web server for the EdgeAI sports betting trading terminal."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import or_, select, text
from sqlalchemy.orm import Session

from src.api.deps import (
    Principal,
    current_principal,
    db_engine,
    enforce_daily_rate_limit,
    get_access,
    get_db,
    get_redis,
    refit_limit,
    require_plan,
    require_platform_admin,
)
from src.api import health
from src.api.routers import admin as admin_router
from src.api.routers import auth as auth_router
from src.api.routers import billing as billing_router
from src.api.routers import matches as matches_router
from src.api.routers import me as me_router
from src.api.routers import org as org_router
from src.api.routers import panel as panel_router
from src.api.routers import payments as payments_router
from src.api.routers import stars as stars_router
from src.api.routers import picks as picks_router
from src.api.routers import predictions as predictions_router
from src.api.routers import telegram_login as telegram_login_router
from src.api.serializers import (
    MODEL_VERSION,
    PredictionLocked,
    list_page,
    serialize_prediction,
    serialize_upcoming_match,
)
from src.billing.access import Access
from src import config, predictor
from src.backfill import rebuild_elo_ratings
from src.config import DOCS_ENABLED
from src.match_queries import (
    BetSortField,
    SortDir,
    get_bet_history,
    matches_for_prediction,
)
from src.models import Match
from src.poisson_model import GoalEngine
from src.tournaments import get_active_tournaments

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CORS — an explicit list of at most 3 exact dashboard origins, credentials allowed.
# Never a wildcard: allow_credentials=True with allow_origins=["*"] leaks
# cross-origin credentialed requests to any site (browsers reject the literal
# "*" combination, but there's no reason to rely on that as the only guard).
# A bad or missing (outside development) DASHBOARD_ORIGINS stops the app here,
# at import, instead of serving with the wrong policy.
# ---------------------------------------------------------------------------

DASHBOARD_ORIGINS = config.dashboard_origins()


# ---------------------------------------------------------------------------
# Lifespan — fit GoalEngine exactly once at startup, reuse across all requests.
# If the fit cannot be done (empty DB, a failing optimiser, a database error) the
# server still starts: the engine stays unfitted, /predict returns 503 "model not
# ready", and everything that serves stored predictions keeps working.
# ---------------------------------------------------------------------------


def _fit_in_background(app: FastAPI) -> None:
    # ponytail: fitted once per start, so /predict can trail the daily run until the next
    # deploy or POST /model/refit. Stored predictions come from the daily run itself.
    engine = GoalEngine()
    try:
        with Session(db_engine) as session:
            engine.fit_from_matches(session)
    except Exception:  # noqa: BLE001 — /predict keeps answering from Elo
        logger.error("Dixon-Coles fit FAILED; /predict serves Elo only.", exc_info=True)
        return
    if engine.teams:
        app.state.goal_engine = engine
        logger.info(
            "MODEL_PATH=blend: Dixon-Coles fitted, %d teams.", len(engine.teams)
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Fit the Dixon-Coles GoalEngine at startup: before serving when MODEL_PATH=dc, in the
    background when MODEL_PATH=blend (/predict answers from Elo until it is ready).

    Does NOT create/migrate schema — that's alembic's job, run as an
    explicit deploy step (`alembic upgrade head`) before the app starts.
    Doing it here raced with multiple uvicorn workers, and Base.metadata's
    create_all() doesn't know to CREATE EXTENSION citext first, so it fails
    outright on a fresh DB that hasn't been migrated yet.
    """
    goal_engine = GoalEngine()

    if config.MODEL_PATH == "blend":
        app.state.goal_engine = goal_engine
        threading.Thread(target=_fit_in_background, args=(app,), daemon=True).start()
        yield
        return

    if config.MODEL_PATH == "elo":
        # The Elo model reads team_ratings (rebuilt by main.py / the settle cycle);
        # there is nothing to fit, so a fit failure cannot even happen.
        logger.info("MODEL_PATH=elo: serving the Elo model; Dixon-Coles is not fitted.")
        app.state.goal_engine = goal_engine
        yield
        return

    try:
        with Session(db_engine) as session:
            goal_engine.fit_from_matches(session)
        logger.info(
            "GoalEngine fitted on startup: %d teams loaded.",
            len(goal_engine.teams),
        )
    except RuntimeError as exc:
        # The expected case: no completed matches yet.
        logger.warning(
            "GoalEngine could not be fitted at startup: %s "
            "— /predict will return 503 until data is loaded and /model/refit is called.",
            exc,
        )
    except Exception:  # noqa: BLE001 — a failed fit must never keep the API down
        logger.error(
            "GoalEngine fit FAILED at startup; serving stored predictions only. "
            "/predict returns 503 until /model/refit succeeds.",
            exc_info=True,
        )
        # A fit that died part-way may have left parameters half set: start clean.
        goal_engine = GoalEngine()

    app.state.goal_engine = goal_engine
    yield
    # No explicit teardown: the engine is pooled in src/api/deps.py.


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

# /docs, /redoc and /openapi.json publish the whole API surface: served only for
# a recognised dev ENVIRONMENT (see src/config.py) — every other value hides them.
_docs = (
    {} if DOCS_ENABLED else {"docs_url": None, "redoc_url": None, "openapi_url": None}
)

app = FastAPI(
    title="EdgeAI Trading Terminal API",
    version="1.0.0",
    description=(
        "Backend API for the EdgeAI sports betting trading terminal. "
        "Exposes prediction probabilities, bet history, and system controls."
    ),
    lifespan=lifespan,
    # No /path <-> /path/ redirects: the Location is built from the request scheme,
    # and with --no-proxy-headers behind a TLS-terminating proxy that is "http".
    redirect_slashes=False,
    **_docs,
)

app.add_middleware(health.Counter, app_=app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=DASHBOARD_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(PredictionLocked)
def _prediction_locked(request: Request, exc: PredictionLocked) -> JSONResponse:
    """A direct lookup outside the caller's leagues: 402, same shape as require_plan's."""
    return JSONResponse(
        status_code=402,
        content={
            "detail": {
                "error": "upgrade_required",
                "required_plan": exc.required_plan,
                "needs_league_choice": exc.needs_league_choice,
            }
        },
    )


app.include_router(auth_router.router, prefix="/v1/auth", tags=["Auth"])
app.include_router(telegram_login_router.router, prefix="/v1", tags=["Auth"])
app.include_router(me_router.router, prefix="/v1/me", tags=["Me"])
app.include_router(billing_router.router, prefix="/v1/billing", tags=["Billing"])
app.include_router(panel_router.router, prefix="/v1", tags=["Owner panel"])
app.include_router(payments_router.router, prefix="/v1", tags=["Payments"])
app.include_router(stars_router.router, prefix="/v1", tags=["Payments"])
app.include_router(
    predictions_router.router, prefix="/v1/predictions", tags=["Predictions"]
)
app.include_router(matches_router.router, prefix="/v1/matches", tags=["Web feed"])
app.include_router(picks_router.router, prefix="/v1", tags=["Picks"])
app.include_router(org_router.router, prefix="/v1/org", tags=["Organization"])
app.include_router(admin_router.router, prefix="/v1/admin", tags=["Admin"])

# DB dependency: get_db / db_engine live in src.api.deps (imported above) so
# that module stays the single owner of the pooled engine — deps never
# imports from this package's __init__, only the other way around.

# ---------------------------------------------------------------------------
# Pydantic response / request schemas
# ---------------------------------------------------------------------------


class UpcomingMatchOut(BaseModel):
    id: str
    date: datetime
    home_team: str
    away_team: str
    status: str
    sport_key: str | None
    locked: bool  # the caller's entitlements do not cover this league
    required_plan: str | None

    model_config = ConfigDict(from_attributes=True)


class UpcomingPage(BaseModel):
    items: list[UpcomingMatchOut]
    needs_league_choice: bool
    next_offset: int | None


class PredictRequest(BaseModel):
    home_team: str = Field(..., min_length=1, examples=["Arsenal"])
    away_team: str = Field(..., min_length=1, examples=["Chelsea"])
    kickoff: datetime | None = Field(
        default=None,
        description=(
            "ISO-8601 kickoff time in UTC. "
            "When provided, enables form / H2H / xG / injury feature adjustments."
        ),
        examples=["2026-04-26T15:00:00Z"],
    )


class PredictResponse(BaseModel):
    home_team: str
    away_team: str
    # 1X2 probabilities
    p_home: float
    p_draw: float
    p_away: float
    # Derived markets
    p_over_2_5: float
    p_btts: float
    # De-margined fair odds (1 / probability, capped at 999 for near-zero probs)
    fair_odds_home: float
    fair_odds_draw: float
    fair_odds_away: float
    # Full 6×6 score matrix for custom market construction in the UI
    score_matrix: list[list[float]]
    model_version: str
    features_applied: bool


class RefitResponse(BaseModel):
    teams_fitted: int
    message: str


class TournamentOut(BaseModel):
    key: str
    title: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/healthz", tags=["System"], summary="Liveness probe")
def healthz() -> dict:
    """
    Process-is-alive check. Deliberately checks nothing else: a liveness
    probe that depends on the DB/Redis being reachable causes an orchestrator
    to kill and restart a perfectly healthy process during a downstream
    outage. That's what /readyz is for.
    """
    return {"status": "ok"}


@app.get("/readyz", tags=["System"], summary="Readiness probe (DB + Redis)")
def readyz(
    db: Session = Depends(get_db),
    redis_client=Depends(get_redis),
) -> JSONResponse:
    """
    Checks the DB and Redis are actually reachable. 503 if either is down.

    Goes through the same Depends(get_db) / Depends(get_redis) everything
    else uses — not a raw db_engine.connect() — so it's exercising the
    actual pooled clients the app serves requests with, not a side channel.
    """
    checks: dict[str, str] = {}

    try:
        db.execute(text("SELECT 1"))
        checks["db"] = "ok"
    except Exception:  # noqa: BLE001 — a readiness check must never itself 500
        logger.exception("readyz: database check failed")
        checks["db"] = "error"

    try:
        redis_client.ping()
        checks["redis"] = "ok"
    except Exception as exc:  # noqa: BLE001
        # One line, type only: same shape as the other Redis failure paths in
        # deps.py (the message can carry the Redis host:port; a traceback per
        # probe would flood the log during an outage).
        logger.error("readyz: redis check failed (%s)", type(exc).__name__)
        checks["redis"] = "error"

    all_ok = all(v == "ok" for v in checks.values())
    return JSONResponse(status_code=200 if all_ok else 503, content=checks)


@app.get(
    "/tournaments/active",
    response_model=list[TournamentOut],
    tags=["Matches"],
    summary="Tournaments currently in season",
    dependencies=[Depends(current_principal)],
)
def active_tournaments() -> list[TournamentOut]:
    """
    Candidate tournaments (World Cup, Euros, UCL, Europa League, Copa América)
    that The Odds API currently marks as in season. The frontend can use this
    to render competition tabs; results are cached server-side for
    SPORTS_CACHE_TTL_HOURS.
    """
    return [TournamentOut(**t) for t in get_active_tournaments()]


@app.get(
    "/upcoming",
    response_model=UpcomingPage,
    tags=["Matches"],
    summary="List upcoming fixtures",
)
def upcoming_matches(
    horizon_days: int | None = None,
    principal: Principal = Depends(enforce_daily_rate_limit),
    access: Access = Depends(get_access),
    db: Session = Depends(get_db),
) -> dict:
    """
    All future, non-terminal matches ordered by kick-off time ascending.

    - **horizon_days**: optional upper bound (e.g. `7` = next 7 days only)
    """
    stmt = matches_for_prediction(horizon_days=horizon_days)
    rows: list[Match] = db.execute(stmt).scalars().all()
    items = [
        serialize_upcoming_match(m, access.entitlements, access.user_context)
        for m in rows
    ]
    return list_page(items, access.entitlements, access.user_context)


# The public track-record page reads this endpoint (authenticated, any tier):
# serialize_prediction gives EVERY plan the score, the actual result and whether the
# model was right — locked leagues included — and never was_win/profit without deep
# stats. Stake/edge/fair odds and was_win/profit also need BETTING_FIELDS_ENABLED
# (off by default).
@app.get(
    "/history",
    tags=["History"],
    summary="Prediction history (paginated)",
)
def prediction_history(
    sort_by: str | None = Query(None, include_in_schema=False),
    sort_dir: SortDir = SortDir.DESC,
    settled_only: bool = True,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    principal: Principal = Depends(enforce_daily_rate_limit),
    access: Access = Depends(get_access),
    db: Session = Depends(get_db),
) -> dict:
    """
    Past predictions, newest kickoff first by default.

    - **sort_dir**: `asc` | `desc`, by kickoff then id (so pages never repeat or skip rows)
    - **settled_only**: `false` to include pending/unsettled predictions
    - **limit** / **offset**: page through the result; the response's `next_offset`
      is the offset of the next page, or null on the last one

    Returns {items, needs_league_choice, next_offset}. Rows are gated by
    serialize_prediction exactly like /v1/predictions (locked rows keep the fixture
    only, without the result).
    Always ordered by kickoff: ordering by profit/outcome would leak the
    hidden ordering of fields a free or pro caller isn't allowed to see, so
    `sort_by` is rejected instead of being silently ignored.
    """
    if sort_by is not None:
        raise HTTPException(
            status_code=422,
            detail={"error": "sort_by_not_supported", "sortable_by": "kickoff"},
        )
    stmt = (
        get_bet_history(
            sort_by=BetSortField.DATE, sort_dir=sort_dir, settled_only=settled_only
        )
        .limit(limit + 1)  # one extra row tells us whether another page exists
        .offset(offset)
    )
    rows = db.execute(stmt).scalars().all()
    items = [
        serialize_prediction(p, access.entitlements, access.user_context)
        for p in rows[:limit]
    ]
    next_offset = offset + limit if len(rows) > limit else None
    return list_page(items, access.entitlements, access.user_context, next_offset)


def _require_teams_in_plan(db: Session, access: Access, *teams: str) -> None:
    """402 for a club known only from leagues this plan does not cover, or /predict would
    hand out the forecasts that /v1/matches keeps locked."""
    leagues = access.entitlements["leagues"]
    if not isinstance(leagues, tuple):
        return
    for team in teams:
        played = set(
            db.scalars(
                select(Match.sport_key)
                .where(
                    or_(Match.home_team == team, Match.away_team == team),
                    Match.sport_key.is_not(None),
                )
                .distinct()
            )
        )
        if played and played.isdisjoint(leagues):
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail={"error": "upgrade_required", "required_plan": "max"},
            )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Predictions"],
    summary="Run Dixon-Coles prediction for a fixture",
    dependencies=[Depends(require_plan("pro")), Depends(enforce_daily_rate_limit)],
)
def predict(
    body: PredictRequest,
    request: Request,
    db: Session = Depends(get_db),
    access: Access = Depends(get_access),
) -> PredictResponse:
    """
    Run the configured model (`MODEL_PATH`) for a single fixture and return probabilities.

    **Model behaviour:**
    - `blend` (default): the average of the two below; `elo` alone for a team that
      Dixon-Coles does not know. The stored daily predictions also use shots and
      bookmaker odds, so their numbers differ from this endpoint's.
    - `elo`: Elo ratings → expected goals → independent Poisson, optionally
      rescaled by `MODEL_TEMPERATURE`.
    - `dc`: the fitted Dixon-Coles engine; teams *not* in it fall back to Elo-derived λ.
      With `FEATURES_ENABLED` and a `kickoff`, form, H2H, rest, xG regression and
      injury adjustments are applied on top of the base λ.

    **Response includes:**
    - 1X2 probabilities and fair (de-margined) odds
    - Over 2.5 goals and Both Teams to Score probabilities
    - Full 6×6 score probability matrix for custom market construction
    """
    _require_teams_in_plan(db, access, body.home_team, body.away_team)
    ge: GoalEngine = request.app.state.goal_engine
    if config.MODEL_PATH == "dc" and not ge.teams:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model not ready: the GoalEngine has no fitted parameters (empty "
                "database, or the startup fit failed — see the server log). "
                "Load data, then call POST /model/refit."
            ),
        )

    forecast = predictor.predict(db, body.home_team, body.away_team, body.kickoff, ge)
    matrix, features_applied = forecast.matrix, forecast.features_applied
    p_home, p_draw, p_away = forecast.p_home, forecast.p_draw, forecast.p_away
    p_over_2_5, p_btts = forecast.p_over_2_5, forecast.p_btts

    def _fair_odds(prob: float) -> float:
        """1 / p, capped at 999.0 for near-zero probabilities."""
        return round(1.0 / prob, 4) if prob > 1e-6 else 999.0

    return PredictResponse(
        home_team=body.home_team,
        away_team=body.away_team,
        p_home=round(p_home, 6),
        p_draw=round(p_draw, 6),
        p_away=round(p_away, 6),
        p_over_2_5=round(p_over_2_5, 6),
        p_btts=round(p_btts, 6),
        fair_odds_home=_fair_odds(p_home),
        fair_odds_draw=_fair_odds(p_draw),
        fair_odds_away=_fair_odds(p_away),
        score_matrix=matrix.tolist(),
        # the fixture-less forecast: no shots, no odds
        model_version=(
            "elo-dc-blend-v1" if config.MODEL_PATH == "blend" else MODEL_VERSION
        ),
        features_applied=features_applied,
    )


@app.post(
    "/model/refit",
    response_model=RefitResponse,
    tags=["System"],
    summary="Rebuild the served model from current DB data (Elo ratings, or the Dixon-Coles fit)",
    dependencies=[Depends(require_platform_admin), Depends(refit_limit)],
)
def refit_model(
    request: Request,
    db: Session = Depends(get_db),
) -> RefitResponse:
    """
    Re-fit the Dixon-Coles GoalEngine in-place without restarting the server.

    Call this after a data backfill or score settlement cycle to refresh
    model parameters. The updated engine is immediately live for subsequent
    `/predict` requests.
    """
    if config.MODEL_PATH != "dc":
        try:
            rated = rebuild_elo_ratings(db)
            db.commit()
        except Exception as exc:  # noqa: BLE001 — same degrade pattern as the dc refit
            db.rollback()
            logger.error(
                "Elo rebuild FAILED; keeping the stored ratings.", exc_info=True
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model refit failed (see the server log); the stored ratings are unchanged.",
            ) from exc
        if not rated:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Cannot rebuild Elo ratings: no completed matches in the database.",
            )
        if config.MODEL_PATH == "elo":
            return RefitResponse(
                teams_fitted=rated, message=f"Elo ratings rebuilt for {rated} teams."
            )

    # Fit a fresh Dixon-Coles engine and swap it in only on success, so a failed refit
    # (DB error while saving, a diverging optimiser, ...) leaves the previous
    # engine serving, exactly as a failed startup fit leaves the API up.
    candidate = GoalEngine()
    try:
        candidate.fit_from_matches(db)
    except RuntimeError as exc:  # nothing to fit on: a data problem, not a crash
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (
        Exception
    ) as exc:  # noqa: BLE001 — never lose the working model to a bad refit
        logger.error(
            "GoalEngine refit FAILED; keeping the previous model.", exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model refit failed (see the server log); the previous model is still serving.",
        ) from exc

    request.app.state.goal_engine = candidate
    return RefitResponse(
        teams_fitted=len(candidate.teams),
        message=f"Model re-fitted on {len(candidate.teams)} teams.",
    )
