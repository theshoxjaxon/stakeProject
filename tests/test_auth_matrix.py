"""Auth matrix: every route x every caller, exact status codes.

Callers (see conftest.CALLERS). Plan and role are separate axes:
  anonymous     no credential
  free/pro/max  role=member in an org on that plan
  admin         role=admin in a FREE-plan customer org
  operator      role=admin in the platform operator's own org (max)
  key           valid sk_live_ key of a pro-plan org (role is forced to member)
  key_revoked   sk_live_ key whose revoked_at is set
  key_unknown   well-formed sk_live_ string that was never issued
  jwt_expired   a real user's access token, expired an hour ago

Status codes stay distinct: 401 who-are-you, 402 upgrade, 403 not allowed, 429 slow down.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
import redis as redis_lib

REPO = Path(__file__).resolve().parents[1]

ALL = [
    "anonymous", "free", "pro", "max", "admin", "operator",
    "key", "key_revoked", "key_unknown", "jwt_expired",
]  # fmt: skip
BAD_CREDENTIAL = ["key_revoked", "key_unknown", "jwt_expired"]  # authed routes -> 401
MEMBER_ROLE = ["free", "pro", "max", "key"]  # role == member
MANAGERS = ["admin", "operator"]  # may manage their org
DENIED_ANON = ["anonymous", *BAD_CREDENTIAL]

_COVERED: set[tuple[str, str]] = set()


def _rows(method, template, expect, json=None, path=None):
    """expect: {status: [callers]}; must cover every caller exactly once."""
    covered = sorted(c for callers in expect.values() for c in callers)
    assert covered == sorted(ALL), f"{method} {template}: matrix incomplete: {covered}"
    _COVERED.add((method, template))
    for status, callers in expect.items():
        for caller in callers:
            yield pytest.param(
                method, path or template, json, caller, status,
                id=f"{method} {template} as {caller}",
            )  # fmt: skip


def _authed(status):
    """401 for anyone without a valid credential, `status` for everyone else."""
    return {401: DENIED_ANON, status: [c for c in ALL if c not in DENIED_ANON]}


def _feed(status):
    """Signed-out visitors allowed; bad credentials 401; API keys 403."""
    rest = [c for c in ALL if c not in (*BAD_CREDENTIAL, "key")]
    return {401: BAD_CREDENTIAL, 403: ["key"], status: rest}


def _user(status):
    """Signed-in users only: 401 without a valid credential, 403 for API keys."""
    rest = [c for c in ALL if c not in (*DENIED_ANON, "key")]
    return {401: DENIED_ANON, 403: ["key"], status: rest}


_PANEL_USER = f"/v1/panel/users/{uuid.UUID(int=1)}"
_REVOKE = "/v1/org/api-keys/{key_id}/revoke"

MATRIX = [
    # --- probes and docs: public in development (docs are 404 in production, see below)
    *_rows("GET", "/healthz", {200: ALL}),
    *_rows("GET", "/readyz", {200: ALL}),
    *_rows("GET", "/docs", {200: ALL}),
    *_rows("GET", "/redoc", {200: ALL}),
    *_rows("GET", "/openapi.json", {200: ALL}),
    *_rows("GET", "/docs/oauth2-redirect", {200: ALL}),
    # --- legacy routes: authenticated
    *_rows("GET", "/tournaments/active", _authed(200)),
    *_rows("GET", "/upcoming", _authed(200)),
    *_rows("GET", "/history", _authed(200)),
    # /predict is arbitrary-pair inference (no stored row to field-gate) so it is
    # plan-gated: free-plan orgs get 402. Allowed callers reach the model, which is
    # unfitted in tests -> 503; that proves every gate before it passed.
    *_rows(
        "POST", "/predict",
        {401: DENIED_ANON, 402: ["free", "admin"], 503: ["pro", "max", "operator", "key"]},
        json={"home_team": "Arsenal", "away_team": "Chelsea"},
    ),  # fmt: skip
    # /model/refit: platform operator only. A customer's owner/admin is refused.
    # operator passes the gates, then the empty test DB gives 422 (nothing to fit).
    *_rows(
        "POST", "/model/refit",
        {401: DENIED_ANON, 403: ["free", "pro", "max", "admin", "key"], 422: ["operator"]},
    ),  # fmt: skip
    # /v1/admin: platform operator only, same gate as /model/refit.
    *_rows(
        "GET", "/v1/admin/debug/client-ip",
        {401: DENIED_ANON, 403: ["free", "pro", "max", "admin", "key"], 200: ["operator"]},
    ),  # fmt: skip
    # --- /v1/billing: the catalog is public; the subscription is the caller's own org
    *_rows("GET", "/v1/billing/plans", {200: ALL}),
    *_rows("GET", "/v1/billing/subscription", _authed(200)),
    # transfers: signed-in users; closed (503) until configured. The webhook takes only
    # Telegram's own secret header, so every credential of ours is refused.
    *_rows("POST", "/v1/billing/stars", _user(503), json={"price_id": 1}),
    *_rows("GET", "/v1/billing/checkout", _user(200)),
    *_rows(
        "POST", "/v1/billing/orders", _user(503),
        json={"price_id": 1, "method": "card", "payer": "Ali"},
    ),  # fmt: skip
    *_rows("POST", "/v1/telegram/webhook", {403: ALL}, json={}),
    # the owner's panel does not exist for anyone else, on any plan or role
    *_rows("POST", "/v1/me/events", _user(204), json={"kind": "open", "source": "web"}),
    *_rows("GET", "/v1/panel", _user(404)),
    *_rows("POST", "/v1/panel/login", _user(404), json={"phone": "1", "password": "1"}),
    *_rows("GET", "/v1/panel/overview", _user(404)),
    *_rows("GET", "/v1/panel/users", _user(404)),
    *_rows("GET", "/v1/panel/users/{user_id}", _user(404), path=_PANEL_USER),
    *_rows(
        "POST", "/v1/panel/users/{user_id}/grant", _user(404),
        json={"plan": "pro", "days": 30}, path=f"{_PANEL_USER}/grant",
    ),  # fmt: skip
    *_rows("GET", "/v1/panel/health", _user(404)),
    *_rows("POST", "/v1/panel/refit", _user(404)),
    # manual grants: platform operator only; an unknown org is 404 after every gate passed
    *_rows(
        "POST", "/v1/admin/billing/grant",
        {401: DENIED_ANON, 403: ["free", "pro", "max", "admin", "key"], 404: ["operator"]},
        json={"org_id": str(uuid.UUID(int=7)), "plan": "pro", "days": 7, "reason": "matrix"},
    ),  # fmt: skip
    # --- /v1/auth
    *_rows(
        "GET", "/v1/auth/me",
        {401: DENIED_ANON, 403: ["key"], 200: ["free", "pro", "max", "admin", "operator"]},
    ),  # fmt: skip
    # PUT free-league: users only. No test-DB predictions exist, so the league is unknown
    # -> 422, which proves every gate before it passed.
    *_rows(
        "PUT", "/v1/me/free-league",
        {401: DENIED_ANON, 403: ["key"], 422: ["free", "pro", "max", "admin", "operator"]},
        json={"league": "soccer_epl"},
    ),  # fmt: skip
    # public: no credential is read, so even a bad one is ignored -> body validation 422
    *_rows("POST", "/v1/auth/register", {422: ALL}, json={}),
    *_rows("POST", "/v1/auth/login", {422: ALL}, json={}),
    *_rows("POST", "/v1/auth/telegram", {422: ALL}, json={}),  # the signed payload IS the credential
    # website sign-in through the login bot: closed (503) until its token is set
    *_rows("POST", "/v1/auth/telegram/start", {503: ALL}),
    *_rows("POST", "/v1/auth/telegram/status", {422: ALL}, json={}),
    *_rows("POST", "/v1/auth/telegram/verify", {422: ALL}, json={}),
    *_rows("POST", "/v1/telegram/login-webhook", {403: ALL}, json={}),
    *_rows("POST", "/v1/auth/refresh", {422: ALL}, json={}),
    *_rows("POST", "/v1/auth/logout", {422: ALL}, json={}),
    # --- /v1/predictions: any authenticated plan; tiering is by FIELD
    *_rows("GET", "/v1/predictions/today", _authed(200)),
    *_rows("GET", "/v1/predictions/{prediction_id}", _authed(404), path="/v1/predictions/999999"),
    # --- the web feed: readable signed out, but a credential that is sent must be valid;
    # API keys are refused (they use the metered /v1/predictions routes)
    *_rows("GET", "/v1/matches", _feed(200)),
    *_rows(
        "GET", "/v1/matches/day", _feed(200),
        path="/v1/matches/day?start=2026-01-01T00:00:00Z",
    ),
    *_rows("GET", "/v1/matches/history", _feed(200)),
    *_rows("GET", "/v1/matches/leagues", _feed(200)),
    *_rows("GET", "/v1/matches/stats", _feed(200)),
    *_rows("GET", "/v1/matches/{prediction_id}", _feed(404), path="/v1/matches/999999"),
    *_rows(
        "GET", "/v1/matches/{prediction_id}/info", _feed(404),
        path="/v1/matches/999999/info",
    ),  # fmt: skip
    *_rows("GET", "/v1/leaderboard", _feed(200)),
    # picks: signed-in users only
    *_rows("GET", "/v1/me/picks", _user(200)),
    *_rows("GET", "/v1/me/referral", _user(200)),
    *_rows(
        "PUT", "/v1/me/picks/{prediction_id}", _user(404),
        json={"outcome": "H"}, path="/v1/me/picks/999999",
    ),  # fmt: skip
    *_rows("DELETE", "/v1/me/picks/{prediction_id}", _user(204), path="/v1/me/picks/999999"),
    # --- /v1/org: reads for any member, writes owner/admin only
    *_rows("GET", "/v1/org/members", _authed(200)),
    *_rows("GET", "/v1/org/api-keys", _authed(200)),
    *_rows(
        "POST", "/v1/org/members/invite",
        {401: DENIED_ANON, 403: MEMBER_ROLE, 201: MANAGERS},
        json={"email": "invitee@matrix.dev", "role": "member"},
    ),  # fmt: skip
    *_rows(
        "POST", "/v1/org/api-keys",
        # role is checked first (403); then the plan: an admin of a free org is told 402,
        # the operator's org is on max.
        {401: DENIED_ANON, 403: MEMBER_ROLE, 402: ["admin"], 201: ["operator"]},
        json={"scopes": []},
    ),  # fmt: skip
    *_rows(
        "POST", _REVOKE,
        {401: DENIED_ANON, 403: MEMBER_ROLE, 404: MANAGERS},
        path=_REVOKE.format(key_id=uuid.UUID(int=1)),
    ),  # fmt: skip
]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    # /tournaments/active would otherwise call the live Odds API.
    monkeypatch.setattr("src.api.get_active_tournaments", lambda: [])


@pytest.mark.parametrize("method,path,body,caller,expected", MATRIX)
def test_auth_matrix(client, auth_headers, method, path, body, caller, expected):
    resp = client.request(method, path, json=body, headers=auth_headers(caller))
    assert resp.status_code == expected, resp.text


# --- the matrix and the real route table must be the same set -------------------


def _routes(app) -> set[tuple[str, str]]:
    """Every (METHOD, path template) the app serves. This FastAPI wraps
    included routers lazily, so unwrap them; the OpenAPI cross-check below fails
    if the unwrapping ever silently misses routes."""

    def walk(routes, prefix=""):
        for r in routes:
            if hasattr(r, "original_router"):
                yield from walk(
                    r.original_router.routes, prefix + r.include_context.prefix
                )
            else:
                yield prefix + r.path, r

    return {
        (m, path)
        for path, r in walk(app.routes)
        for m in (getattr(r, "methods", None) or ())
        if m not in ("HEAD", "OPTIONS")
    }


def test_every_route_has_an_auth_decision_in_the_matrix(client):
    from src.api import app

    served = _routes(app)
    from_openapi = {
        (m.upper(), p) for p, ms in app.openapi()["paths"].items() for m in ms
    }
    assert (
        from_openapi <= served
    ), f"route walker missed: {sorted(from_openapi - served)}"

    assert (
        served - _COVERED == set()
    ), f"routes with no auth decision in MATRIX: {sorted(served - _COVERED)}"
    assert (
        _COVERED - served == set()
    ), f"MATRIX rows for routes that no longer exist: {sorted(_COVERED - served)}"


def _run_python(code: str, **env) -> str:
    """Run `code` in a fresh interpreter. env value None = make sure it is UNSET.

    load_dotenv is stubbed first: otherwise a developer's real .env could supply
    a value for a variable the test deliberately left unset.
    """
    child_env = {**os.environ, **{k: v for k, v in env.items() if v is not None}}
    for name, value in env.items():
        if value is None:
            child_env.pop(name, None)
    result = subprocess.run(
        [
            sys.executable, "-W", "ignore", "-c",
            "import dotenv; dotenv.load_dotenv = lambda *a, **k: False; " + code,
        ],  # fmt: skip
        cwd=REPO,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_docs_are_404_in_production_but_the_rest_still_serves():
    out = _run_python(
        "from fastapi.testclient import TestClient; from src.api import app; c = TestClient(app);"
        "print([c.get(p).status_code for p in "
        "('/docs', '/redoc', '/openapi.json', '/docs/oauth2-redirect', '/healthz')])",
        ENVIRONMENT="production",
    )
    assert out == "[404, 404, 404, 404, 200]"


_DOCS_PROBE = (
    "from fastapi.testclient import TestClient; from src.api import app; c = TestClient(app);"
    "print([c.get(p).status_code for p in ('/docs', '/redoc', '/openapi.json')])"
)


@pytest.mark.parametrize("environment", [None, "prod"], ids=["unset", "prod"])
def test_docs_are_hidden_when_environment_is_unset_or_not_a_dev_value(environment):
    """The default is production: a forgotten or mistyped variable must not expose /docs."""
    assert _run_python(_DOCS_PROBE, ENVIRONMENT=environment) == "[404, 404, 404]"


def test_docs_are_served_in_development():
    assert _run_python(_DOCS_PROBE, ENVIRONMENT="development") == "[200, 200, 200]"


@pytest.mark.parametrize(
    "environment,docs",
    [
        (None, False), ("", False), ("prod", False), ("production", False),
        ("live", False), ("staging", False), ("production-eu", False),
        ("development", True), ("dev", True), ("local", True), ("test", True),
        (" DEV ", True),  # trimmed and case-insensitive
    ],
)  # fmt: skip
def test_only_the_allowlisted_environments_enable_docs(environment, docs):
    out = _run_python(
        "import src.config as c; print(c.DOCS_ENABLED)", ENVIRONMENT=environment
    )
    assert out == str(docs)


def test_rate_limits_are_env_configurable():
    out = _run_python(
        "import src.config as c; print(c.LOGIN_RATE_LIMIT, c.LOGIN_IP_RATE_LIMIT, "
        "c.LOGIN_RATE_WINDOW_SECONDS, c.REGISTER_RATE_LIMIT, c.REGISTER_RATE_WINDOW_SECONDS, "
        "c.REFIT_RATE_LIMIT, c.REFIT_RATE_WINDOW_SECONDS)",
        LOGIN_RATE_LIMIT="7", LOGIN_IP_RATE_LIMIT="33", LOGIN_RATE_WINDOW_SECONDS="11",
        REGISTER_RATE_LIMIT="2", REGISTER_RATE_WINDOW_SECONDS="99",
        REFIT_RATE_LIMIT="4", REFIT_RATE_WINDOW_SECONDS="55",
    )  # fmt: skip
    assert out == "7 33 11 2 99 4 55"


# --- privilege escalation and error hygiene ----------------------------------------


def _invite(client, headers, role):
    return client.post(
        "/v1/org/members/invite",
        json={"email": "boss@matrix.dev", "role": role},
        headers=headers,
    )


def test_admin_cannot_invite_an_owner(client, auth_headers):
    assert _invite(client, auth_headers("admin"), "owner").status_code == 403


def test_owner_can_invite_an_owner(client, auth_headers):
    assert _invite(client, auth_headers("owner"), "owner").status_code == 201


def test_invite_rejects_unknown_role(client, auth_headers):
    assert _invite(client, auth_headers("owner"), "superuser").status_code == 422


class _RedisDown:
    def pipeline(self, *a, **kw):
        raise redis_lib.ConnectionError("connect to 10.0.4.17:6379 refused")

    def ping(self):
        raise redis_lib.ConnectionError("connect to 10.0.4.17:6379 refused")

    def get(self, *a, **kw):
        raise redis_lib.ConnectionError("connect to 10.0.4.17:6379 refused")

    def set(self, *a, **kw):
        raise redis_lib.ConnectionError("connect to 10.0.4.17:6379 refused")


def test_readyz_does_not_leak_exception_text(client):
    from src.api import app
    from src.api.deps import get_redis

    app.dependency_overrides[get_redis] = lambda: _RedisDown()
    resp = client.get("/readyz")

    assert resp.status_code == 503
    assert resp.json() == {"db": "ok", "redis": "error"}
    assert "10.0.4.17" not in resp.text


def test_readyz_redis_failure_logs_one_line_with_the_exception_type_only(
    client, caplog
):
    from src.api import app
    from src.api.deps import get_redis

    app.dependency_overrides[get_redis] = lambda: _RedisDown()
    with caplog.at_level(logging.ERROR):
        resp = client.get("/readyz")

    assert resp.status_code == 503
    records = [r for r in caplog.records if "readyz" in r.getMessage()]
    assert len(records) == 1
    (record,) = records
    assert record.levelno == logging.ERROR
    assert "ConnectionError" in record.getMessage()
    assert record.exc_info is None  # no traceback
    assert "10.0.4.17" not in caplog.text  # the message of the exception stays out


# --- rate limits: login, register, refit ---------------------------------------------

EMAIL = "victim@matrix.dev"


def _login(client, email=EMAIL):
    return client.post(
        "/v1/auth/login", json={"email": email, "password": "wrong-password"}
    )


def _register(client, n):
    return client.post(
        "/v1/auth/register",
        json={
            "org_name": "Acme",
            "email": f"user{n}@matrix.dev",
            "password": "correct-horse-1",
        },
    )


def _assert_blocked(resp, window):
    assert resp.status_code == 429
    assert 1 <= int(resp.headers["Retry-After"]) <= window
    assert resp.json()["detail"] == {"error": "too_many_requests"}


def test_login_is_limited_per_ip_and_email(client):
    codes = [_login(client).status_code for _ in range(5)]
    assert codes == [401] * 5

    _assert_blocked(_login(client), 60)
    # A different email from the same IP is a different (ip, email) key: not blocked.
    assert _login(client, "someone-else@matrix.dev").status_code == 401


def test_login_per_ip_ceiling_stops_one_ip_trying_many_emails(client):
    codes = [_login(client, f"target{i}@matrix.dev").status_code for i in range(20)]
    assert (
        codes == [401] * 20
    )  # every (ip, email) key is fresh; the IP ceiling isn't hit yet

    _assert_blocked(_login(client, "target-21@matrix.dev"), 60)


def test_register_is_limited_per_ip(client):
    assert [_register(client, i).status_code for i in range(3)] == [201] * 3

    _assert_blocked(_register(client, 4), 3600)


def test_refit_is_limited_by_one_global_counter(client, auth_headers):
    op = auth_headers("operator")
    assert (
        client.post("/model/refit", headers=op).status_code == 422
    )  # gates passed; DB empty

    _assert_blocked(client.post("/model/refit", headers=op), 600)


def test_callers_who_fail_auth_do_not_consume_the_refit_slot(client, auth_headers):
    for headers in (
        {},
        auth_headers("admin"),
        auth_headers("pro"),
        auth_headers("key"),
        auth_headers("jwt_expired"),
    ):
        for _ in range(3):
            assert client.post("/model/refit", headers=headers).status_code in (
                401,
                403,
            )

    assert (
        client.post("/model/refit", headers=auth_headers("operator")).status_code == 422
    )


@pytest.fixture()
def one_second_windows(monkeypatch):
    for name in ("LOGIN", "REGISTER", "REFIT"):
        monkeypatch.setattr(f"src.config.{name}_RATE_LIMIT", 1)
        monkeypatch.setattr(f"src.config.{name}_RATE_WINDOW_SECONDS", 1)


def test_login_limit_resets_after_the_window(client, one_second_windows):
    assert _login(client).status_code == 401
    assert _login(client).status_code == 429
    time.sleep(1.1)
    assert _login(client).status_code == 401


def test_register_limit_resets_after_the_window(client, one_second_windows):
    assert _register(client, 1).status_code == 201
    assert _register(client, 2).status_code == 429
    time.sleep(1.1)
    assert _register(client, 3).status_code == 201


def test_refit_limit_resets_after_the_window(client, auth_headers, one_second_windows):
    op = auth_headers("operator")
    assert client.post("/model/refit", headers=op).status_code == 422
    assert client.post("/model/refit", headers=op).status_code == 429
    time.sleep(1.1)
    assert client.post("/model/refit", headers=op).status_code == 422


def test_auth_routes_fail_closed_when_redis_is_down(client, auth_headers, caplog):
    from src.api import app
    from src.api.deps import get_redis

    op = auth_headers("operator")  # mint before Redis "goes down"
    app.dependency_overrides[get_redis] = lambda: _RedisDown()

    with caplog.at_level(logging.WARNING, logger="src.api.deps"):
        responses = [
            _login(client),
            _register(client, 1),
            client.post("/model/refit", headers=op),
        ]

    for resp in responses:
        assert (
            resp.status_code == 503
        )  # not 200/401/500: no request slips past unlimited
        assert int(resp.headers["Retry-After"]) >= 1
        assert "10.0.4.17" not in resp.text
    logged = caplog.text
    assert "failing closed" in logged
    assert "ConnectionError" in logged  # the cause is diagnosable...
    assert "10.0.4.17" not in logged  # ...without echoing the server's message
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    # logs name the scope only: never the email, password or body
    assert (
        EMAIL not in logged
        and "wrong-password" not in logged
        and "correct-horse" not in logged
    )


# --- Redis outage: the daily quota fails open, the plan falls back to the DB ---------


class _FakeEngine:
    """Looks fitted, so /predict can answer 200 instead of 503 'no fitted parameters'."""

    teams = {"Arsenal": object()}

    def predict_match(self, *args, **kwargs):
        import numpy as np

        return np.full((6, 6), 1 / 36), 0.4, 0.3, 0.3, 0.5, 0.5


_PREDICT_BODY = {"home_team": "Arsenal", "away_team": "Chelsea"}


def test_daily_quota_fails_open_when_redis_is_down(client, auth_headers, caplog):
    from src.api import app
    from src.api.deps import get_redis

    headers = auth_headers("pro")  # minted before Redis "goes down"
    app.state.goal_engine = _FakeEngine()
    app.dependency_overrides[get_redis] = lambda: _RedisDown()

    with caplog.at_level(logging.WARNING, logger="src.api.deps"):
        upcoming = client.get("/upcoming", headers=headers)
        history = client.get("/history", headers=headers)
        predict = client.post("/predict", json=_PREDICT_BODY, headers=headers)

    assert [upcoming.status_code, history.status_code, predict.status_code] == [200] * 3
    assert "X-RateLimit-Limit" not in upcoming.headers  # nothing was metered
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 3  # one per request, at error level
    assert "allowing the request unmetered" in caplog.text
    assert "ConnectionError" in caplog.text
    assert "10.0.4.17" not in caplog.text


def test_plan_lookup_falls_back_to_the_db_when_redis_is_down(
    client, auth_headers, caplog
):
    from src.api import app
    from src.api.deps import get_redis

    pro, free = auth_headers("pro"), auth_headers("free")
    app.dependency_overrides[get_redis] = lambda: _RedisDown()

    with caplog.at_level(logging.WARNING, logger="src.api.deps"):
        me = client.get("/v1/auth/me", headers=pro)  # plan lookup only, no quota
        refused = client.post("/predict", json=_PREDICT_BODY, headers=free)

    assert me.status_code == 200 and me.json()["plan"] == "pro"
    # The DB says free: an outage neither upgrades the caller nor 500s the route.
    assert refused.status_code == 402
    assert "plan cache read failed (ConnectionError)" in caplog.text
    assert "plan cache write failed (ConnectionError)" in caplog.text
    assert "10.0.4.17" not in caplog.text


def test_redis_client_has_socket_timeouts():
    """Without them a hung Redis blocks forever and no failure policy ever runs."""
    from src import config
    from src.api.deps import _redis_client

    kwargs = _redis_client.connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == config.REDIS_SOCKET_TIMEOUT > 0
    assert kwargs["socket_connect_timeout"] == config.REDIS_CONNECT_TIMEOUT > 0


def test_redis_timeouts_are_env_configurable():
    out = _run_python(
        "import src.config as c; print(c.REDIS_SOCKET_TIMEOUT, c.REDIS_CONNECT_TIMEOUT)",
        REDIS_SOCKET_TIMEOUT="0.5", REDIS_CONNECT_TIMEOUT="3",
    )  # fmt: skip
    assert out == "0.5 3.0"


# --- client IP: behind a proxy, only the entry our own proxy appended is trusted -------

_PEER = "10.0.0.9"


def _request(forwarded_for=None, peer=_PEER):
    from starlette.requests import Request

    headers = (
        [(b"x-forwarded-for", forwarded_for.encode())]
        if forwarded_for is not None
        else []
    )
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


@pytest.mark.parametrize(
    "forwarded_for,hops,expected",
    [
        ("203.0.113.7", 1, "203.0.113.7"),
        ("6.6.6.6, 203.0.113.7", 1, "203.0.113.7"),  # forged leftmost is never read
        ("6.6.6.6, 203.0.113.7, 198.51.100.1", 2, "203.0.113.7"),
        (" 6.6.6.6 ,  203.0.113.7 ", 1, "203.0.113.7"),  # whitespace
        ("6.6.6.6", 2, _PEER),  # fewer entries than hops: not via our chain -> peer
        (None, 1, _PEER),  # no header
        ("", 1, _PEER),
        ("6.6.6.6, 203.0.113.7", 0, _PEER),  # 0 hops: header ignored entirely
    ],
)  # fmt: skip
def test_client_ip_is_the_entry_n_hops_from_the_right(
    monkeypatch, forwarded_for, hops, expected
):
    from src.api.deps import client_ip

    monkeypatch.setattr("src.config.TRUSTED_PROXY_HOPS", hops)
    assert client_ip(_request(forwarded_for)) == expected


def test_client_ip_is_bounded_because_it_becomes_part_of_a_redis_key(monkeypatch):
    from src.api.deps import client_ip

    monkeypatch.setattr("src.config.TRUSTED_PROXY_HOPS", 1)
    assert len(client_ip(_request("x" * 500))) == 64


def test_a_configured_client_ip_header_replaces_forwarded_for(client, monkeypatch):
    """Railway: X-Real-IP is set by the edge; X-Forwarded-For must not matter."""
    monkeypatch.setattr("src.config.CLIENT_IP_HEADER", "X-Real-IP")

    def login(real_ip, forwarded_for):
        return client.post(
            "/v1/auth/login",
            json={"email": EMAIL, "password": "wrong-password"},
            headers={"X-Real-IP": real_ip, "X-Forwarded-For": forwarded_for},
        ).status_code

    codes = [login("203.0.113.7", f"198.51.100.{i}") for i in range(6)]
    assert codes == [401] * 5 + [429]
    assert login("203.0.113.8", "198.51.100.0") == 401


def _login_via(client, forwarded_for):
    return client.post(
        "/v1/auth/login",
        json={"email": EMAIL, "password": "wrong-password"},
        headers={"X-Forwarded-For": forwarded_for},
    )


def test_different_client_ips_get_separate_login_buckets(client):
    assert [_login_via(client, "203.0.113.7").status_code for _ in range(5)] == [
        401
    ] * 5
    _assert_blocked(_login_via(client, "203.0.113.7"), 60)
    # Another client behind the same proxy has its own bucket.
    assert _login_via(client, "203.0.113.8").status_code == 401


def test_a_spoofed_leftmost_forwarded_for_does_not_change_the_bucket(client):
    """The attacker rotates the forgeable left side; our proxy's entry stays constant."""
    codes = [
        _login_via(client, f"198.51.100.{i}, 203.0.113.7").status_code for i in range(6)
    ]

    assert codes == [401] * 5 + [429]


def test_debug_client_ip_reports_hops_and_the_chosen_address_only(client, auth_headers):
    headers = {
        **auth_headers("operator"),
        "X-Forwarded-For": "1.2.3.4, 9.9.9.9",
        "X-Internal-Secret": "must-not-be-echoed",
    }

    resp = client.get("/v1/admin/debug/client-ip", headers=headers)

    assert resp.status_code == 200
    assert resp.json() == {
        "x_forwarded_for_hops": 2,
        "trusted_proxy_hops": 1,
        "client_ip": "9.9.9.9",
    }
    assert "must-not-be-echoed" not in resp.text


# --- trailing slashes: 404, never a redirect to a possibly-http Location -----------------


@pytest.mark.parametrize("path", ["/history/", "/upcoming/", "/v1/predictions/today/"])
def test_trailing_slash_is_404_not_a_redirect(client, auth_headers, path):
    resp = client.get(path, headers=auth_headers("free"), follow_redirects=False)

    assert resp.status_code == 404
    assert "location" not in resp.headers


# --- platform admin: the operator org comparison itself ----------------------------------


def _refit(client, headers):
    return client.post("/model/refit", headers=headers)


def _operator_org_token(client, auth_headers, role, *, uppercase_claim=False):
    """A token for a NEW user in the operator org (which `auth_headers("operator")` creates
    and points PLATFORM_ADMIN_ORG_ID at)."""
    from src.api import deps
    from src.core.security import create_access_token
    from src.models import User

    auth_headers("operator")
    org_id = deps.PLATFORM_ADMIN_ORG_ID
    with client.test_sessionmaker() as session:
        user = User(
            id=uuid.uuid4(), org_id=uuid.UUID(org_id), email=f"{role}@operator.dev",
            password_hash="not-a-real-hash", role=role,
        )  # fmt: skip
        session.add(user)
        session.commit()
        user_id = str(user.id)
    claim = org_id.upper() if uppercase_claim else org_id
    token = create_access_token(sub=user_id, org=claim, role=role)
    return {"Authorization": f"Bearer {token}"}


def test_with_the_operator_org_set_admins_and_owners_of_other_orgs_are_refused(
    client, auth_headers
):
    """The org comparison, not just 'env is empty': deleting `!= PLATFORM_ADMIN_ORG_ID`
    in require_platform_admin must fail this."""
    from src.api import deps

    operator = auth_headers("operator")
    assert deps.PLATFORM_ADMIN_ORG_ID  # the operator org is configured

    for caller in ("admin", "owner"):
        resp = _refit(client, auth_headers(caller))
        assert resp.status_code == 403, caller
        assert resp.json()["detail"] == {"error": "platform_admin_only"}, caller

    assert _refit(client, operator).status_code == 422  # the real operator still passes


def test_a_member_of_the_operator_org_is_refused_by_the_role_gate(client, auth_headers):
    member = _operator_org_token(client, auth_headers, "member")

    resp = _refit(client, member)

    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == "forbidden"


def test_an_owner_of_the_operator_org_passes(client, auth_headers):
    owner = _operator_org_token(client, auth_headers, "owner")

    assert _refit(client, owner).status_code == 422  # gates passed; empty DB


def test_the_org_claim_is_compared_case_insensitively(client, auth_headers):
    admin = _operator_org_token(client, auth_headers, "admin", uppercase_claim=True)

    assert _refit(client, admin).status_code == 422  # not 403


def test_platform_admin_org_env_is_normalised_to_lowercase():
    out = _run_python(
        "import src.config as c; print(c.PLATFORM_ADMIN_ORG_ID)",
        PLATFORM_ADMIN_ORG_ID="  ABCDEF12-0000-4000-8000-ABCDEF123456 ",
    )
    assert out == "abcdef12-0000-4000-8000-abcdef123456"


# --- login limiter: one bucket per person, however they capitalise their email -----------


def test_login_limit_is_shared_across_email_case_variants(client):
    """users.email is CITEXT in production, so these are ONE account. Removing the
    `.lower()` in the login limiter key would give each spelling its own 5 tries."""
    variants = [
        "Victim@matrix.dev", "vICTIM@matrix.dev", "VICTIM@matrix.dev",
        "victim@matrix.dev", "ViCtIm@matrix.dev",
    ]  # fmt: skip

    assert [_login(client, v).status_code for v in variants] == [401] * 5
    _assert_blocked(_login(client, "viCTim@matrix.dev"), 60)


@pytest.fixture(autouse=True)
def _dixon_coles_path(monkeypatch):
    """These tests are about the Dixon-Coles challenger (MODEL_PATH=dc)."""
    monkeypatch.setattr("src.config.MODEL_PATH", "dc")
