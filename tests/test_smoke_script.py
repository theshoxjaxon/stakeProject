"""Layer 3 check: scripts/smoke.py against a real HTTP server.

Serves the real app over a real socket (uvicorn in a thread; DB/Redis swapped
for SQLite/fakeredis by the `client` fixture) and runs the script as a
subprocess — the same way it's run after a deploy.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests
import uvicorn

SMOKE = Path(__file__).resolve().parents[1] / "scripts" / "smoke.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_server(client):  # `client` installs the dependency overrides
    from src.api import app

    port = _free_port()
    # lifespan off: the real one fits the model against Postgres.
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", log_level="error"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn did not start"
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


SMOKE_EMAIL = "smoke-owner@matrix.dev"
SMOKE_PASSWORD = "correct-horse-1"


@pytest.fixture()
def smoke_account(client):
    """The pre-existing account smoke.py logs into (created here, not by the script)."""
    resp = client.post(
        "/v1/auth/register",
        json={
            "org_name": "Smoke Org",
            "email": SMOKE_EMAIL,
            "password": SMOKE_PASSWORD,
        },
    )
    assert resp.status_code == 201


@pytest.fixture()
def smoke_account_max(client, smoke_account, give_plan):
    """The same account on a max plan: the only one that may create API keys."""
    login = client.post(
        "/v1/auth/login", json={"email": SMOKE_EMAIL, "password": SMOKE_PASSWORD}
    )
    give_plan(login.json()["access_token"], "max")


@pytest.fixture()
def seeded_prediction(client):
    """One fixture kicking off in 3h, so /v1/predictions/today is not empty.

    smoke.py fails on an empty feed (it would make the redaction check vacuous),
    so a healthy deployment, in tests as in production, has one.
    """
    from src.models import Match, Prediction

    kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
    with client.test_sessionmaker() as session:
        session.add(
            Match(
                id="smoke-m", date=kickoff, home_team="H", away_team="A",
                status="scheduled",
            )
        )  # fmt: skip
        session.add(
            Prediction(
                match_id="smoke-m", kickoff=kickoff.replace(tzinfo=None),
                league="soccer_epl", home_prob=0.5, draw_prob=0.3, away_prob=0.2,
            )
        )  # fmt: skip
        session.commit()


def _run_smoke(
    base_url: str, origin: str, *, creds: bool = True
) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SMOKE_")}
    if creds:
        env |= {"SMOKE_EMAIL": SMOKE_EMAIL, "SMOKE_PASSWORD": SMOKE_PASSWORD}
    return subprocess.run(
        [sys.executable, str(SMOKE), "--base-url", base_url, "--origin", origin],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_smoke_passes_against_a_healthy_deployment(
    live_server, smoke_account, seeded_prediction
):
    from src.api import DASHBOARD_ORIGINS

    result = _run_smoke(live_server, DASHBOARD_ORIGINS[0])

    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SMOKE OK" in result.stdout
    assert "FAIL" not in result.stdout


def test_smoke_fails_when_the_dashboard_origin_is_not_the_allowed_one(
    live_server, smoke_account, seeded_prediction
):
    """A misconfigured DASHBOARD_ORIGINS is exactly what this script must catch."""
    result = _run_smoke(live_server, "https://not-the-dashboard.example")

    assert result.returncode == 1
    assert "FAIL  CORS allows the dashboard origin exactly" in result.stdout


def test_smoke_fails_when_nothing_is_listening():
    result = _run_smoke(f"http://127.0.0.1:{_free_port()}", "https://app.example")

    assert result.returncode == 1
    assert "FAIL  server reachable" in result.stdout


def test_smoke_never_registers_and_refuses_to_run_without_credentials(live_server):
    result = _run_smoke(live_server, "https://app.example", creds=False)

    assert result.returncode == 2
    assert "SMOKE_EMAIL and SMOKE_PASSWORD must both be set" in result.stderr
    assert result.stdout == ""  # failed before making a single request


def test_smoke_fails_cleanly_when_the_account_does_not_exist(live_server):
    """No account created: login must fail; the script must not fall back to registering.

    "Cleanly" means a summary, not a crash that merely happens to exit 1: the failed
    login's body has no access_token, and that must not surface as a traceback."""
    result = _run_smoke(live_server, "https://app.example")

    assert result.returncode == 1
    assert "FAIL  POST /v1/auth/login -> 200" in result.stdout
    assert "FAIL  response had the expected shape" in result.stdout
    assert "SMOKE FAILED" in result.stdout
    assert "Traceback" not in result.stderr


def test_smoke_on_a_free_account_expects_402_for_api_keys(
    live_server, smoke_account, seeded_prediction
):
    from src.api import DASHBOARD_ORIGINS

    result = _run_smoke(live_server, DASHBOARD_ORIGINS[0])

    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS  POST /v1/org/api-keys -> 402" in result.stdout
    assert "api key has the sk_live_ prefix" not in result.stdout


def test_smoke_on_a_max_account_runs_the_whole_api_key_lifecycle(
    live_server, smoke_account_max, seeded_prediction
):
    from src.api import DASHBOARD_ORIGINS

    result = _run_smoke(live_server, DASHBOARD_ORIGINS[0])

    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS  POST /v1/org/api-keys -> 201" in result.stdout
    assert "PASS  api key has the sk_live_ prefix" in result.stdout
    assert "PASS  raw key is never listed again" in result.stdout


def test_smoke_fails_on_an_empty_predictions_feed(live_server, smoke_account):
    """No fixture today: the redaction check would pass vacuously, so the run fails."""
    result = _run_smoke(live_server, "https://app.example")

    assert result.returncode == 1
    assert (
        "FAIL  predictions/today is an envelope with a non-empty list of objects"
        in result.stdout
    )
    assert "SMOKE FAILED" in result.stdout
    assert "Traceback" not in result.stderr


def _load_smoke():
    spec = importlib.util.spec_from_file_location("smoke_under_test", SMOKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _smoke_in_process(base_url, monkeypatch, wrap):
    """Run smoke.main() in this process with `wrap(real_request)` around every HTTP call,
    so a test can inject a network failure or a malformed body mid-run."""
    from src.api import DASHBOARD_ORIGINS

    real = requests.Session.request
    monkeypatch.setattr(requests.Session, "request", wrap(real))
    monkeypatch.setenv("SMOKE_EMAIL", SMOKE_EMAIL)
    monkeypatch.setenv("SMOKE_PASSWORD", SMOKE_PASSWORD)
    return _load_smoke().main(
        ["--base-url", base_url, "--origin", DASHBOARD_ORIGINS[0]]
    )


def test_smoke_revokes_its_key_and_refresh_token_when_the_run_aborts(
    live_server, smoke_account_max, seeded_prediction, client, monkeypatch, capsys
):
    """The network drops on the revoke call, after the key exists. The run fails — and
    the key and the refresh token it created are revoked anyway."""
    from sqlalchemy import select

    from src.models import ApiKey

    seen = {"refresh": None, "revoke_calls": 0}

    def wrap(real):
        def request(self, method, url, **kw):
            if url.endswith("/revoke"):
                seen["revoke_calls"] += 1
                if seen["revoke_calls"] == 1:
                    raise requests.ConnectionError("network blip")
            resp = real(self, method, url, **kw)
            if url.endswith("/v1/auth/login"):
                seen["refresh"] = resp.json()["refresh_token"]
            return resp

        return request

    code = _smoke_in_process(live_server, monkeypatch, wrap)

    out = capsys.readouterr().out
    assert code == 1 and "SMOKE FAILED" in out
    assert seen["revoke_calls"] == 2  # the run's own attempt, then cleanup's
    with client.test_sessionmaker() as session:
        keys = session.execute(select(ApiKey)).scalars().all()
    assert len(keys) == 1 and keys[0].revoked_at is not None
    # the refresh token was logged out: it can no longer be exchanged
    assert (
        client.post(
            "/v1/auth/refresh", json={"refresh_token": seen["refresh"]}
        ).status_code
        == 401
    )


def test_smoke_fails_when_the_feed_is_not_a_list(
    live_server, smoke_account, seeded_prediction, monkeypatch, capsys
):
    """An error object where the list should be (a dict iterates as its keys)."""

    def wrap(real):
        def request(self, method, url, **kw):
            resp = real(self, method, url, **kw)
            if url.endswith("/v1/predictions/today") and method == "GET":
                if "sk_live_" not in kw.get("headers", {}).get("Authorization", ""):
                    resp._content = b'{"detail": "something went wrong"}'
            return resp

        return request

    code = _smoke_in_process(live_server, monkeypatch, wrap)

    out = capsys.readouterr().out
    assert code == 1
    assert (
        "FAIL  predictions/today is an envelope with a non-empty list of objects" in out
    )
    assert "SMOKE FAILED" in out
