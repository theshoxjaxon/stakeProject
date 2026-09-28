"""Layer 3 check: scripts/smoke.py against a real HTTP server.

Serves the real app over a real socket (uvicorn in a thread; DB/Redis swapped
for SQLite/fakeredis by the `client` fixture) and runs the script as a
subprocess — the same way it's run after a deploy.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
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


def test_smoke_passes_against_a_healthy_deployment(live_server, smoke_account):
    from src.api import DASHBOARD_ORIGIN

    result = _run_smoke(live_server, DASHBOARD_ORIGIN)

    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SMOKE OK" in result.stdout
    assert "FAIL" not in result.stdout


def test_smoke_fails_when_the_dashboard_origin_is_not_the_allowed_one(
    live_server, smoke_account
):
    """A misconfigured DASHBOARD_ORIGIN is exactly what this script must catch."""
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
    """No account created: login must fail; the script must not fall back to registering."""
    result = _run_smoke(live_server, "https://app.example")

    assert result.returncode == 1
    assert "FAIL  POST /v1/auth/login -> 200" in result.stdout
