"""CORS: an explicit list of at most 3 exact origins; "*" and bad lists refuse to boot."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.config import (
    DEV_DASHBOARD_ORIGIN,
    MAX_DASHBOARD_ORIGINS,
    parse_dashboard_origins,
)

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = "https://app.example.com"  # set in conftest alongside the dev origin
PREFLIGHT = {
    "Access-Control-Request-Method": "GET",
    "Access-Control-Request-Headers": "authorization",
}


# --- the running app -------------------------------------------------------------------


def test_an_allowed_origin_passes_with_credentials(client):
    for origin in (ALLOWED, DEV_DASHBOARD_ORIGIN):
        resp = client.options(
            "/v1/predictions/today", headers={"Origin": origin, **PREFLIGHT}
        )
        assert resp.headers["access-control-allow-origin"] == origin
        assert resp.headers["access-control-allow-credentials"] == "true"


def test_an_unknown_origin_is_blocked(client):
    resp = client.options(
        "/v1/predictions/today",
        headers={"Origin": "https://evil.example", **PREFLIGHT},
    )
    assert "access-control-allow-origin" not in resp.headers
    simple = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_a_look_alike_of_an_allowed_origin_is_blocked(client):
    for origin in (
        ALLOWED + ".evil.example",
        "http://app.example.com",
        ALLOWED + ":8443",
    ):
        resp = client.options(
            "/v1/predictions/today", headers={"Origin": origin, **PREFLIGHT}
        )
        assert "access-control-allow-origin" not in resp.headers, origin


def test_the_wildcard_is_never_echoed(client):
    resp = client.options(
        "/v1/predictions/today", headers={"Origin": ALLOWED, **PREFLIGHT}
    )
    assert resp.headers["access-control-allow-origin"] != "*"


# --- the parser ------------------------------------------------------------------------


def test_a_list_is_trimmed_and_deduplicated():
    raw = " https://a.example.com , https://b.example.com:8443,https://a.example.com "
    assert parse_dashboard_origins(raw, "production") == [
        "https://a.example.com",
        "https://b.example.com:8443",
    ]


def test_three_origins_are_allowed_four_are_not():
    three = ",".join(f"https://{n}.example.com" for n in "abc")
    assert (
        len(parse_dashboard_origins(three, "production")) == MAX_DASHBOARD_ORIGINS == 3
    )
    with pytest.raises(ValueError, match="maximum is 3"):
        parse_dashboard_origins(three + ",https://d.example.com", "production")


@pytest.mark.parametrize(
    "bad",
    [
        "*",
        "https://*.example.com",
        "https://a.example.com,*",
        "https://a.example.com/",  # trailing slash
        "https://a.example.com/app",  # a path
        "a.example.com",  # no scheme
        "ftp://a.example.com",
        "https://",
        "https://a.example.com,,https://b.example.com",  # empty entry
        "https://a.example.com,",
        "https://a.example.com?x=1",
        "https://user@a.example.com",
    ],
)
def test_anything_but_exact_origins_is_refused(bad):
    with pytest.raises(ValueError):
        parse_dashboard_origins(bad, "development")


def test_unset_gives_the_dev_origin_in_development_only():
    for env in ("development", "dev", "local", "test"):
        assert parse_dashboard_origins(None, env) == [DEV_DASHBOARD_ORIGIN]
        assert parse_dashboard_origins("  ", env) == [DEV_DASHBOARD_ORIGIN]
    for env in ("production", "prod", "staging", ""):
        with pytest.raises(ValueError, match="not set"):
            parse_dashboard_origins(None, env)


def test_a_set_list_is_used_as_is_in_production():
    assert parse_dashboard_origins("https://app.example.com", "production") == [
        "https://app.example.com"
    ]


# --- refusing to boot ------------------------------------------------------------------


def _import_api(**env) -> subprocess.CompletedProcess:
    base = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "JWT_SECRET": "x" * 40}
    return subprocess.run(
        [sys.executable, "-c", "import src.api"],
        cwd=ROOT, capture_output=True, text=True, env={**base, **env},
    )  # fmt: skip


def test_the_wildcard_refuses_to_boot():
    proc = _import_api(DASHBOARD_ORIGINS="*", ENVIRONMENT="development")
    assert proc.returncode != 0
    assert "DASHBOARD_ORIGINS" in proc.stderr and "'*' is never allowed" in proc.stderr


def test_production_without_origins_refuses_to_boot():
    proc = _import_api(ENVIRONMENT="production")
    assert proc.returncode != 0 and "DASHBOARD_ORIGINS is not set" in proc.stderr


def test_too_many_origins_refuse_to_boot():
    four = ",".join(f"https://{n}.example.com" for n in "abcd")
    proc = _import_api(DASHBOARD_ORIGINS=four, ENVIRONMENT="production")
    assert proc.returncode != 0 and "maximum is 3" in proc.stderr


def test_a_valid_list_boots_in_production():
    proc = _import_api(
        DASHBOARD_ORIGINS="https://app.example.com", ENVIRONMENT="production"
    )
    assert proc.returncode == 0, proc.stderr


def test_the_pipeline_does_not_need_dashboard_origins_even_in_production():
    """main.py / settle_cycle import config only; a cron job must not require CORS."""
    proc = subprocess.run(
        [sys.executable, "-c", "import src.config, src.settle_cycle"],
        cwd=ROOT, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "ENVIRONMENT": "production"},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
