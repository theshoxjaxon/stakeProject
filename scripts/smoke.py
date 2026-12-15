#!/usr/bin/env python3
"""Post-deploy smoke test. Run it after every deploy:

    python scripts/smoke.py --base-url https://api.example.com --origin https://app.example.com

Never registers anything. It logs into a PRE-EXISTING account taken from the
environment (an owner or admin of a throwaway org, so the API-key checks can run):

    SMOKE_EMAIL=... SMOKE_PASSWORD=... python scripts/smoke.py --base-url ... --origin ...

The deployment must have at least one prediction kicking off in the next 24h: an
empty /v1/predictions/today FAILS the run (it would make the tier-redaction check
vacuous). Credentials the run creates (API key, refresh token) are always revoked
on the way out, even when a check aborts the run half-way.

Exit codes: 0 all checks passed, 1 a check failed, 2 SMOKE_EMAIL / SMOKE_PASSWORD unset.
"""

from __future__ import annotations

import argparse
import os
import sys

import requests

PRO_ONLY_KEYS = {
    "fair_probabilities",
    "edge_percent",
    "recommended_selection",
    "kelly_stake_percent",
}
EVIL_ORIGIN = "https://evil.example"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument(
        "--origin", required=True, help="the dashboard origin the API must allow"
    )
    args = ap.parse_args(argv)
    email, password = os.environ.get("SMOKE_EMAIL", ""), os.environ.get(
        "SMOKE_PASSWORD", ""
    )
    if not email or not password:
        print(
            "SMOKE_EMAIL and SMOKE_PASSWORD must both be set: an existing account "
            "(owner or admin of a throwaway org). This script never registers accounts.",
            file=sys.stderr,
        )
        return 2
    base, origin = args.base_url.rstrip("/"), args.origin
    http = requests.Session()
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(
            f"{'PASS' if ok else 'FAIL'}  {name}"
            + ("" if ok or not detail else f"  ({detail})")
        )
        if not ok:
            failures.append(name)

    def call(method: str, path: str, expect: int, **kw) -> requests.Response:
        resp = http.request(method, base + path, timeout=15, **kw)
        check(
            f"{method} {path} -> {expect}",
            resp.status_code == expect,
            f"got {resp.status_code}",
        )
        return resp

    def bearer(token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    # Credentials this run creates, tracked so `finally` can revoke them even when
    # a check aborts the run half-way: a leaked sk_live_ key or refresh token would
    # stay valid in the deployed org. Cleared as the normal flow revokes them.
    live: dict[str, str | None] = {"access": None, "refresh": None, "key_id": None}

    def cleanup() -> None:
        """Best-effort revoke/logout. Never raises and never hides the real failure."""
        if live["key_id"] and live["access"]:
            try:
                http.post(
                    f"{base}/v1/org/api-keys/{live['key_id']}/revoke",
                    headers=bearer(live["access"]),
                    timeout=15,
                )
            except requests.RequestException as exc:
                print(
                    f"cleanup: could not revoke API key {live['key_id']}: "
                    f"{type(exc).__name__}",
                    file=sys.stderr,
                )
        if live["refresh"]:
            try:
                http.post(
                    f"{base}/v1/auth/logout",
                    json={"refresh_token": live["refresh"]},
                    timeout=15,
                )
            except requests.RequestException as exc:
                print(
                    f"cleanup: could not log out the refresh token: {type(exc).__name__}",
                    file=sys.stderr,
                )

    try:
        # probes + everything that must refuse an anonymous caller
        call("GET", "/healthz", 200)
        call("GET", "/readyz", 200)
        for method, path in [
            ("GET", "/v1/predictions/today"),
            ("GET", "/upcoming"),
            ("GET", "/history"),
            ("POST", "/model/refit"),
        ]:
            call(method, path, 401)

        # login -> me (one login: the limit is 5/min per IP+email)
        tokens = call(
            "POST", "/v1/auth/login", 200, json={"email": email, "password": password}
        ).json()
        access, refresh = tokens["access_token"], tokens["refresh_token"]
        live["access"], live["refresh"] = access, refresh
        me = call("GET", "/v1/auth/me", 200, headers=bearer(access)).json()
        check("me is the smoke account", me.get("email") == email, str(me))

        # predictions: served; what the plan may see depends on the account's plan
        body = call("GET", "/v1/predictions/today", 200, headers=bearer(access)).json()
        # An empty or malformed body would make every redaction check below pass
        # vacuously, so it is a failure in its own right. The list endpoints return
        # {items, needs_league_choice, next_offset}.
        rows = body.get("items") if isinstance(body, dict) else None
        rows_ok = (
            isinstance(rows, list)
            and bool(rows)
            and all(isinstance(row, dict) for row in rows)
            and "needs_league_choice" in body
            and "next_offset" in body
        )
        check(
            "predictions/today is an envelope with a non-empty list of objects",
            rows_ok,
            f"{type(body).__name__} of {len(body) if hasattr(body, '__len__') else '?'}",
        )
        rows = rows if rows_ok else []
        predict = {"home_team": "A", "away_team": "B"}
        if me.get("plan") == "free":
            check(
                "free tier hides pro-only fields",
                rows_ok and not any(PRO_ONLY_KEYS & set(row) for row in rows),
            )
            call("POST", "/predict", 402, headers=bearer(access), json=predict)
        else:  # paid plan: allowed through (503 = model not fitted yet, still allowed)
            resp = http.post(
                base + "/predict", headers=bearer(access), json=predict, timeout=15
            )
            check(
                "paid plan may call /predict",
                resp.status_code in (200, 503),
                str(resp.status_code),
            )

        # API key lifecycle: shown once, works, revocable — for a plan that may create
        # keys; any other plan must be told to upgrade (402) and the lifecycle is skipped.
        if not (me.get("entitlements") or {}).get("api_keys"):
            call(
                "POST",
                "/v1/org/api-keys",
                402,
                headers=bearer(access),
                json={"scopes": []},
            )
        else:
            made = call(
                "POST",
                "/v1/org/api-keys",
                201,
                headers=bearer(access),
                json={"scopes": []},
            ).json()
            live["key_id"] = made["id"]  # before anything else can raise
            raw_key = made["api_key"]
            check("api key has the sk_live_ prefix", raw_key.startswith("sk_live_"))
            call("GET", "/v1/predictions/today", 200, headers=bearer(raw_key))
            listing = call("GET", "/v1/org/api-keys", 200, headers=bearer(access))
            check("raw key is never listed again", raw_key not in listing.text)
            revoked = call(
                "POST",
                f"/v1/org/api-keys/{made['id']}/revoke",
                204,
                headers=bearer(access),
            )
            if revoked.status_code == 204:
                live["key_id"] = None  # nothing left for cleanup() to do
            call("GET", "/v1/predictions/today", 401, headers=bearer(raw_key))

        # refresh rotation + theft detection
        rotated = call(
            "POST", "/v1/auth/refresh", 200, json={"refresh_token": refresh}
        ).json()
        live["refresh"] = rotated["refresh_token"]
        check("refresh token rotated", rotated["refresh_token"] != refresh)
        call(
            "POST", "/v1/auth/refresh", 401, json={"refresh_token": refresh}
        )  # reuse => revoked chain
        logged_out = call(
            "POST",
            "/v1/auth/logout",
            204,
            json={"refresh_token": rotated["refresh_token"]},
        )
        if logged_out.status_code == 204:
            live["refresh"] = None

        # CORS: the dashboard origin only, credentials allowed, never a wildcard
        preflight = {
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        }
        ok = http.options(
            base + "/v1/predictions/today",
            headers={"Origin": origin, **preflight},
            timeout=15,
        )
        check(
            "CORS allows the dashboard origin exactly",
            ok.headers.get("access-control-allow-origin") == origin,
            str(ok.headers.get("access-control-allow-origin")),
        )
        check(
            "CORS never answers *", ok.headers.get("access-control-allow-origin") != "*"
        )
        check(
            "CORS allows credentials",
            ok.headers.get("access-control-allow-credentials") == "true",
        )
        evil = http.options(
            base + "/v1/predictions/today",
            headers={"Origin": EVIL_ORIGIN, **preflight},
            timeout=15,
        )
        check(
            "CORS refuses a foreign origin (preflight)",
            "access-control-allow-origin" not in evil.headers,
        )
        evil_get = http.get(
            base + "/healthz", headers={"Origin": EVIL_ORIGIN}, timeout=15
        )
        check(
            "CORS refuses a foreign origin (simple request)",
            "access-control-allow-origin" not in evil_get.headers,
        )
    except requests.RequestException as exc:
        check("server reachable", False, f"{type(exc).__name__}: {exc}")
    except (KeyError, TypeError, ValueError) as exc:
        # Almost always a 429/503/error body where a token or id was expected; the
        # call() that got it already printed its FAIL line. Stop with a summary
        # instead of a bare traceback.
        check("response had the expected shape", False, f"{type(exc).__name__}: {exc}")
    finally:
        cleanup()

    print(
        f"\n{'SMOKE FAILED' if failures else 'SMOKE OK'}: {len(failures)} failing check(s)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
