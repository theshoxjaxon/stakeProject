"""POST /v1/auth/telegram: Mini App initData signed with the bot token.

The payload is built here the way Telegram builds it, from a made-up bot token, so the
signature path is exercised for real (no mocking of the HMAC).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from urllib.parse import urlencode

import pytest

from src import config
from src.core.telegram import (
    MAX_AGE_SECONDS,
    MAX_FUTURE_SKEW_SECONDS,
    TelegramAuthError,
    TelegramAuthExpired,
    validate_init_data,
)

BOT_TOKEN = "123456:TEST-not-a-real-token"


def signed(
    fields: dict, token: str = BOT_TOKEN, *, auth_date: float | None = None
) -> str:
    """initData the way Telegram builds it: sorted fields, HMAC keyed by the bot token."""
    fields = {"auth_date": str(int(auth_date or time.time())), **fields}
    check = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    digest = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode({**fields, "hash": digest})


def user_json(tg_id=777, first_name="Dana", language_code="uz", **extra) -> str:
    return json.dumps(
        {"id": tg_id, "first_name": first_name, "language_code": language_code, **extra}
    )


def init_data(tg_id=777, **kwargs) -> str:
    return signed({"user": user_json(tg_id), "query_id": "AAH-test"}, **kwargs)


@pytest.fixture()
def telegram(client, monkeypatch):
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", BOT_TOKEN)

    def post(data: str):
        return client.post("/v1/auth/telegram", json={"init_data": data})

    return post


# --- the validator ---------------------------------------------------------------------


def test_a_valid_payload_gives_only_id_first_name_and_language():
    raw = signed(
        {"user": user_json(username="dana_x", last_name="Secret", photo_url="http://p")}
    )
    user = validate_init_data(raw, BOT_TOKEN, time.time())
    assert (user.id, user.first_name, user.language_code) == (777, "Dana", "uz")
    assert set(vars(user)) == {"id", "first_name", "language_code"}


def test_a_signature_computed_independently_verifies():
    """Pinned vector made with `openssl dgst -hmac` (secret = HMAC("WebAppData", token)),
    not with this module, so a wrong key derivation cannot hide behind the test helper.
    """
    check = {
        "auth_date": "1700000000",
        "query_id": "AAH-test",
        "user": '{"id":777,"first_name":"Dana","language_code":"uz"}',
    }
    digest = "979a076dd9c6752e9f86c954ad36d9fec2610f25575a174f90a971c6d3dab1a1"
    raw = urlencode({**check, "hash": digest})
    assert validate_init_data(raw, BOT_TOKEN, 1_700_000_000 + 60).id == 777
    with pytest.raises(TelegramAuthError, match="signature"):
        validate_init_data(raw, BOT_TOKEN[:-1], 1_700_000_000 + 60)


def test_a_payload_signed_with_another_token_is_rejected():
    raw = init_data(token="999:other-bot")
    with pytest.raises(TelegramAuthError, match="signature"):
        validate_init_data(raw, BOT_TOKEN, time.time())


def test_changing_any_signed_field_breaks_the_signature():
    raw = init_data(tg_id=777)
    forged = raw.replace("%22id%22%3A+777", "%22id%22%3A+1")
    assert forged != raw
    with pytest.raises(TelegramAuthError, match="signature"):
        validate_init_data(forged, BOT_TOKEN, time.time())


def test_a_missing_or_wrong_hash_is_rejected():
    raw = init_data()
    no_hash = "&".join(p for p in raw.split("&") if not p.startswith("hash="))
    for bad in (no_hash, no_hash + "&hash=", no_hash + "&hash=" + "0" * 64):
        with pytest.raises(TelegramAuthError):
            validate_init_data(bad, BOT_TOKEN, time.time())


def test_auth_date_boundaries():
    now = 2_000_000_000
    ok_old = signed({"user": user_json()}, auth_date=now - MAX_AGE_SECONDS)
    assert validate_init_data(ok_old, BOT_TOKEN, now).id == 777
    too_old = signed({"user": user_json()}, auth_date=now - MAX_AGE_SECONDS - 1)
    with pytest.raises(TelegramAuthExpired):
        validate_init_data(too_old, BOT_TOKEN, now)

    ok_future = signed({"user": user_json()}, auth_date=now + MAX_FUTURE_SKEW_SECONDS)
    assert validate_init_data(ok_future, BOT_TOKEN, now).id == 777
    too_new = signed({"user": user_json()}, auth_date=now + MAX_FUTURE_SKEW_SECONDS + 1)
    with pytest.raises(TelegramAuthError) as exc:
        validate_init_data(too_new, BOT_TOKEN, now)
    assert not isinstance(exc.value, TelegramAuthExpired)


@pytest.mark.parametrize(
    "fields",
    [
        {},  # no user
        {"user": "not json"},
        {"user": "[]"},
        {"user": json.dumps({"first_name": "x"})},  # no id
        {"user": json.dumps({"id": "777"})},  # id must be an integer
        {"user": json.dumps({"id": True})},
        {"user": json.dumps({"id": 0})},
        {"user": json.dumps({"id": -5})},
    ],
)
def test_a_signed_payload_without_a_usable_user_is_rejected(fields):
    with pytest.raises(TelegramAuthError):
        validate_init_data(signed(fields), BOT_TOKEN, time.time())


@pytest.mark.parametrize("raw", ["", "garbage", "a=1&a=2", "x" * 5000])
def test_malformed_or_oversized_input_is_rejected(raw):
    with pytest.raises(TelegramAuthError):
        validate_init_data(raw, BOT_TOKEN, time.time())


def test_a_duplicated_field_is_rejected_even_if_one_copy_is_signed():
    raw = init_data() + "&" + "user=" + "%7B%22id%22%3A1%7D"
    with pytest.raises(TelegramAuthError, match="duplicate"):
        validate_init_data(raw, BOT_TOKEN, time.time())


def test_overlong_names_are_truncated():
    raw = signed({"user": user_json(first_name="N" * 500, language_code="l" * 99)})
    user = validate_init_data(raw, BOT_TOKEN, time.time())
    assert len(user.first_name) == 64 and len(user.language_code) == 16


# --- the endpoint ----------------------------------------------------------------------


def test_the_first_login_creates_a_user_and_a_free_personal_org(client, telegram):
    from src.models import Identity, Organization, User

    resp = telegram(init_data())

    assert resp.status_code == 200
    pair = resp.json()
    assert pair["token_type"] == "bearer" and pair["refresh_token"]
    me = client.get(
        "/v1/auth/me", headers={"Authorization": f"Bearer {pair['access_token']}"}
    ).json()
    assert me["email"] is None and me["role"] == "owner" and me["plan"] == "free"
    assert me["needs_league_choice"] is False

    with client.test_sessionmaker() as session:
        user = session.get(User, uuid.UUID(me["user_id"]))
        assert user.email is None and user.password_hash is None
        assert session.get(Organization, user.org_id).name == "Dana"
        (identity,) = session.query(Identity).all()
        assert (identity.provider, identity.provider_subject) == ("telegram", "777")
        assert (identity.first_name, identity.language_code) == ("Dana", "uz")


def test_the_second_login_reuses_the_same_user_and_org(client, telegram):
    from src.models import Identity, Organization, User

    first = telegram(init_data()).json()
    second = telegram(init_data()).json()

    me = lambda pair: client.get(  # noqa: E731
        "/v1/auth/me", headers={"Authorization": f"Bearer {pair['access_token']}"}
    ).json()
    assert me(first)["user_id"] == me(second)["user_id"]
    assert me(first)["org_id"] == me(second)["org_id"]
    with client.test_sessionmaker() as session:
        assert session.query(User).count() == 1
        assert session.query(Organization).count() == 1
        assert session.query(Identity).count() == 1


def test_different_telegram_ids_get_separate_users_and_orgs(client, telegram):
    a = telegram(init_data(tg_id=1)).json()
    b = telegram(init_data(tg_id=2)).json()
    headers = lambda p: {"Authorization": f"Bearer {p['access_token']}"}  # noqa: E731
    me_a = client.get("/v1/auth/me", headers=headers(a)).json()
    me_b = client.get("/v1/auth/me", headers=headers(b)).json()
    assert me_a["user_id"] != me_b["user_id"] and me_a["org_id"] != me_b["org_id"]


def test_the_name_and_language_are_refreshed_on_a_later_login(client, telegram):
    from src.models import Identity

    telegram(init_data())
    renamed = signed({"user": user_json(first_name="Dani", language_code="en")})
    assert telegram(renamed).status_code == 200
    with client.test_sessionmaker() as session:
        (identity,) = session.query(Identity).all()
        assert (identity.first_name, identity.language_code) == ("Dani", "en")


def test_the_same_payload_may_be_sent_twice_within_the_hour(telegram):
    """No replay key: a retry (flaky network, reopened app) must just work."""
    data = init_data()
    assert telegram(data).status_code == 200
    assert telegram(data).status_code == 200


def test_the_token_pair_works_with_refresh(client, telegram):
    pair = telegram(init_data()).json()
    again = client.post(
        "/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]}
    )
    assert (
        again.status_code == 200
        and again.json()["refresh_token"] != pair["refresh_token"]
    )


def test_a_tampered_payload_is_401_and_creates_nothing(client, telegram):
    from src.models import User

    forged = init_data(tg_id=777).replace("%22id%22%3A+777", "%22id%22%3A+888")
    resp = telegram(forged)
    assert resp.status_code == 401
    assert resp.json()["detail"] == {"error": "invalid_telegram_data"}
    with client.test_sessionmaker() as session:
        assert session.query(User).count() == 0


def test_an_expired_payload_is_401_expired(client, telegram):
    old = init_data(auth_date=time.time() - MAX_AGE_SECONDS - 60)
    resp = telegram(old)
    assert resp.status_code == 401
    assert resp.json()["detail"] == {"error": "telegram_auth_expired"}


def test_a_payload_from_the_future_is_401(telegram):
    future = init_data(auth_date=time.time() + MAX_FUTURE_SKEW_SECONDS + 120)
    resp = telegram(future)
    assert resp.status_code == 401
    assert resp.json()["detail"] == {"error": "invalid_telegram_data"}


def test_without_a_bot_token_the_endpoint_is_503_and_nothing_is_created(
    client, monkeypatch
):
    from src.models import User

    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    resp = client.post("/v1/auth/telegram", json={"init_data": init_data()})
    assert resp.status_code == 503
    assert resp.json()["detail"] == {"error": "telegram_auth_not_configured"}
    with client.test_sessionmaker() as session:
        assert session.query(User).count() == 0


def test_the_body_must_carry_init_data(client, telegram):
    assert client.post("/v1/auth/telegram", json={}).status_code == 422
    assert client.post("/v1/auth/telegram", json={"init_data": ""}).status_code == 422
    assert (
        client.post("/v1/auth/telegram", json={"init_data": "x" * 5000}).status_code
        == 422
    )


def test_each_telegram_id_has_its_own_rate_limit(client, telegram):
    limit = config.LOGIN_RATE_LIMIT
    for _ in range(limit):
        assert telegram(init_data(tg_id=1)).status_code == 200
    blocked = telegram(init_data(tg_id=1))
    assert blocked.status_code == 429
    assert telegram(init_data(tg_id=2)).status_code == 200  # someone else is unaffected


def test_forged_payloads_do_not_spend_the_victims_allowance(telegram):
    for _ in range(config.LOGIN_RATE_LIMIT + 3):
        forged = init_data(tg_id=1, token="1:attacker")
        assert telegram(forged).status_code == 401
    assert telegram(init_data(tg_id=1)).status_code == 200


def test_an_inactive_telegram_user_cannot_sign_in(client, telegram):
    from src.models import User

    telegram(init_data())
    with client.test_sessionmaker() as session:
        session.query(User).update({"is_active": False})
        session.commit()
    assert telegram(init_data()).status_code == 401


# --- a Telegram-only account has no password -------------------------------------------


def test_a_null_password_hash_is_refused_without_calling_verify_password(
    client, monkeypatch
):
    """The row a Telegram signup leaves behind can still carry an e-mail (invited by an
    admin later, say): its null hash must be a plain 401, never a crash or a pass."""
    from src.api.routers import auth as auth_router
    from src.models import Organization, User

    with client.test_sessionmaker() as session:
        org = Organization(name="Acme")
        session.add(org)
        session.flush()
        session.add(
            User(org_id=org.id, email="tg@acme.dev", password_hash=None, role="owner")
        )
        session.commit()
    calls = []
    monkeypatch.setattr(
        auth_router, "verify_password", lambda *a: calls.append(a) or True
    )

    resp = client.post(
        "/v1/auth/login", json={"email": "tg@acme.dev", "password": "anything-at-all"}
    )

    assert resp.status_code == 401
    assert resp.json()["detail"] == {"error": "invalid_credentials"}
    assert calls == []


def test_members_listing_tolerates_a_user_without_email(client, telegram):
    pair = telegram(init_data()).json()
    resp = client.get(
        "/v1/org/members", headers={"Authorization": f"Bearer {pair['access_token']}"}
    )
    assert resp.status_code == 200
    assert resp.json()[0]["email"] is None
