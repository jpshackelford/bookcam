import asyncio
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from bookcam_server.models import DeviceGrant, PersonalAccessToken

GRANT = "urn:ietf:params:oauth:grant-type:device_code"


async def _start(api, name="my-cli"):
    resp = await api.post("/oauth/device/code", data={"client_name": name})
    assert resp.status_code == 200
    return resp.json()


async def _poll(api, device_code):
    return await api.post(
        "/oauth/device/token", data={"grant_type": GRANT, "device_code": device_code}
    )


async def _approve(browser, user_code, decision="approve"):
    page = await browser.post("/device/lookup", data={"user_code": user_code})
    assert page.status_code == 200, page.text
    return await browser.post("/device/decide", data={"user_code": user_code, "decision": decision})


async def test_start_response_follows_rfc_8628(api):
    body = await _start(api)
    assert set(body) == {
        "device_code",
        "user_code",
        "verification_uri",
        "verification_uri_complete",
        "expires_in",
        "interval",
    }
    assert body["verification_uri"] == "https://app.test/device"
    assert body["verification_uri_complete"].endswith(f"user_code={body['user_code']}")
    assert len(body["user_code"]) == 9 and body["user_code"][4] == "-"


async def test_full_flow_yields_working_pat(signed_in, api):
    start = await _start(api)

    pending = await _poll(api, start["device_code"])
    assert pending.status_code == 400 and pending.json() == {"error": "authorization_pending"}

    done = await _approve(signed_in, start["user_code"])
    assert "Device authorized" in done.text

    token = await _poll(api, start["device_code"])
    assert token.status_code == 200
    body = token.json()
    assert body["token_type"] == "Bearer" and body["scope"] == "read write"
    assert token.headers["cache-control"] == "no-store"

    me = await api.get("/api/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200 and me.json()["token"]["name"] == "CLI: my-cli"

    again = await _poll(api, start["device_code"])
    assert again.json() == {"error": "invalid_grant"}  # single use


async def test_user_code_can_be_typed_loosely(signed_in, api):
    start = await _start(api)
    loose = start["user_code"].lower().replace("-", " ")
    assert "Device authorized" in (await _approve(signed_in, loose)).text


async def test_denied_grant(signed_in, api):
    start = await _start(api)
    done = await _approve(signed_in, start["user_code"], "deny")
    assert "No access was granted" in done.text
    assert (await _poll(api, start["device_code"])).json() == {"error": "access_denied"}


async def test_slow_down_when_polling_too_fast(app, api):
    app.state.bookcam.settings.device_poll_interval_seconds = 60
    start = await _start(api)
    first = await _poll(api, start["device_code"])
    second = await _poll(api, start["device_code"])
    assert first.json()["error"] == "authorization_pending"
    assert second.json()["error"] == "slow_down"


async def test_expired_grant(app, api):
    start = await _start(api)
    async with app.state.bookcam.sessionmaker() as db:
        grant = (await db.execute(select(DeviceGrant))).scalar_one()
        grant.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await db.commit()
    assert (await _poll(api, start["device_code"])).json() == {"error": "expired_token"}


async def test_expired_user_code_cannot_be_approved(app, signed_in, api):
    start = await _start(api)
    async with app.state.bookcam.sessionmaker() as db:
        grant = (await db.execute(select(DeviceGrant))).scalar_one()
        grant.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await db.commit()
    resp = await signed_in.post("/device/lookup", data={"user_code": start["user_code"]})
    assert resp.status_code == 400


async def test_unknown_device_code_and_wrong_grant_type(api):
    assert (await _poll(api, "nope")).json() == {"error": "invalid_grant"}
    resp = await api.post(
        "/oauth/device/token", data={"grant_type": "password", "device_code": "x"}
    )
    assert resp.json() == {"error": "unsupported_grant_type"}


async def test_wrong_user_code_is_rejected(signed_in):
    resp = await signed_in.post("/device/lookup", data={"user_code": "BBBB-BBBB"})
    assert resp.status_code == 400 and "wrong or has expired" in resp.text


async def test_device_page_requires_login_and_preserves_code(browser):
    resp = await browser.client.get("/device?user_code=BCDF-GHJK")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login?next=%2Fdevice%3Fuser_code%3DBCDF-GHJK"


async def test_login_then_continue_to_device_page(browser):
    resp = await browser.login(next="%2Fdevice%3Fuser_code%3DBCDF-GHJK")
    assert resp.headers["location"] == "/device?user_code=BCDF-GHJK"
    page = await browser.client.get(resp.headers["location"])
    assert 'value="BCDF-GHJK"' in page.text


async def test_approval_needs_same_origin(signed_in, api):
    start = await _start(api)
    for headers in ({}, {"Origin": "https://evil.test"}):
        resp = await signed_in.client.post(
            "/device/decide",
            data={"user_code": start["user_code"], "decision": "approve"},
            headers=headers,
        )
        assert resp.status_code == 403
    assert (await _poll(api, start["device_code"])).json()["error"] == "authorization_pending"


async def test_anonymous_cannot_approve(browser, api):
    start = await _start(api)
    resp = await browser.post(
        "/device/decide", data={"user_code": start["user_code"], "decision": "approve"}
    )
    assert resp.status_code == 401


async def test_lookup_is_rate_limited(signed_in):
    codes = [
        await signed_in.post("/device/lookup", data={"user_code": "BBBB-BBBB"}) for _ in range(12)
    ]
    assert [r.status_code for r in codes[:10]] == [400] * 10
    assert codes[10].status_code == 429


async def test_cannot_approve_twice_or_flip_decision(signed_in, api):
    start = await _start(api)
    await _approve(signed_in, start["user_code"])
    resp = await signed_in.post(
        "/device/decide", data={"user_code": start["user_code"], "decision": "deny"}
    )
    assert resp.status_code == 400
    assert (await _poll(api, start["device_code"])).status_code == 200


async def test_device_code_is_stored_hashed(app, api):
    start = await _start(api)
    async with app.state.bookcam.sessionmaker() as db:
        grant = (await db.execute(select(DeviceGrant))).scalar_one()
    assert start["device_code"] != grant.device_code_hash
    assert start["device_code"] not in repr(grant.__dict__)


async def test_poll_after_user_deactivated_yields_no_token(app, signed_in, api):
    from bookcam_server.models import User

    start = await _start(api)
    await _approve(signed_in, start["user_code"])
    async with app.state.bookcam.sessionmaker() as db:
        user = (await db.execute(select(User))).scalar_one()
        user.is_active = False
        await db.commit()
    assert (await _poll(api, start["device_code"])).json() == {"error": "access_denied"}
    async with app.state.bookcam.sessionmaker() as db:
        assert (await db.execute(select(PersonalAccessToken))).first() is None


async def test_concurrent_polls_mint_exactly_one_token(app, signed_in, api):
    start = await _start(api)
    await _approve(signed_in, start["user_code"])
    results = await asyncio.gather(*[_poll(api, start["device_code"]) for _ in range(8)])
    assert sorted(r.status_code for r in results) == [200] + [400] * 7
    async with app.state.bookcam.sessionmaker() as db:
        assert len((await db.execute(select(PersonalAccessToken))).scalars().all()) == 1
