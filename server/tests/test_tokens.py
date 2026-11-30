from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from bookcam_server.models import PersonalAccessToken


async def _create(browser, **body):
    body = {"name": "laptop", "scopes": ["read"], "expires_in_days": 30, **body}
    return await browser.post("/api/tokens", json=body)


async def _rows(app):
    async with app.state.bookcam.sessionmaker() as db:
        return list((await db.execute(select(PersonalAccessToken))).scalars())


async def test_create_token_returns_secret_once_and_stores_only_a_hash(app, signed_in):
    resp = await _create(signed_in)
    assert resp.status_code == 201
    created = resp.json()
    assert created["token"].startswith(f"bcam_{created['token_id']}_")

    (row,) = await _rows(app)
    assert created["token"] not in (row.token_hash, row.token_id, row.name)
    assert len(row.token_hash) == 64

    listing = (await signed_in.client.get("/api/tokens")).json()
    assert len(listing) == 1 and "token" not in listing[0]
    assert created["token"] not in (await signed_in.client.get("/api/tokens")).text
    assert created["token"] not in (await signed_in.client.get("/account")).text


async def test_pat_authenticates_api_without_cookies(signed_in, api):
    token = (await _create(signed_in)).json()["token"]
    resp = await api.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.json()["email"] == "ada@example.com"
    assert resp.json()["token"]["scopes"] == ["read"]


async def test_last_used_is_recorded(app, signed_in, api):
    token = (await _create(signed_in)).json()["token"]
    await api.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    (row,) = await _rows(app)
    assert row.last_used_at is not None


async def test_missing_malformed_and_wrong_tokens_are_401(signed_in, api):
    token = (await _create(signed_in)).json()["token"]
    forged = token[:-3] + ("aaa" if not token.endswith("aaa") else "bbb")
    for headers in (
        {},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer nonsense"},
        {"Authorization": f"Bearer {forged}"},
        {"Authorization": f"Basic {token}"},
    ):
        resp = await api.get("/api/me", headers=headers)
        assert resp.status_code == 401, headers
        assert resp.headers["www-authenticate"] == "Bearer"


async def test_revoked_token_stops_working(signed_in, api):
    created = (await _create(signed_in)).json()
    headers = {"Authorization": f"Bearer {created['token']}"}
    assert (await api.get("/api/me", headers=headers)).status_code == 200
    assert (
        await signed_in.client.delete(f"/api/tokens/{created['id']}", headers=signed_in.headers)
    ).status_code == 204
    assert (await api.get("/api/me", headers=headers)).status_code == 401


async def test_expired_token_stops_working(app, signed_in, api):
    token = (await _create(signed_in)).json()["token"]
    async with app.state.bookcam.sessionmaker() as db:
        row = (await db.execute(select(PersonalAccessToken))).scalar_one()
        row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await db.commit()
    resp = await api.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401


async def test_token_lacking_scope_is_403(signed_in, api):
    token = (await _create(signed_in, scopes=["write"])).json()["token"]
    resp = await api.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 403


async def test_pat_cannot_manage_pats(signed_in, api):
    token = (await _create(signed_in, scopes=["read", "write"])).json()["token"]
    headers = {"Authorization": f"Bearer {token}", "Origin": "https://app.test"}
    assert (await api.get("/api/tokens", headers=headers)).status_code == 401
    resp = await api.post("/api/tokens", headers=headers, json={"name": "evil"})
    assert resp.status_code == 401


async def test_deactivated_user_tokens_stop_working(app, signed_in, api):
    from bookcam_server.models import User

    token = (await _create(signed_in)).json()["token"]
    async with app.state.bookcam.sessionmaker() as db:
        user = (await db.execute(select(User))).scalar_one()
        user.is_active = False
        await db.commit()
    assert (
        await api.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    ).status_code == 401
    assert (await signed_in.client.get("/api/tokens")).status_code == 401


async def test_cannot_revoke_another_users_token(app, idp, signed_in):
    created = (await _create(signed_in)).json()
    other = type(signed_in)(app, idp)
    try:
        await other.login("gh")
        resp = await other.client.delete(f"/api/tokens/{created['id']}", headers=other.headers)
        assert resp.status_code == 404
        assert (await other.client.get("/api/tokens")).json() == []
    finally:
        await other.aclose()
    (row,) = await _rows(app)
    assert row.revoked_at is None


async def test_cross_site_requests_cannot_create_tokens(signed_in):
    body = {"name": "x", "scopes": ["read"]}
    assert (await signed_in.client.post("/api/tokens", json=body)).status_code == 403
    resp = await signed_in.client.post(
        "/api/tokens", json=body, headers={"Origin": "https://evil.test"}
    )
    assert resp.status_code == 403
    resp = await signed_in.client.post(
        "/api/tokens", json=body, headers={"Referer": "https://evil.test/page"}
    )
    assert resp.status_code == 403
    resp = await signed_in.client.post(
        "/api/tokens", json=body, headers={"Referer": "https://app.test/account"}
    )
    assert resp.status_code == 201


async def test_anonymous_cannot_use_token_api(browser):
    assert (await browser.client.get("/api/tokens")).status_code == 401
    assert (await browser.post("/api/tokens", json={"name": "x"})).status_code == 401


async def test_validation(signed_in):
    for body in (
        {"scopes": []},
        {"scopes": ["admin"]},
        {"expires_in_days": 0},
        {"expires_in_days": 366},
        {"name": " "},
    ):
        assert (await _create(signed_in, **body)).status_code == 422, body


async def test_no_expiry_is_allowed(signed_in):
    resp = await _create(signed_in, expires_in_days=None)
    assert resp.status_code == 201 and resp.json()["expires_at"] is None


async def test_active_token_limit(app, signed_in):
    app.state.bookcam.settings.pat_max_per_user = 2
    assert (await _create(signed_in)).status_code == 201
    assert (await _create(signed_in)).status_code == 201
    assert (await _create(signed_in)).status_code == 422


async def test_html_form_flow_shows_token_once(signed_in):
    resp = await signed_in.post(
        "/account/tokens",
        data={"name": "from-form", "scopes": ["read", "write"], "expires_in_days": "never"},
    )
    assert resp.status_code == 200 and "Copy your new token now" in resp.text
    assert "bcam_" in resp.text
    again = await signed_in.client.get("/account")
    assert "Copy your new token now" not in again.text
    assert "from-form" in again.text

    row_id = (await signed_in.client.get("/api/tokens")).json()[0]["id"]
    assert (await signed_in.post(f"/account/tokens/{row_id}/revoke")).status_code == 303
    assert "revoked" in (await signed_in.client.get("/account")).text


async def test_html_form_rejects_bad_input(signed_in):
    resp = await signed_in.post("/account/tokens", data={"name": "x", "expires_in_days": "30"})
    assert resp.status_code == 422 and "scopes" in resp.text
