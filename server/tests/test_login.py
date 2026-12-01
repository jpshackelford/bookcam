from urllib.parse import parse_qs, urlsplit

from sqlalchemy import select

from bookcam_server.models import Identity, User

from .conftest import APP_URL


async def _users(app):
    async with app.state.bookcam.sessionmaker() as db:
        return list((await db.execute(select(User))).scalars())


async def test_login_page_lists_configured_providers(browser):
    page = await browser.client.get("/login")
    assert page.status_code == 200
    assert "Fake IdP" in page.text and "Fake GitHub" in page.text


async def test_authorization_request_uses_pkce_nonce_and_encrypted_state(browser):
    url = await browser.start("idp")
    q = parse_qs(urlsplit(url).query)
    assert q["code_challenge_method"] == ["S256"]
    assert q["nonce"] and q["code_challenge"] and q["state"]
    assert q["redirect_uri"] == [f"{APP_URL}/auth/idp/callback"]
    assert "code_verifier" not in q
    cookie = browser.client.cookies.get("oauth_binding", path="/auth")
    assert cookie and cookie not in q["state"][0]


async def test_oidc_login_creates_user_and_session(app, browser):
    resp = await browser.login()
    assert resp.status_code == 303 and resp.headers["location"] == "/"
    set_cookie = resp.headers["set-cookie"].lower()
    assert "__host-session=" in set_cookie
    assert "httponly" in set_cookie and "secure" in set_cookie and "samesite=lax" in set_cookie

    users = await _users(app)
    assert [(u.email, u.name) for u in users] == [("ada@example.com", "Ada")]
    account = await browser.client.get("/account")
    assert account.status_code == 200 and "ada@example.com" in account.text


async def test_login_is_idempotent_per_provider_subject(app, browser):
    await browser.login()
    await browser.login()
    assert len(await _users(app)) == 1


async def test_github_login(app, browser, idp):
    resp = await browser.login("gh")
    assert resp.status_code == 303
    (user,) = await _users(app)
    assert user.email == "ada@example.com"
    assert [(i.provider, i.subject) for i in user.identities] == [("gh", "4242")]


async def test_github_without_verified_primary_email_stores_no_email(app, browser, idp):
    idp.gh_emails = [{"email": "x@example.com", "primary": True, "verified": False}]
    await browser.login("gh")
    (user,) = await _users(app)
    assert user.email is None


async def test_same_email_on_another_provider_is_not_auto_linked(app, browser):
    await browser.login("idp")
    other = type(browser)(app, browser.idp)
    try:
        await other.login("gh")
    finally:
        await other.aclose()
    users = await _users(app)
    assert len(users) == 2  # no account takeover by email


async def test_next_is_honoured_when_local_and_ignored_when_external(browser):
    resp = await browser.login(next="/device")
    assert resp.headers["location"] == "/device"
    browser.client.cookies.clear()
    resp = await browser.login(next="//evil.com")
    assert resp.headers["location"] == "/"


async def test_rejects_id_token_with_wrong_nonce(browser, idp):
    idp.nonce_override = "attacker-nonce"
    resp = await browser.login()
    assert resp.status_code == 401
    assert "session" not in resp.headers.get("set-cookie", "")


async def test_rejects_id_token_with_wrong_audience(browser, idp):
    idp.audience_override = "some-other-client"
    assert (await browser.login()).status_code == 401


async def test_rejects_id_token_signed_by_unknown_key(browser, idp):
    from cryptography.hazmat.primitives.asymmetric import rsa

    idp.signing_key_override = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert (await browser.login()).status_code == 401


async def test_callback_without_binding_cookie_is_rejected(app, browser):
    url = await browser.start("idp")
    browser.client.cookies.clear()  # the callback arrives in a different browser: login CSRF
    resp = await browser.complete(url)
    assert resp.status_code == 400 and "not started in this browser" in resp.text
    assert await _users(app) == []


async def test_callback_with_someone_elses_binding_cookie_is_rejected(app, browser):
    url = await browser.start("idp")
    browser.client.cookies.set(
        "oauth_binding", "not-the-real-binding", domain="app.test", path="/auth"
    )
    resp = await browser.complete(url)
    assert resp.status_code == 400 and "not started in this browser" in resp.text
    assert await _users(app) == []


async def test_rejects_hs256_id_token_signed_with_the_public_key(app, browser, idp):
    idp.hs256_confusion = True
    resp = await browser.login()
    assert resp.status_code == 401
    assert await _users(app) == []


async def test_tampered_or_foreign_state_is_rejected(browser):
    url = await browser.start("idp")
    forged = url.replace(parse_qs(urlsplit(url).query)["state"][0], "forged")
    resp = await browser.complete(forged)
    assert resp.status_code == 400


async def test_state_for_another_provider_is_rejected(browser):
    url = await browser.start("idp")
    state = parse_qs(urlsplit(url).query)["state"][0]
    resp = await browser.client.get(f"/auth/gh/callback?code=x&state={state}")
    assert resp.status_code == 400


async def test_provider_error_param_shows_error_page(browser):
    resp = await browser.client.get("/auth/idp/callback?error=access_denied")
    assert resp.status_code == 400


async def test_unknown_provider_is_404(browser):
    assert (await browser.client.get("/auth/nope/login")).status_code == 404


async def test_logout_clears_session_and_requires_same_origin(browser, signed_in):
    assert (await browser.client.post("/logout")).status_code == 403
    assert (
        await browser.client.post("/logout", headers={"Origin": "https://evil.test"})
    ).status_code == 403
    assert (await browser.post("/logout")).status_code == 303
    browser.client.cookies.clear()
    assert (await browser.client.get("/account")).status_code == 303


async def test_sign_out_everywhere_invalidates_other_sessions(app, idp, signed_in):
    stolen = dict(signed_in.client.cookies)
    other = type(signed_in)(app, idp)
    other.client.cookies.update(stolen)
    try:
        assert (await other.client.get("/account")).status_code == 200
        assert (await signed_in.post("/account/sign-out-everywhere")).status_code == 303
        assert (await other.client.get("/account")).status_code == 303
    finally:
        await other.aclose()


async def test_account_page_redirects_anonymous_to_login(browser):
    resp = await browser.client.get("/account")
    assert resp.status_code == 303 and resp.headers["location"].startswith("/login?next=")


async def test_link_second_provider(app, signed_in, idp):
    url = await signed_in.link_start("gh")
    resp = await signed_in.complete(url)
    assert resp.status_code == 303 and resp.headers["location"] == "/account"
    (user,) = await _users(app)
    assert sorted(i.provider for i in user.identities) == ["gh", "idp"]

    page = await signed_in.client.get("/account")
    assert "Unlink" in page.text


async def test_link_conflict_when_identity_belongs_to_someone_else(app, idp, signed_in):
    other = type(signed_in)(app, idp)
    try:
        await other.login("gh")  # creates a second user owning the gh identity
        resp = await signed_in.complete(await signed_in.link_start("gh"))
        assert resp.status_code == 409
    finally:
        await other.aclose()


async def test_link_flow_started_by_one_user_cannot_complete_in_another_session(
    app, idp, signed_in
):
    url = await signed_in.link_start("gh")
    victim = type(signed_in)(app, idp)
    try:
        idp.identity = {**idp.identity, "sub": "u-2", "email": "bob@example.com", "name": "Bob"}
        await victim.login("idp")
        victim.client.cookies.set(
            "oauth_binding",
            signed_in.client.cookies.get("oauth_binding"),
            domain="app.test",
            path="/auth",
        )
        resp = await victim.complete(url)
        assert resp.status_code == 403
    finally:
        await victim.aclose()


async def test_unlink_refuses_last_identity_and_allows_otherwise(app, signed_in):
    async with app.state.bookcam.sessionmaker() as db:
        only = (await db.execute(select(Identity))).scalar_one()
    resp = await signed_in.post(f"/account/identities/{only.id}/unlink")
    assert resp.status_code == 409

    await signed_in.complete(await signed_in.link_start("gh"))
    resp = await signed_in.post(f"/account/identities/{only.id}/unlink")
    assert resp.status_code == 303


async def test_security_headers_present(browser):
    resp = await browser.client.get("/")
    assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["cache-control"] == "no-store"
    assert "strict-transport-security" in resp.headers


async def test_static_files_are_revalidated_not_stored_or_cached_blindly(browser):
    resp = await browser.client.get("/static/style.css")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-cache"
    assert "etag" in resp.headers
    assert "content-security-policy" in resp.headers
