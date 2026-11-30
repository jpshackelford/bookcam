import httpx
import pytest
from sqlalchemy import select, update

from bookcam_server.db import create_schema
from bookcam_server.main import create_app
from bookcam_server.models import AuditEvent, AuthProvider, Identity, User
from bookcam_server.security import fieldcrypt
from bookcam_server.security.keys import Keyring
from bookcam_server.security.sessions import issue_session

from .conftest import SECRET_KEYS, Browser, fake_resolver, make_settings
from .fake_idp import CLIENT_ID, CLIENT_SECRET, GH_CLIENT_ID, GH_CLIENT_SECRET

SECRET = "TOPSECRETVALUE-do-not-leak"


def oidc_form(**overrides) -> dict:
    return {
        "id": "corp",
        "kind": "oidc",
        "name": "Corp SSO",
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "issuer": "https://idp.test",
        **overrides,
    }


def github_form(**overrides) -> dict:
    return {
        "id": "ghe",
        "kind": "github",
        "name": "GHE",
        "client_id": GH_CLIENT_ID,
        "client_secret": GH_CLIENT_SECRET,
        "authorization_url": "https://idp.test/gh/authorize",
        "token_url": "https://idp.test/gh/token",
        "api_base_url": "https://idp.test/gh/api",
        **overrides,
    }


async def promote(app, email="ada@example.com"):
    async with app.state.bookcam.sessionmaker() as db:
        await db.execute(update(User).where(User.email == email).values(is_admin=True))
        await db.commit()


@pytest.fixture
async def admin(app, idp, browser):
    await browser.login()  # via the environment provider, as the bootstrap path does
    await promote(app)
    return browser


async def add_provider(admin, enable=True, **overrides):
    resp = await admin.post("/admin/providers", data=oidc_form(**overrides))
    assert resp.status_code == 303, resp.text
    pid = overrides.get("id", "corp")
    if enable:
        assert (await admin.post(f"/admin/providers/{pid}/enable")).status_code == 303
    return pid


async def new_user_browser(app, idp):
    return Browser(app, idp)


async def rows(app, model):
    async with app.state.bookcam.sessionmaker() as db:
        return list((await db.execute(select(model))).scalars())


# --- Authorization -------------------------------------------------------------------------


async def test_anonymous_is_sent_to_login(browser):
    resp = await browser.client.get("/admin/providers")
    assert resp.status_code == 303 and resp.headers["location"].startswith("/login?next=")


async def test_non_admin_is_forbidden_everywhere(signed_in):
    for path in ("/admin", "/admin/providers", "/admin/providers/new", "/admin/audit"):
        assert (await signed_in.client.get(path)).status_code == 403, path
    for path in ("/admin/providers", "/admin/providers/idp/test", "/admin/providers/x/enable"):
        resp = await signed_in.post(path, data=oidc_form())
        assert resp.status_code == 403, path
    assert await rows(signed_in.client._transport.app, AuthProvider) == []


async def test_anonymous_post_is_unauthorised(browser):
    assert (await browser.post("/admin/providers", data=oidc_form())).status_code == 401


async def test_admin_posts_need_same_origin(app, admin):
    resp = await admin.client.post("/admin/providers", data=oidc_form())
    assert resp.status_code == 403
    resp = await admin.client.post(
        "/admin/providers", data=oidc_form(), headers={"Origin": "https://evil.test"}
    )
    assert resp.status_code == 403
    assert await rows(app, AuthProvider) == []


async def test_admin_link_is_shown_only_to_admins(signed_in, app):
    assert "/admin/providers" not in (await signed_in.client.get("/")).text
    await promote(app)
    assert "/admin/providers" in (await signed_in.client.get("/")).text


async def test_demoted_admin_loses_access_immediately(app, admin):
    assert (await admin.client.get("/admin/providers")).status_code == 200
    async with app.state.bookcam.sessionmaker() as db:
        await db.execute(update(User).values(is_admin=False))
        await db.commit()
    assert (await admin.client.get("/admin/providers")).status_code == 403


# --- Create / read / update ----------------------------------------------------------------


async def test_list_shows_environment_providers_as_managed(admin):
    page = (await admin.client.get("/admin/providers")).text
    assert "Fake IdP" in page and "managed in the environment" in page


async def test_create_stores_encrypted_secret_disabled_and_audited(app, admin):
    resp = await admin.post("/admin/providers", data=oidc_form(client_secret=SECRET))
    assert resp.status_code == 303 and resp.headers["location"] == "/admin/providers?notice=created"

    (row,) = await rows(app, AuthProvider)
    assert row.enabled is False
    assert SECRET not in row.client_secret_encrypted
    assert fieldcrypt.decrypt(app.state.bookcam.keyring, row.client_secret_encrypted) == SECRET

    (event,) = [e for e in await rows(app, AuditEvent) if e.action == "provider.create"]
    assert event.target == "corp" and event.actor_label == "ada@example.com"
    assert SECRET not in str(event.detail)


async def test_secret_is_never_rendered_back(app, admin):
    await add_provider(admin, client_secret=SECRET)
    for path in ("/admin/providers", "/admin/providers/corp", "/admin/audit"):
        assert SECRET not in (await admin.client.get(path)).text, path
    test = await admin.post("/admin/providers/corp/test")
    assert SECRET not in test.text


async def test_new_provider_is_disabled_and_hidden_from_login_until_enabled(app, admin):
    await add_provider(admin, enable=False)
    other = Browser(app, admin.idp)
    try:
        assert "Corp SSO" not in (await other.client.get("/login")).text
        assert (await other.client.get("/auth/corp/login")).status_code == 404
        await admin.post("/admin/providers/corp/enable")
        assert "Corp SSO" in (await other.client.get("/login")).text
        assert (await other.client.get("/auth/corp/login")).status_code == 303
    finally:
        await other.aclose()


@pytest.mark.parametrize(
    "overrides,fragment",
    [
        ({"id": "A"}, "Id must be"),
        ({"id": "x"}, "Id must be"),
        ({"id": "has space"}, "Id must be"),
        ({"id": "idp"}, "already in use"),  # collides with an environment provider
        ({"id": "gh"}, "already in use"),
        ({"name": " "}, "Display name"),
        ({"client_id": ""}, "Client id"),
        ({"client_secret": ""}, "Client secret is required"),
        ({"issuer": ""}, "Issuer is required"),
        ({"issuer": "http://idp.test"}, "https"),
        ({"issuer": "https://127.0.0.1"}, "non-public"),
        ({"issuer": "https://169.254.169.254"}, "non-public"),
        ({"issuer": "https://user:pw@idp.test"}, "credentials"),
        ({"kind": "ldap"}, "Type must be"),
        ({"scopes": "email profile"}, "must include"),
        ({"scopes": "openid <script>"}, "Scopes may contain"),
        ({"allowed_email_domains": "not a domain!"}, "valid email domain"),
        ({"allowed_email_domains": "localhost"}, "valid email domain"),
        ({"token_url": "https://idp.test/t"}, "does not apply"),
    ],
)
async def test_validation_rejects_bad_input_and_never_echoes_the_secret(
    app, admin, overrides, fragment
):
    resp = await admin.post(
        "/admin/providers", data=oidc_form(**{"client_secret": SECRET, **overrides})
    )
    assert resp.status_code == 422, overrides
    assert fragment in resp.text
    assert SECRET not in resp.text
    assert await rows(app, AuthProvider) == []


async def test_github_provider_validation(admin):
    bad = await admin.post("/admin/providers", data=github_form(issuer="https://idp.test"))
    assert bad.status_code == 422 and "does not apply" in bad.text
    bad = await admin.post("/admin/providers", data=github_form(api_base_url="http://idp.test"))
    assert bad.status_code == 422
    ok = await admin.post("/admin/providers", data=github_form())
    assert ok.status_code == 303


async def test_duplicate_id_is_rejected(admin):
    await add_provider(admin)
    again = await admin.post("/admin/providers", data=oidc_form())
    assert again.status_code == 422 and "already in use" in again.text


async def test_domains_and_scopes_are_normalised(app, admin):
    await admin.post(
        "/admin/providers",
        data=oidc_form(
            allowed_email_domains="@Example.com, corp.example.com\nexample.com",
            scopes="openid,email  profile",
        ),
    )
    (row,) = await rows(app, AuthProvider)
    assert row.allowed_email_domains == ["example.com", "corp.example.com"]
    assert row.scopes == ["openid", "email", "profile"]


async def test_edit_page_preselects_values_and_shows_callback_url(admin):
    await add_provider(admin, name="Corp SSO")
    page = (await admin.client.get("/admin/providers/corp")).text
    assert 'value="Corp SSO"' in page
    assert "https://app.test/auth/corp/callback" in page
    assert "leave blank to keep" in page


async def test_presets_prefill_the_new_form(admin):
    page = (await admin.client.get("/admin/providers/new?preset=google")).text
    assert "https://accounts.google.com" in page
    assert 'value="google"' in page


async def test_update_changes_fields_keeps_secret_when_blank_and_audits_names_only(app, admin):
    await add_provider(admin, client_secret=SECRET)
    (before,) = await rows(app, AuthProvider)
    resp = await admin.post(
        "/admin/providers/corp",
        data=oidc_form(name="Renamed", client_secret="", allowed_email_domains="example.com"),
    )
    assert resp.status_code == 303
    (after,) = await rows(app, AuthProvider)
    assert after.name == "Renamed" and after.allowed_email_domains == ["example.com"]
    assert after.client_secret_encrypted == before.client_secret_encrypted

    event = [e for e in await rows(app, AuditEvent) if e.action == "provider.update"][-1]
    assert sorted(event.detail["changed"]) == ["allowed_email_domains", "name"]
    assert "Renamed" not in str(event.detail)


async def test_update_with_new_secret_reencrypts_it(app, admin):
    await add_provider(admin)
    (before,) = await rows(app, AuthProvider)
    await admin.post("/admin/providers/corp", data=oidc_form(client_secret="rotated-secret"))
    (after,) = await rows(app, AuthProvider)
    assert after.client_secret_encrypted != before.client_secret_encrypted
    assert fieldcrypt.decrypt(app.state.bookcam.keyring, after.client_secret_encrypted) == (
        "rotated-secret"
    )
    event = [e for e in await rows(app, AuditEvent) if e.action == "provider.update"][-1]
    assert event.detail == {"changed": ["client_secret"]}


async def test_id_and_kind_cannot_be_changed_by_tampering(app, admin):
    await add_provider(admin)
    await admin.post("/admin/providers/corp", data=oidc_form(id="other", kind="github"))
    (row,) = await rows(app, AuthProvider)
    assert (row.id, row.kind) == ("corp", "oidc")


async def test_unknown_and_environment_providers_cannot_be_edited(admin):
    for path in ("/admin/providers/nope", "/admin/providers/idp"):
        assert (await admin.client.get(path)).status_code == 404
    for action in ("enable", "disable", "delete"):
        assert (await admin.post(f"/admin/providers/idp/{action}")).status_code == 404
    assert (await admin.post("/admin/providers/nope/test")).status_code == 404


# --- A database provider actually works for sign-in ----------------------------------------


async def test_oidc_login_through_a_database_provider(app, idp, admin):
    await add_provider(admin)
    idp.seen.clear()
    idp.identity = {**idp.identity, "sub": "u-77", "email": "bob@example.com", "name": "Bob"}

    user = Browser(app, idp)
    try:
        resp = await user.login("corp")
        assert resp.status_code == 303
        assert "Bob" in (await user.client.get("/account")).text
    finally:
        await user.aclose()

    server_calls = [seen for seen in idp.seen if seen[0] != "idp.test"]
    assert len(server_calls) >= 3  # discovery, JWKS, token
    assert all(
        seen == ("93.184.216.34", "idp.test") for seen in server_calls
    )  # pinned IP, real Host


async def test_github_login_through_a_database_provider(app, idp, admin):
    assert (await admin.post("/admin/providers", data=github_form())).status_code == 303
    await admin.post("/admin/providers/ghe/enable")
    idp.gh_user = {**idp.gh_user, "id": 9001, "name": "Grace"}
    user = Browser(app, idp)
    try:
        assert (await user.login("ghe")).status_code == 303
        assert "Grace" in (await user.client.get("/account")).text
    finally:
        await user.aclose()


async def test_secret_change_takes_effect_immediately_without_restart(app, idp, admin):
    await add_provider(admin)
    user = Browser(app, idp)
    try:
        assert (await user.login("corp")).status_code == 303
        user.client.cookies.clear()

        await admin.post("/admin/providers/corp", data=oidc_form(client_secret="wrong-secret"))
        assert (await user.login("corp")).status_code == 401

        await admin.post("/admin/providers/corp", data=oidc_form(client_secret=CLIENT_SECRET))
        assert (await user.login("corp")).status_code == 303
    finally:
        await user.aclose()


async def test_disabling_blocks_new_sign_ins_but_keeps_the_account(app, idp, admin):
    await add_provider(admin)
    user = Browser(app, idp)
    try:
        await user.login("corp")
        await admin.post("/admin/providers/corp/disable")
        assert (await user.client.get("/auth/corp/login")).status_code == 404
        assert (await user.client.get("/account")).status_code == 200  # existing session
        assert len(await rows(app, Identity)) == 2
    finally:
        await user.aclose()


async def test_provider_whose_secret_cannot_be_decrypted_is_skipped(app, admin):
    other_ring = Keyring(["zzz:" + "z" * 40])
    async with app.state.bookcam.sessionmaker() as db:
        db.add(
            AuthProvider(
                id="lost", kind="oidc", name="Lost Key", client_id="c", issuer="https://idp.test",
                client_secret_encrypted=fieldcrypt.encrypt(other_ring, "s"), enabled=True,
            )
        )  # fmt: skip
        await db.commit()
    visitor = Browser(app, admin.idp)
    try:
        page = await visitor.client.get("/login")
    finally:
        await visitor.aclose()
    assert page.status_code == 200 and "Lost Key" not in page.text


# --- SSRF at runtime -----------------------------------------------------------------------


@pytest.mark.parametrize("host", ["internal.test", "rebind.test"])
async def test_provider_resolving_to_a_private_address_is_never_contacted(app, idp, admin, host):
    await add_provider(admin, issuer=f"https://{host}")
    idp.seen.clear()

    test = await admin.post("/admin/providers/corp/test")
    assert "non-public address" in test.text and "&#10007;" in test.text

    user = Browser(app, idp)
    try:
        resp = await user.client.get("/auth/corp/login")
        assert resp.status_code == 502
    finally:
        await user.aclose()
    assert idp.seen == []


async def test_unresolvable_provider_host_reports_cleanly(admin):
    await add_provider(admin, issuer="https://does-not-exist.test")
    test = await admin.post("/admin/providers/corp/test")
    assert test.status_code == 200 and "does not resolve" in test.text


async def test_test_button_succeeds_for_database_and_environment_providers(admin):
    await add_provider(admin, enable=False)
    assert "Discovery OK" in (await admin.post("/admin/providers/corp/test")).text
    assert "Discovery OK" in (await admin.post("/admin/providers/idp/test")).text
    assert "API reachable" in (await admin.post("/admin/providers/gh/test")).text


async def test_test_button_reports_wrong_issuer(admin):
    # idp.test serves a discovery document for https://idp.test only
    await add_provider(admin, issuer="https://idp.test/other", enable=False)
    test = await admin.post("/admin/providers/corp/test")
    assert "&#10007;" in test.text


# --- Email-domain allowlist ----------------------------------------------------------------


async def _try_login(app, idp, provider="corp") -> tuple[int, int]:
    user = Browser(app, idp)
    try:
        resp = await user.login(provider)
        return resp.status_code, len(await rows(app, User))
    finally:
        await user.aclose()


async def test_allowlist_admits_matching_verified_email(app, idp, admin):
    await add_provider(admin, allowed_email_domains="example.com")
    idp.identity = {**idp.identity, "sub": "u-5", "email": "Bob@EXAMPLE.com"}
    status, _ = await _try_login(app, idp)
    assert status == 303


@pytest.mark.parametrize(
    "identity",
    [
        {"email": "bob@other.com"},
        {"email": "bob@evil.example.com"},  # subdomains are not implied
        {"email": "bob@example.com.evil.test"},
        {"email": "bob@example.com", "email_verified": False},
        {"email": None},
    ],
)
async def test_allowlist_rejects_everything_else_without_creating_a_user(app, idp, admin, identity):
    await add_provider(admin, allowed_email_domains="example.com")
    idp.identity = {**idp.identity, "sub": "u-6", **identity}
    status, user_count = await _try_login(app, idp)
    assert status == 403
    assert user_count == 1  # just the admin


async def test_allowlist_also_guards_account_linking(app, idp, admin):
    await add_provider(admin, allowed_email_domains="corp.example")
    idp.identity = {**idp.identity, "sub": "u-9", "email": "ada@example.com"}
    resp = await admin.complete(await admin.link_start("corp"))
    assert resp.status_code == 403
    assert len(await rows(app, Identity)) == 1


# --- Lock-out protection -------------------------------------------------------------------


async def test_provider_with_sign_ins_cannot_be_deleted(app, idp, admin):
    await add_provider(admin)
    user = Browser(app, idp)
    try:
        await user.login("corp")
    finally:
        await user.aclose()
    resp = await admin.post("/admin/providers/corp/delete")
    assert resp.status_code == 409 and "Disable it instead" in resp.text
    assert len(await rows(app, AuthProvider)) == 1


async def test_unused_provider_can_be_deleted_and_is_audited(app, admin):
    await add_provider(admin)
    resp = await admin.post("/admin/providers/corp/delete")
    assert resp.status_code == 303
    assert await rows(app, AuthProvider) == []
    actions = [e.action for e in await rows(app, AuditEvent)]
    assert actions == ["provider.create", "provider.enable", "provider.delete"]


@pytest.fixture
async def bare(tmp_path, idp):
    """An app with NO environment providers, as after the bootstrap provider is removed."""
    outbound = httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app))
    app = create_app(
        make_settings(tmp_path / "bare.db", providers=[]), http=outbound, resolver=fake_resolver
    )
    await create_schema(app.state.bookcam.engine)
    async with app.state.bookcam.sessionmaker() as db:
        user = User(email="root@example.com", name="Root", is_admin=True)
        db.add(user)
        await db.commit()
    token = issue_session(Keyring(SECRET_KEYS), user.id, 0, 600)
    browser = Browser(app, idp)
    browser.client.cookies.set("__Host-session", token, domain="app.test")
    yield browser
    await browser.aclose()
    await app.state.bookcam.engine.dispose()
    await outbound.aclose()


async def test_last_enabled_provider_cannot_be_disabled_or_deleted(bare):
    await add_provider(bare, id="first")
    resp = await bare.post("/admin/providers/first/disable")
    assert resp.status_code == 409 and "lock everyone out" in resp.text
    resp = await bare.post("/admin/providers/first/delete")
    assert resp.status_code == 409 and "lock everyone out" in resp.text

    await add_provider(bare, id="second")
    assert (await bare.post("/admin/providers/first/disable")).status_code == 303
    assert (await bare.post("/admin/providers/second/disable")).status_code == 409


async def test_a_disabled_provider_may_be_deleted_even_if_it_is_the_only_one(bare):
    await add_provider(bare, id="first", enable=False)
    assert (await bare.post("/admin/providers/first/delete")).status_code == 303


# --- Audit log -----------------------------------------------------------------------------


async def test_audit_page_lists_actions_newest_first(admin):
    await add_provider(admin)
    await admin.post("/admin/providers/corp/test")
    page = (await admin.client.get("/admin/audit")).text
    assert (
        page.index("provider.test") < page.index("provider.enable") < page.index("provider.create")
    )
    assert "ada@example.com" in page
