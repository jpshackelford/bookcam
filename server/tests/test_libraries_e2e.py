"""Playwright E2E: a real browser process against two real uvicorn servers.

Playwright drives an actual OS browser, so it cannot reach an in-process ASGI app the way
`tests/conftest.py`'s `Browser` class does with `httpx.ASGITransport`. Both the app under test
and the fake IdP run as real `uvicorn.Server`s on free `127.0.0.1` ports; the IdP is bound to
`http://localhost:<port>` specifically, because `providers/oidc.py`'s `_require_https` only
waives the https requirement for a URL starting with `http://localhost` (not `127.0.0.1`).
"""

import socket
import threading
import time

import httpx
import pytest
import uvicorn
from playwright.sync_api import Page, expect, sync_playwright

from bookcam_server.config import ProviderConfig, Settings
from bookcam_server.main import create_app

from .conftest import SECRET_KEYS
from .fake_idp import CLIENT_ID, CLIENT_SECRET, FakeIdP

# `tests/conftest.py` already defines a fixture named `browser` (an httpx-based test double),
# which shadows pytest-playwright's `browser`/`context`/`page` fixtures for the whole session.
# This also avoids pytest-playwright's session-scoped `playwright` fixture, whose sync wrapper
# otherwise leaves an asyncio loop around that breaks later pytest-asyncio tests in the same
# session; opening and closing `sync_playwright()` within one test's fixture keeps it contained.


@pytest.fixture
def pw_page() -> Page:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        yield page
        page.close()
        browser.close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_in_background(server: uvicorn.Server) -> threading.Thread:
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    return thread


@pytest.fixture
def live_idp():
    idp = FakeIdP(issuer=f"http://localhost:{_free_port()}")
    port = int(idp.issuer.rsplit(":", 1)[1])
    server = uvicorn.Server(
        uvicorn.Config(idp.app, host="localhost", port=port, log_level="warning")
    )
    thread = _run_in_background(server)
    yield idp
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def live_app(tmp_path, live_idp):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    settings = Settings(
        _env_file=None,
        base_url=base,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'live.db'}",
        secret_keys=SECRET_KEYS,
        providers=[
            ProviderConfig(
                id="idp",
                kind="oidc",
                name="Fake IdP",
                issuer=live_idp.issuer,
                client_id=CLIENT_ID,
                client_secret=CLIENT_SECRET,
            )
        ],
    )
    app = create_app(settings, http=httpx.AsyncClient())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = _run_in_background(server)
    yield base
    server.should_exit = True
    thread.join(timeout=10)


def _sign_in(page: Page, base: str) -> None:
    page.goto(f"{base}/auth/idp/login")
    expect(page).to_have_url(f"{base}/", timeout=10_000)


def test_two_users_see_only_their_own_libraries(live_app, live_idp, pw_page: Page):
    page = pw_page
    _sign_in(page, live_app)
    page.goto(f"{live_app}/libraries")
    page.fill("input[name=name]", "Home")
    # Scoped to the create form: `button[type=submit]` alone also matches the nav's sign-out
    # button, and plain `page.click` resolves to the first DOM match (the nav one) rather than
    # erroring on the ambiguity.
    page.locator("form[action='/libraries'] button[type=submit]").click()

    expect(page.get_by_role("link", name="Home")).to_be_visible()
    row = page.locator("tr", has=page.get_by_role("link", name="Home"))
    expect(row).to_contain_text("owner")

    library_url = page.get_by_role("link", name="Home").get_attribute("href")
    library_id = library_url.rsplit("/", 1)[-1]

    page.context.clear_cookies()
    live_idp.identity = {
        **live_idp.identity,
        "sub": "u-2",
        "email": "bob@example.com",
        "name": "Bob",
    }
    _sign_in(page, live_app)

    page.goto(f"{live_app}/libraries")
    expect(page.get_by_text("No libraries yet.")).to_be_visible()

    response = page.request.get(f"{live_app}/libraries/{library_id}")
    assert response.status == 404
