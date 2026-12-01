import asyncio
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest
from fastapi import FastAPI

from bookcam_server import migrate
from bookcam_server.config import ProviderConfig, Settings
from bookcam_server.main import create_app
from bookcam_server.security.ssrf import BlockedURL

from .fake_idp import (
    CLIENT_ID,
    CLIENT_SECRET,
    GH_CLIENT_ID,
    GH_CLIENT_SECRET,
    ISSUER,
    FakeIdP,
)

APP_URL = "https://app.test"
SECRET_KEYS = ["k2:" + "b" * 40]


PUBLIC_IP = "93.184.216.34"
HOSTS = {
    "idp.test": [PUBLIC_IP],
    "internal.test": ["10.0.0.5"],
    "rebind.test": [PUBLIC_IP, "127.0.0.1"],
}


async def fake_resolver(host: str, port: int) -> list[str]:
    if host not in HOSTS:
        raise BlockedURL("host name does not resolve")
    return HOSTS[host]


def make_settings(db_path, **overrides) -> Settings:
    values = dict(
        base_url=APP_URL,
        database_url=f"sqlite+aiosqlite:///{db_path}",
        secret_keys=SECRET_KEYS,
        device_poll_interval_seconds=0,
        providers=[
            ProviderConfig(
                id="idp",
                kind="oidc",
                name="Fake IdP",
                issuer=ISSUER,
                client_id=CLIENT_ID,
                client_secret=CLIENT_SECRET,
            ),
            ProviderConfig(
                id="gh",
                kind="github",
                name="Fake GitHub",
                client_id=GH_CLIENT_ID,
                client_secret=GH_CLIENT_SECRET,
                authorization_url=f"{ISSUER}/gh/authorize",
                token_url=f"{ISSUER}/gh/token",
                api_base_url=f"{ISSUER}/gh/api",
            ),
        ],
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.fixture(scope="session")
def migration_template(tmp_path_factory) -> Path:
    """A SQLite file migrated to head once per test session.

    Tests never share this file; they copy it (`migrated_db` below), so that each test
    starts from a known, already-migrated schema without paying for a fresh `upgrade()`
    every time. Nothing here mocks Alembic: this runs the real migration chain once.
    """
    db_path = tmp_path_factory.mktemp("migration-template") / "template.db"
    asyncio.run(migrate.upgrade(f"sqlite+aiosqlite:///{db_path}"))
    return db_path


def copy_migrated_db(migration_template: Path, dest: Path) -> Path:
    shutil.copy(migration_template, dest)
    return dest


@pytest.fixture
def migrated_db(tmp_path, migration_template) -> Path:
    return copy_migrated_db(migration_template, tmp_path / "t.db")


@pytest.fixture
def idp() -> FakeIdP:
    return FakeIdP()


@pytest.fixture
async def app(migrated_db, idp) -> FastAPI:
    outbound = httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app))
    application = create_app(make_settings(migrated_db), http=outbound, resolver=fake_resolver)
    yield application
    await application.state.bookcam.engine.dispose()
    await outbound.aclose()


class Browser:
    """A cookie-keeping browser that follows the IdP redirect chain by hand."""

    def __init__(
        self, app: FastAPI | None, idp: FakeIdP, base_url: str = APP_URL, over_network: bool = False
    ):
        self.client = httpx.AsyncClient(
            transport=None if over_network else httpx.ASGITransport(app=app),
            base_url=base_url,
            follow_redirects=False,
        )
        self.idp = idp
        self.headers = {"Origin": base_url}

    async def login(self, provider: str = "idp", next: str | None = None) -> httpx.Response:
        return await self.complete(await self.start(provider, next))

    async def start(self, provider: str, next: str | None = None) -> str:
        path = f"/auth/{provider}/login" + (f"?next={next}" if next else "")
        resp = await self.client.get(path)
        assert resp.status_code == 303, resp.text
        return resp.headers["location"]

    async def link_start(self, provider: str) -> str:
        resp = await self.client.get(f"/auth/{provider}/link")
        assert resp.status_code == 303, resp.text
        return resp.headers["location"]

    async def complete(self, authorize_url: str) -> httpx.Response:
        """Plays the user approving at the IdP, then lands on our callback."""
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.idp.app)) as idp_http:
            hop = await idp_http.get(authorize_url)
        assert hop.status_code == 302, hop.text
        callback = urlsplit(hop.headers["location"])
        return await self.client.get(f"{callback.path}?{callback.query}")

    async def post(self, path: str, **kwargs) -> httpx.Response:
        kwargs.setdefault("headers", self.headers)
        return await self.client.post(path, **kwargs)

    async def aclose(self) -> None:
        await self.client.aclose()


@pytest.fixture
async def browser(app, idp):
    b = Browser(app, idp)
    yield b
    await b.aclose()


@pytest.fixture
async def signed_in(browser):
    resp = await browser.login()
    assert resp.status_code == 303
    return browser


@pytest.fixture
async def api(app):
    """A cookie-less client, like the CLI."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=APP_URL
    ) as client:
        yield client
