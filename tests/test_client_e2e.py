"""End to end: real uvicorn server, the real CLI, and a browser talking to it over HTTP."""

import asyncio
import socket
import sqlite3
import stat
import threading
import time

import httpx
import pytest
import uvicorn

from authsite.main import create_app
from authsite_cli import credentials
from authsite_cli.cli import main as cli_main

from .conftest import Browser, make_settings


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_server(tmp_path, idp):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    db = tmp_path / "live.db"
    outbound = httpx.AsyncClient(transport=httpx.ASGITransport(app=idp.app))
    app = create_app(
        make_settings(db, base_url=base, device_poll_interval_seconds=1), http=outbound
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield base, db
    server.should_exit = True
    thread.join(timeout=10)


def _wait_for_user_code(db_path) -> str:
    deadline = time.time() + 10
    while time.time() < deadline:
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT user_code FROM device_grants LIMIT 1").fetchone()
        if row:
            return row[0]
        time.sleep(0.05)
    raise AssertionError("CLI never requested a device code")


async def test_cli_login_whoami_logout_against_live_server(
    live_server, idp, tmp_path, monkeypatch, capsys
):
    base, db = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("AUTHSITE_TOKEN", raising=False)
    monkeypatch.delenv("AUTHSITE_SERVER", raising=False)

    result: dict = {}
    login = threading.Thread(
        target=lambda: result.update(
            code=cli_main(["login", "--server", base, "--no-browser", "--name", "e2e-box"])
        )
    )
    login.start()

    browser = Browser(None, idp, base_url=base, over_network=True)
    try:
        user_code = await asyncio.to_thread(_wait_for_user_code, db)
        assert (await browser.login()).status_code == 303
        confirm = await browser.post("/device/lookup", data={"user_code": user_code})
        assert 'Authorize "e2e-box"' in confirm.text
        done = await browser.post(
            "/device/decide", data={"user_code": user_code, "decision": "approve"}
        )
        assert "Device authorized" in done.text

        await asyncio.to_thread(login.join, 15)
        assert result == {"code": 0}

        cred_file = credentials.credentials_path()
        assert stat.S_IMODE(cred_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(cred_file.parent.stat().st_mode) == 0o700

        capsys.readouterr()
        assert await asyncio.to_thread(cli_main, ["whoami"]) == 0
        assert "ada@example.com" in capsys.readouterr().out

        tokens = (await browser.client.get("/api/tokens")).json()
        assert [t["name"] for t in tokens] == ["CLI: e2e-box"]
        revoked = await browser.client.delete(
            f"/api/tokens/{tokens[0]['id']}", headers=browser.headers
        )
        assert revoked.status_code == 204
        assert await asyncio.to_thread(cli_main, ["whoami"]) == 1

        assert cli_main(["logout"]) == 0
        assert credentials.load() is None
    finally:
        await browser.aclose()


def test_cli_refuses_plain_http_to_remote_hosts(capsys):
    assert cli_main(["login", "--server", "http://example.com", "--no-browser"]) == 1
    assert "https" in capsys.readouterr().err


def test_cli_env_credentials_take_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    credentials.save(credentials.Credentials("https://file.example", "file-token"))
    monkeypatch.setenv("AUTHSITE_SERVER", "https://env.example/")
    monkeypatch.setenv("AUTHSITE_TOKEN", "env-token")
    assert credentials.load() == credentials.Credentials("https://env.example", "env-token")
