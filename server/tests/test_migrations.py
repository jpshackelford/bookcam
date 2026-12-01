"""Alembic migrations: the CLI, the startup check, and SQLite concurrency.

Nothing here mocks Alembic or SQLite; every test runs the real migration chain, the
real `manage` CLI, and (for the startup check) a real `uvicorn` subprocess.
"""

import asyncio
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time

import httpx
import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, select

import bookcam_server.models  # noqa: F401  (registers every table on Base.metadata)
from bookcam_server import manage, migrate
from bookcam_server.config import get_settings
from bookcam_server.db import Base, make_engine, make_sessionmaker
from bookcam_server.models import User

SECRET_KEYS = json.dumps(["k:" + "s" * 40])


def _run(coro):
    return asyncio.run(coro)


def _diff(database_url: str) -> list:
    """The autogenerate diff between a migrated database and `Base.metadata`."""
    engine = create_engine(database_url.replace("+aiosqlite", ""))
    try:
        with engine.connect() as conn:
            context = MigrationContext.configure(conn)
            return compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()


@pytest.fixture
def set_database_url(tmp_path, monkeypatch):
    """Point `get_settings()` at a URL for the duration of one test."""

    def _set(url: str) -> str:
        monkeypatch.chdir(tmp_path)  # so no stray .env is read
        monkeypatch.setenv("BOOKCAM_DATABASE_URL", url)
        monkeypatch.setenv("BOOKCAM_SECRET_KEYS", SECRET_KEYS)
        get_settings.cache_clear()
        return url

    yield _set
    get_settings.cache_clear()


async def _seed_one_user(database_url: str) -> None:
    engine = make_engine(database_url)
    try:
        async with make_sessionmaker(engine)() as db:
            db.add(User(email="ada@example.com", name="Ada"))
            await db.commit()
    finally:
        await engine.dispose()


async def _user_emails(database_url: str) -> list[str]:
    engine = make_engine(database_url)
    try:
        async with make_sessionmaker(engine)() as db:
            rows = (await db.execute(select(User))).scalars()
            return sorted(u.email for u in rows)
    finally:
        await engine.dispose()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_env(database_url: str, auto_migrate: bool) -> dict:
    env = dict(os.environ)
    env["BOOKCAM_DATABASE_URL"] = database_url
    env["BOOKCAM_SECRET_KEYS"] = SECRET_KEYS
    env["BOOKCAM_AUTO_MIGRATE"] = "true" if auto_migrate else "false"
    return env


def _start_server(database_url: str, auto_migrate: bool, port: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "bookcam_server.main:app_factory",
            "--factory",
            "--port",
            str(port),
        ],
        env=_server_env(database_url, auto_migrate),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_http_ok(port: int, proc: subprocess.Popen, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            return httpx.get(f"http://127.0.0.1:{port}/", timeout=0.3).status_code == 200
        except httpx.HTTPError:
            time.sleep(0.1)
    return False


# (a) `db upgrade` through the CLI reaches head; the autogenerate diff is then empty.
def test_db_upgrade_cli_reaches_head_with_empty_diff(tmp_path, set_database_url):
    url = set_database_url(f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}")
    assert manage.main(["db", "upgrade"]) == 0
    assert _run(migrate.current(url)) == migrate.head()
    assert _diff(url) == []


# (b) A pending migration with BOOKCAM_AUTO_MIGRATE=false makes the server refuse to start;
# the same setting on an already-migrated database serves normally.
def test_server_refuses_to_start_with_pending_migration(tmp_path):
    db_path = tmp_path / "empty.db"
    port = _free_port()
    proc = _start_server(f"sqlite+aiosqlite:///{db_path}", auto_migrate=False, port=port)
    try:
        _, stderr = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert proc.returncode != 0
    assert "manage db upgrade" in stderr


def test_server_starts_with_auto_migrate_false_on_a_migrated_database(migrated_db):
    port = _free_port()
    proc = _start_server(f"sqlite+aiosqlite:///{migrated_db}", auto_migrate=False, port=port)
    try:
        ok = _wait_for_http_ok(port, proc)
        if not ok:
            _, stderr = proc.communicate(timeout=5)
            pytest.fail(f"server did not come up: {stderr}")
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


# (c) BOOKCAM_AUTO_MIGRATE=true migrates an empty database at startup and then serves `/`.
def test_server_auto_migrates_an_empty_database_and_serves(tmp_path):
    db_path = tmp_path / "empty.db"
    port = _free_port()
    proc = _start_server(f"sqlite+aiosqlite:///{db_path}", auto_migrate=True, port=port)
    try:
        ok = _wait_for_http_ok(port, proc)
        if not ok:
            _, stderr = proc.communicate(timeout=5)
            pytest.fail(f"server did not come up: {stderr}")
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


# (d) Two `db upgrade` processes started together on the same empty file both succeed.
#
# Each process busy-waits on a "go" file before calling `db upgrade`, so that touching
# that file releases both at (as close as the OS allows to) the same instant. Plain
# back-to-back `Popen()` calls leave enough of a head start that one process usually
# finishes before the other even opens the database, which hides the race this test
# is for (see the mutation check in the PR description).
def test_concurrent_db_upgrade_both_succeed(tmp_path):
    db_path = tmp_path / "concurrent.db"
    go_file = tmp_path / "go"
    url = f"sqlite+aiosqlite:///{db_path}"
    env = _server_env(url, auto_migrate=True)
    worker = (
        "import os, sys, time\n"
        "from bookcam_server.manage import main\n"  # import before the barrier, not after
        f"go = {str(go_file)!r}\n"
        "while not os.path.exists(go):\n"
        "    time.sleep(0.0005)\n"
        "sys.exit(main(['db', 'upgrade']))\n"
    )
    cmd = [sys.executable, "-c", worker]
    procs = [
        subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    time.sleep(0.3)  # let both processes reach the busy-wait loop
    go_file.touch()
    results = [p.communicate(timeout=20) for p in procs]

    for p, (_, stderr) in zip(procs, results, strict=True):
        assert p.returncode == 0, stderr

    assert sqlite3.connect(db_path).execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert _run(migrate.current(url)) == migrate.head()
    assert _diff(url) == []


# (e) `db backup` produces a file that passes `PRAGMA integrity_check` and holds the same
# rows; a second backup to the same path is refused.
def test_db_backup_produces_a_valid_file_and_refuses_to_overwrite(
    tmp_path, set_database_url, capsys
):
    url = set_database_url(f"sqlite+aiosqlite:///{tmp_path / 'src.db'}")
    assert manage.main(["db", "upgrade"]) == 0
    _run(_seed_one_user(url))
    capsys.readouterr()

    assert manage.main(["db", "backup"]) == 0
    backup_path = capsys.readouterr().out.strip()

    assert sqlite3.connect(backup_path).execute("PRAGMA integrity_check").fetchone() == ("ok",)
    backup_url = f"sqlite+aiosqlite:///{backup_path}"
    assert _run(_user_emails(backup_url)) == ["ada@example.com"]

    assert manage.main(["db", "backup", "--output", backup_path]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err


# (f) `db status` prints the head revision on a migrated database, and "pending" on an
# unmigrated one.
def test_db_status_reports_pending_then_up_to_date(tmp_path, set_database_url, capsys):
    url = set_database_url(f"sqlite+aiosqlite:///{tmp_path / 'status.db'}")

    manage.main(["db", "status"])
    assert "pending" in capsys.readouterr().out

    manage.main(["db", "upgrade"])
    capsys.readouterr()
    manage.main(["db", "status"])
    out = capsys.readouterr().out
    assert migrate.head() in out
    assert "up to date" in out
    assert _run(migrate.current(url)) == migrate.head()


# (g) After the engine connects to a SQLite file, PRAGMA journal_mode is "wal".
def test_sqlite_connections_use_wal_mode(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'wal.db'}"
    engine = make_engine(url)

    async def _mode() -> str:
        async with engine.connect() as conn:
            result = await conn.exec_driver_sql("PRAGMA journal_mode")
            return result.scalar()

    try:
        assert _run(_mode()) == "wal"
    finally:
        _run(engine.dispose())
