import asyncio
import json

import pytest
from sqlalchemy import select

from bookcam_server import manage
from bookcam_server.config import get_settings
from bookcam_server.db import make_engine, make_sessionmaker
from bookcam_server.models import Identity, User

from .conftest import copy_migrated_db


@pytest.fixture
def db_url(tmp_path, migration_template, monkeypatch):
    db_path = copy_migrated_db(migration_template, tmp_path / "manage.db")
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.chdir(tmp_path)  # so no stray .env is read
    monkeypatch.setenv("BOOKCAM_DATABASE_URL", url)
    monkeypatch.setenv("BOOKCAM_SECRET_KEYS", json.dumps(["k:" + "m" * 40]))
    get_settings.cache_clear()
    yield url
    get_settings.cache_clear()


def _run(coro):
    return asyncio.run(coro)


async def _seed(url, users):
    engine = make_engine(url)
    async with make_sessionmaker(engine)() as db:
        for email, provider in users:
            user = User(email=email, name=email.split("@")[0])
            user.identities.append(Identity(provider=provider, subject=f"{provider}-{email}"))
            db.add(user)
        await db.commit()
    await engine.dispose()


async def _admins(url) -> list[str]:
    engine = make_engine(url)
    async with make_sessionmaker(engine)() as db:
        found = (await db.execute(select(User).where(User.is_admin))).scalars()
        emails = sorted(u.email for u in found)
    await engine.dispose()
    return emails


def test_grant_and_revoke_by_email(db_url, capsys):
    _run(_seed(db_url, [("ada@example.com", "google"), ("bob@example.com", "github")]))
    assert manage.main(["grant-admin", "--email", "ada@example.com"]) == 0
    assert "Granted admin to" in capsys.readouterr().out
    assert _run(_admins(db_url)) == ["ada@example.com"]

    assert manage.main(["revoke-admin", "--email", "ada@example.com"]) == 0
    assert _run(_admins(db_url)) == []


def test_unknown_email_changes_nothing(db_url, capsys):
    _run(_seed(db_url, [("ada@example.com", "google")]))
    assert manage.main(["grant-admin", "--email", "nobody@example.com"]) == 1
    assert "0 users match" in capsys.readouterr().err
    assert _run(_admins(db_url)) == []


def test_ambiguous_email_is_refused_so_the_wrong_account_never_gets_admin(db_url, capsys):
    # Accounts are never merged by email, so two users can share one.
    _run(_seed(db_url, [("ada@example.com", "google"), ("ada@example.com", "github")]))
    assert manage.main(["grant-admin", "--email", "ada@example.com"]) == 1
    err = capsys.readouterr().err
    assert "2 users match" in err and "google" in err and "github" in err
    assert _run(_admins(db_url)) == []


def test_ambiguity_is_resolved_with_user_id(db_url, capsys):
    _run(_seed(db_url, [("ada@example.com", "google"), ("ada@example.com", "github")]))
    manage.main(["list-users"])
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "[github]" in ln)
    user_id = line.split()[0]
    assert manage.main(["grant-admin", "--user-id", user_id]) == 0
    assert _run(_admins(db_url)) == ["ada@example.com"]


def test_list_users_shows_providers_and_admin_flag(db_url, capsys):
    _run(_seed(db_url, [("ada@example.com", "google")]))
    manage.main(["grant-admin", "--email", "ada@example.com"])
    capsys.readouterr()
    assert manage.main(["list-users"]) == 0
    out = capsys.readouterr().out
    assert "ada@example.com" in out and "[google]" in out and "admin" in out
