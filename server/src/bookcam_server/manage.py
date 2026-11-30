"""Server-side administration.

Usage: `python -m bookcam_server.manage grant-admin --email you@example.com`.
Usage: `python -m bookcam_server.manage db upgrade|status|backup`.

Admin rights are granted here, on the server, never by trusting an email address asserted by a
sign-in provider. Sign in once through the website first so the user exists.

Every command here follows the same rule as the server's startup check (see `main.py`): if
`BOOKCAM_AUTO_MIGRATE` is true it migrates to head itself; otherwise it refuses to touch a
database with a pending migration. The schema only ever changes through Alembic.
"""

import argparse
import asyncio
import datetime
import sqlite3
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.engine import make_url

from .config import get_settings
from .db import make_engine, make_sessionmaker
from .migrate import current, head, pending, upgrade
from .models import User


def _describe(user: User) -> str:
    providers = ", ".join(sorted(i.provider for i in user.identities)) or "-"
    flags = ("admin " if user.is_admin else "") + ("" if user.is_active else "disabled")
    return f"{user.id}  {user.email or '(no email)':32} {user.name or '':20} [{providers}] {flags}"


async def _ensure_migrated(database_url: str) -> int | None:
    """Returns an exit code if the command should stop here, else `None` to continue."""
    settings = get_settings()
    if settings.auto_migrate:
        await upgrade(database_url)
        return None
    if await pending(database_url):
        print(
            f"Pending migration: database is at {await current(database_url)}, "
            f"head is {head()}. Run: python -m bookcam_server.manage db upgrade",
            file=sys.stderr,
        )
        return 1
    return None


async def _run_user_command(args: argparse.Namespace) -> int:
    database_url = get_settings().database_url
    code = await _ensure_migrated(database_url)
    if code is not None:
        return code
    engine = make_engine(database_url)
    try:
        async with make_sessionmaker(engine)() as db:
            if args.command == "list-users":
                for user in (await db.execute(select(User).order_by(User.created_at))).scalars():
                    print(_describe(user))
                return 0

            stmt = select(User).where(
                User.id == args.user_id if args.user_id else User.email == args.email
            )
            matches = list((await db.execute(stmt)).scalars())
            if len(matches) != 1:
                print(
                    f"{len(matches)} users match; need exactly one. Use list-users and --user-id.",
                    file=sys.stderr,
                )
                for user in matches:
                    print("  " + _describe(user), file=sys.stderr)
                return 1
            user = matches[0]
            user.is_admin = args.command == "grant-admin"
            await db.commit()
            print(
                ("Granted admin to " if user.is_admin else "Revoked admin from ") + _describe(user)
            )
            return 0
    finally:
        await engine.dispose()


async def _db_upgrade() -> int:
    database_url = get_settings().database_url
    before = await current(database_url)
    await upgrade(database_url)
    after = await current(database_url)
    print(f"Upgraded {before or '(empty)'} -> {after}")
    return 0


async def _db_status() -> int:
    database_url = get_settings().database_url
    current_rev, head_rev = await current(database_url), head()
    state = "up to date" if current_rev == head_rev else "pending"
    print(f"current: {current_rev or '(empty)'}")
    print(f"head: {head_rev}")
    print(state)
    return 0


def _sqlite_path(database_url: str) -> Path:
    url = make_url(database_url)
    if not url.drivername.startswith("sqlite"):
        raise ValueError(f"'db backup' only supports SQLite, not {url.drivername!r}")
    if not url.database:
        raise ValueError("'db backup' needs a file-based SQLite database, not ':memory:'")
    return Path(url.database)


def _default_backup_path(db_path: Path) -> Path:
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    return db_path.with_name(f"{db_path.stem}-{stamp}{db_path.suffix}")


async def _db_backup(output: str | None) -> int:
    database_url = get_settings().database_url
    try:
        db_path = _sqlite_path(database_url)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    dest = Path(output) if output else _default_backup_path(db_path)
    if dest.exists():
        print(f"Refusing to overwrite existing file: {dest}", file=sys.stderr)
        return 1

    def _backup() -> None:
        source = sqlite3.connect(db_path)
        try:
            target = sqlite3.connect(dest)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()

    await asyncio.to_thread(_backup)
    print(str(dest))
    return 0


async def _run(args: argparse.Namespace) -> int:
    if args.command == "db":
        if args.db_command == "upgrade":
            return await _db_upgrade()
        if args.db_command == "status":
            return await _db_status()
        if args.db_command == "backup":
            return await _db_backup(args.output)
        raise AssertionError(args.db_command)  # pragma: no cover - argparse enforces choices
    return await _run_user_command(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bookcam_server.manage")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("grant-admin", "revoke-admin"):
        p = sub.add_parser(name)
        target = p.add_mutually_exclusive_group(required=True)
        target.add_argument("--email")
        target.add_argument("--user-id")
    sub.add_parser("list-users")

    db = sub.add_parser("db")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("upgrade")
    db_sub.add_parser("status")
    backup = db_sub.add_parser("backup")
    backup.add_argument("--output", help="Defaults to <db-stem>-<UTC timestamp>.db next to the db")

    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
