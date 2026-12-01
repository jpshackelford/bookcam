"""Server-side administration.

Usage: `python -m bookcam_server.manage grant-admin --email you@example.com`.

Admin rights are granted here, on the server, never by trusting an email address asserted by a
sign-in provider. Sign in once through the website first so the user exists.
"""

import argparse
import asyncio
import sys

from sqlalchemy import select

from .config import get_settings
from .db import create_schema, make_engine, make_sessionmaker
from .models import User


def _describe(user: User) -> str:
    providers = ", ".join(sorted(i.provider for i in user.identities)) or "-"
    flags = ("admin " if user.is_admin else "") + ("" if user.is_active else "disabled")
    return f"{user.id}  {user.email or '(no email)':32} {user.name or '':20} [{providers}] {flags}"


async def _run(args: argparse.Namespace) -> int:
    engine = make_engine(get_settings().database_url)
    await create_schema(engine)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bookcam_server.manage")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("grant-admin", "revoke-admin"):
        p = sub.add_parser(name)
        target = p.add_mutually_exclusive_group(required=True)
        target.add_argument("--email")
        target.add_argument("--user-id")
    sub.add_parser("list-users")
    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
