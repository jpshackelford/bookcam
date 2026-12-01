import argparse
import getpass
import platform
import sys
import webbrowser

import httpx

from . import credentials
from .device_login import LoginError, check_server_url, poll_for_token, request_code


def _cmd_login(args: argparse.Namespace) -> int:
    server = check_server_url(args.server)
    with httpx.Client(timeout=15) as http:
        if args.token:
            token = getpass.getpass("Paste your personal access token: ")
        else:
            code = request_code(http, server, args.name or platform.node() or "CLI")
            print(f"Open {code.verification_uri} and enter the code:\n\n    {code.user_code}\n")
            if not args.no_browser:
                webbrowser.open(code.verification_uri_complete)
            print("Waiting for approval in your browser...", file=sys.stderr)
            token = poll_for_token(http, server, code)
        me = http.get(f"{server}/api/me", headers={"Authorization": f"Bearer {token.strip()}"})
        if me.status_code != 200:
            raise LoginError("the server rejected that token")
    path = credentials.save(credentials.Credentials(server, token.strip()))
    print(f"Logged in as {me.json().get('email') or me.json()['id']}. Saved to {path}")
    return 0


def _cmd_whoami(_: argparse.Namespace) -> int:
    creds = credentials.load()
    if creds is None:
        print("Not logged in. Run: bookcam-auth login --server https://...", file=sys.stderr)
        return 1
    resp = httpx.get(
        f"{check_server_url(creds.server)}/api/me",
        headers={"Authorization": f"Bearer {creds.token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        print(
            f"Server said {resp.status_code}: token is invalid, expired or revoked.",
            file=sys.stderr,
        )
        return 1
    body = resp.json()
    print(f"{body['name'] or ''} <{body['email'] or body['id']}>  token={body['token']['name']}")
    return 0


def _cmd_logout(_: argparse.Namespace) -> int:
    removed = credentials.delete()
    print(
        "Logged out. Revoke the token on the website's account page to disable it fully."
        if removed
        else "Not logged in."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bookcam-auth")
    sub = parser.add_subparsers(dest="command", required=True)

    login = sub.add_parser("login", help="sign in through your browser (or paste a token)")
    login.add_argument("--server", required=True, help="e.g. https://app.example.com")
    login.add_argument(
        "--token", action="store_true", help="paste a PAT instead of using a browser"
    )
    login.add_argument("--name", help="label shown on the approval page (default: hostname)")
    login.add_argument("--no-browser", action="store_true", help="print the URL, do not open it")
    login.set_defaults(func=_cmd_login)

    sub.add_parser("whoami", help="show the account behind the saved token").set_defaults(
        func=_cmd_whoami
    )
    sub.add_parser("logout", help="forget the saved token").set_defaults(func=_cmd_logout)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LoginError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
