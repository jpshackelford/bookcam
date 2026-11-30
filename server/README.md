# bookcam server

A website where people sign in with **Google, GitHub, or any OIDC provider**, and create
**personal access tokens (PATs)** for a companion **command-line client**.

Design and roadmap: [docs/PLAN.md](docs/PLAN.md).

## Run it

```bash
uv sync
cp .env.example .env          # fill in secrets and provider credentials
uv run python -m bookcam_server.manage db upgrade   # or leave BOOKCAM_AUTO_MIGRATE=true
uv run uvicorn bookcam_server.main:app_factory --factory --reload
```

Register `http://localhost:8000/auth/<provider>/callback` as the redirect URI with each provider.
Then open <http://localhost:8000>.

The schema changes only through Alembic migrations; see [docs/migrations.md](docs/migrations.md).
With `BOOKCAM_AUTO_MIGRATE=true` (the development default), the server migrates itself at
startup. Set it to `false` in production: the server then refuses to start with a pending
migration and prints the command to run.

```bash
uv run python -m bookcam_server.manage db status               # current revision, head, pending?
uv run python -m bookcam_server.manage db backup                # online backup of the SQLite file
uv run python -m bookcam_server.manage db backup --output PATH  # ... to a specific path
```

## Manage providers (admin UI)

Providers can come from `.env` (read-only, used to bootstrap) or from the admin UI.

1. Configure one provider in `.env` and sign in once.
2. Make yourself an admin on the server: `uv run python -m bookcam_server.manage grant-admin --email you@example.com`
   (`list-users` shows who exists; use `--user-id` if two accounts share an email).
3. Open **Admin** in the header. Add Google, GitHub, Microsoft, Okta or any OIDC provider.
   New providers start disabled: press **Test**, then **Enable**.

The admin UI encrypts client secrets, can limit a provider to certain email domains, refuses to
disable the last provider, and keeps an audit log. Provider URLs you enter are fetched by the
server, so they must be public https hosts; private, loopback and link-local addresses are blocked.

## Use the client

```bash
cd client && uv pip install -e .

bookcam-auth login --server https://your-site      # opens your browser, shows a code, waits for approval
bookcam-auth login --server https://your-site --token   # or paste a PAT created on the website
bookcam-auth whoami
bookcam-auth logout
```

CI and scripts can skip the file: set `BOOKCAM_SERVER` and `BOOKCAM_TOKEN`.
Any HTTP client works too: `curl -H "Authorization: Bearer bcam_..." https://your-site/api/me`.

## How it works

| Piece | Where |
| --- | --- |
| Google / generic OIDC (discovery, PKCE `S256`, `nonce`, JWKS signature check) | `src/bookcam_server/providers/oidc.py` |
| GitHub OAuth2 (+PKCE, verified primary email) | `src/bookcam_server/providers/github.py` |
| Login, callback, account linking, logout | `src/bookcam_server/routes/auth.py` |
| Admin UI, provider rules, audit log | `src/bookcam_server/routes/admin.py`, `services/providers.py`, `services/audit.py` |
| Providers from `.env` + database | `src/bookcam_server/providers/registry.py` |
| SSRF guard, secret encryption | `src/bookcam_server/security/ssrf.py`, `security/fieldcrypt.py` |
| Session JWT, encrypted `state`, key ring | `src/bookcam_server/security/` |
| PAT create / list / revoke / authenticate | `src/bookcam_server/services/tokens.py`, `routes/api.py` |
| Device Authorization Grant (RFC 8628) | `src/bookcam_server/services/device.py`, `routes/device.py` |
| Libraries, roles (`viewer`/`writer`/`owner`), permissions | `src/bookcam_server/permissions.py`, `services/libraries.py`, `routes/libraries.py` |
| CLI | `client/src/bookcam_auth_cli/` |

Security properties worth knowing:

- Browsers get one `HttpOnly`, `Secure`, `SameSite=Lax` session cookie. No tokens in JavaScript.
- Provider client secrets are stored encrypted and never shown again. Provider tokens are never stored. Only `(provider, subject)` is kept to recognise you again.
- Accounts are **never merged by email**. Linking a second provider is explicit and CSRF-bound.
- PATs are shown once; only a SHA-256 hash is stored. A PAT cannot create or revoke PATs.
- Cookie-authenticated `POST`s are rejected unless `Origin`/`Referer` matches the site.
- `next=` redirects are limited to same-site relative paths.

## Develop

```bash
uv run playwright install --with-deps chromium  # once, for the libraries E2E test
uv run pytest        # 200+ tests, including end-to-end runs of the real CLI and a real browser
uv run ruff check . && uv run ruff format --check .
```

Tests use an in-process fake IdP (`tests/fake_idp.py`) that does real RS256 signing, PKCE
verification and GitHub-style endpoints, so no network or credentials are needed. The libraries
E2E test (`tests/test_libraries_e2e.py`) runs the same fake IdP and the app as two real local
servers so a real Chromium, driven by Playwright, can sign in as two different users.

## Not built yet

Local passwords, an admin page for users, claim/group mapping, and a shared
rate limiter. See [docs/PLAN.md](docs/PLAN.md). SAML is out of scope.
