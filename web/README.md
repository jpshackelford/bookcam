# authsite

A website where people sign in with **Google, GitHub, or any OIDC provider**, and create
**personal access tokens (PATs)** for a companion **command-line client**.

Design and roadmap: [docs/PLAN.md](docs/PLAN.md).

## Run it

```bash
uv sync
cp .env.example .env          # fill in secrets and provider credentials
uv run uvicorn authsite.main:app_factory --factory --reload
```

Register `http://localhost:8000/auth/<provider>/callback` as the redirect URI with each provider.
Then open <http://localhost:8000>.

## Manage providers (admin UI)

Providers can come from `.env` (read-only, used to bootstrap) or from the admin UI.

1. Configure one provider in `.env` and sign in once.
2. Make yourself an admin on the server: `uv run python -m authsite.manage grant-admin --email you@example.com`
   (`list-users` shows who exists; use `--user-id` if two accounts share an email).
3. Open **Admin** in the header. Add Google, GitHub, Microsoft, Okta or any OIDC provider.
   New providers start disabled: press **Test**, then **Enable**.

The admin UI encrypts client secrets, can limit a provider to certain email domains, refuses to
disable the last provider, and keeps an audit log. Provider URLs you enter are fetched by the
server, so they must be public https hosts; private, loopback and link-local addresses are blocked.

## Use the client

```bash
cd client && uv pip install -e .

authsite login --server https://your-site      # opens your browser, shows a code, waits for approval
authsite login --server https://your-site --token   # or paste a PAT created on the website
authsite whoami
authsite logout
```

CI and scripts can skip the file: set `AUTHSITE_SERVER` and `AUTHSITE_TOKEN`.
Any HTTP client works too: `curl -H "Authorization: Bearer ahp_..." https://your-site/api/me`.

## How it works

| Piece | Where |
| --- | --- |
| Google / generic OIDC (discovery, PKCE `S256`, `nonce`, JWKS signature check) | `src/authsite/providers/oidc.py` |
| GitHub OAuth2 (+PKCE, verified primary email) | `src/authsite/providers/github.py` |
| Login, callback, account linking, logout | `src/authsite/routes/auth.py` |
| Admin UI, provider rules, audit log | `src/authsite/routes/admin.py`, `services/providers.py`, `services/audit.py` |
| Providers from `.env` + database | `src/authsite/providers/registry.py` |
| SSRF guard, secret encryption | `src/authsite/security/ssrf.py`, `security/fieldcrypt.py` |
| Session JWT, encrypted `state`, key ring | `src/authsite/security/` |
| PAT create / list / revoke / authenticate | `src/authsite/services/tokens.py`, `routes/api.py` |
| Device Authorization Grant (RFC 8628) | `src/authsite/services/device.py`, `routes/device.py` |
| CLI | `client/src/authsite_cli/` |

Security properties worth knowing:

- Browsers get one `HttpOnly`, `Secure`, `SameSite=Lax` session cookie. No tokens in JavaScript.
- Provider client secrets are stored encrypted and never shown again. Provider tokens are never stored. Only `(provider, subject)` is kept to recognise you again.
- Accounts are **never merged by email**. Linking a second provider is explicit and CSRF-bound.
- PATs are shown once; only a SHA-256 hash is stored. A PAT cannot create or revoke PATs.
- Cookie-authenticated `POST`s are rejected unless `Origin`/`Referer` matches the site.
- `next=` redirects are limited to same-site relative paths.

## Develop

```bash
uv run pytest        # 200+ tests, including an end-to-end run of the real CLI against a live server
uv run ruff check . && uv run ruff format --check .
```

Tests use an in-process fake IdP (`tests/fake_idp.py`) that does real RS256 signing, PKCE
verification and GitHub-style endpoints, so no network or credentials are needed.

## Not built yet

Local passwords, an admin page for users, claim/group mapping, Alembic migrations, and a shared
rate limiter. See [docs/PLAN.md](docs/PLAN.md). SAML is out of scope.
