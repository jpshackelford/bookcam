# bookcam server

FastAPI + async SQLAlchemy site with Google/GitHub/OIDC login and PATs; `client/` is the CLI.
Plan and decisions: `docs/PLAN.md`. Run/usage: `README.md`.

## Commands

- `uv sync` then `uv run pytest` (tests need no network; `tests/fake_idp.py` is an in-process IdP)
- `uv run ruff check . && uv run ruff format --check .`
- Dev server: `uv run uvicorn bookcam_server.main:app_factory --factory` (needs `.env`, see `.env.example`)
- `uv run playwright install --with-deps chromium` once, before the Playwright E2E test
  (`tests/test_libraries_e2e.py`) can run; `uv sync` only installs the Python package.

## Conventions that are easy to break

- Async SQLAlchemy forbids lazy loads: relationships read after a query use `lazy="joined"/"selectin"`.
- Never merge accounts by email; linking is explicit (`routes/auth.py`).
- Cookie-authenticated unsafe requests must depend on `check_origin` (`session_user_csrf`).
- Token management routes use the session cookie only; never accept a PAT there.
- Secrets in `.env`/DB are never logged or returned; PAT plaintext exists only in the create response.
- Tests that target a security check should be mutation-checked: break the check, see a test fail.
- Server-side fetches of admin-supplied URLs go through `GuardedClient` (`security/ssrf.py`), which
  `ProviderRegistry` applies to database providers. Do not call `httpx` directly for those URLs.
- Admin POSTs depend on `admin_user_csrf`; admin pages on `admin_page_user`. Admin rights are granted
  only by `python -m bookcam_server.manage`, never from provider claims.
- Never put secret values in `audit.record(..., detail=...)`; record field names only.
- Tests with in-process fakes cannot see real TLS or pooling behaviour. Check `security/ssrf.py`
  changes once against a real https host.
- `catalog/` looks books up in the Library of Congress, Open Library, HathiTrust and the Internet
  Archive. Tests replay real responses from `tests/fixtures/catalog/`; refresh them with
  `CATALOG_RECORD=1 uv run pytest tests/test_catalog.py`. Try it by hand with
  `uv run python -m bookcam_server.catalog lookup --help`.
- Catalog text policy (#5 decisions): `access="full"` (US public domain by year) is fetched with
  `basis="public_domain"`. `unverified` (downloadable, maybe in copyright) needs a `Possession`
  (hashes of the owner's title and copyright page captures) and gets `basis="possession"`.
  `restricted` (lending-only) and HathiTrust (`view_only`) are never downloaded. Never commit the
  text of an in-copyright item as a test fixture; use a synthetic item.
- Every model change needs an Alembic migration (`docs/migrations.md`). The empty-diff test in
  `tests/test_migrations.py` (`compare_metadata` against `Base.metadata`) enforces this: a model
  change with no matching migration fails that test. There is no `create_all` fallback anywhere.
- Every library-scoped query must filter by `library_id`; there is no global "all libraries" read.
- A non-member of a library always gets 404, never 403 — a library's existence is never revealed
  to someone who is not in it (`permissions.authorize`). 403 is only for a member whose role lacks
  the specific permission being checked.
- Roles and permissions are fixed in code (`permissions.py`), not configurable in the database; the
  `ROLE_PERMISSIONS` test in `tests/test_libraries.py` iterates `Permission` itself, so a new
  permission with no role coverage fails that test.
- `tests/conftest.py` already defines a fixture named `browser` (an httpx test double), which
  shadows pytest-playwright's own `browser`/`context`/`page` fixtures for the whole session.
  Playwright tests build their own page from `sync_playwright()` directly instead
  (`tests/test_libraries_e2e.py`); do not request pytest-playwright's `page` fixture here.
