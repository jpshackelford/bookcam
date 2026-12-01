# bookcam server

FastAPI + async SQLAlchemy site with Google/GitHub/OIDC login and PATs; `client/` is the CLI.
Plan and decisions: `docs/PLAN.md`. Run/usage: `README.md`.

## Commands

- `uv sync` then `uv run pytest` (tests need no network; `tests/fake_idp.py` is an in-process IdP)
- `uv run ruff check . && uv run ruff format --check .`
- Dev server: `uv run uvicorn bookcam_server.main:app_factory --factory` (needs `.env`, see `.env.example`)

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
- Every model change needs an Alembic migration (`docs/migrations.md`). The empty-diff test in
  `tests/test_migrations.py` (`compare_metadata` against `Base.metadata`) enforces this: a model
  change with no matching migration fails that test. There is no `create_all` fallback anywhere.
