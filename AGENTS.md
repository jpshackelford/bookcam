# authsite

FastAPI + async SQLAlchemy site with Google/GitHub/OIDC login and PATs; `client/` is the CLI.
Plan and decisions: `docs/PLAN.md`. Run/usage: `README.md`.

## Commands

- `uv sync` then `uv run pytest` (tests need no network; `tests/fake_idp.py` is an in-process IdP)
- `uv run ruff check . && uv run ruff format --check .`
- Dev server: `uv run uvicorn authsite.main:app_factory --factory` (needs `.env`, see `.env.example`)

## Conventions that are easy to break

- Async SQLAlchemy forbids lazy loads: relationships read after a query use `lazy="joined"/"selectin"`.
- Never merge accounts by email; linking is explicit (`routes/auth.py`).
- Cookie-authenticated unsafe requests must depend on `check_origin` (`session_user_csrf`).
- Token management routes use the session cookie only; never accept a PAT there.
- Secrets in `.env`/DB are never logged or returned; PAT plaintext exists only in the create response.
- Tests that target a security check should be mutation-checked: break the check, see a test fail.
