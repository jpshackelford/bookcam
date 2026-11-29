# Plan: multi-provider login + personal access tokens (PATs)

## Goals

1. Users sign in to the website with Google, GitHub, or any generic OIDC provider.
2. A signed-in user can create, list, and revoke **PATs** from the website.
3. A **client app** (CLI) authenticates to the API with a PAT. It can also *obtain* one through a
   browser sign-in (OAuth 2.0 Device Authorization Grant, RFC 8628), so users never paste secrets.

## Architecture decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Model | **Direct** OAuth2/OIDC, no Keycloak | One less stateful service; small cookies; full control. |
| Backend | Python, FastAPI, async SQLAlchemy, `httpx` | Matches the stack in the design notes. |
| Browser auth | **BFF**: server-rendered pages + `HttpOnly` `SameSite=Lax` session cookie | No auth SDK in the browser, no tokens in JS. |
| Session | Compact JWT (`PyJWT`), `aud="session"`, `kid` header, `session_version` claim | Audience isolation, rotation, "log out everywhere". |
| Round-trip `state` | JWE (`joserfc`, pinned `dir` + `A256GCM`), carries next-URL, mode, nonce, PKCE verifier | Tamper-proof and confidential; no server-side state. |
| OIDC hardening | PKCE `S256`, `nonce`, `id_token` signature via JWKS, `iss`/`aud`/`exp` checks | Per hardening checklist. |
| GitHub | Plain OAuth2 (+PKCE) then `/user` and `/user/emails` (primary **verified** email) | GitHub is not an OIDC provider. |
| Identity model | `identities(provider, subject) -> user`; provider tokens are **not stored** | We only need identity; storing tokens adds risk with no use. |
| Account linking | **Never** auto-link by email. Linking is explicit, from a signed-in session, bound to the browser by a nonce cookie. | Email-based auto-link is a known account-takeover path. |
| PATs | `ahp_<id>_<secret>`; only a SHA-256 hash is stored; shown once; scopes, expiry, revoke, `last_used_at` | Secret has 256 bits of entropy, so a fast hash is correct; DB leak does not leak tokens. |
| PAT hygiene | PATs cannot manage PATs. Only a browser session can. | A stolen PAT cannot mint more PATs. |
| CSRF | `SameSite=Lax` + `Origin`/`Referer` check on unsafe, cookie-authenticated requests | Simple and robust; no token plumbing in forms. |
| Open redirect | `next` accepted only as a same-site relative path | Hardening checklist. |
| Client login | Device Authorization Grant (RFC 8628); PAT minted when the CLI polls after approval | Works with every IdP; CLI never sees IdP credentials. |

## Phases

- **Phase 1 (this change):** project scaffold, security primitives, Google/GitHub/generic OIDC,
  sessions, account linking, PAT API + UI, device flow, CLI, tests with a fake IdP.
- **Phase 2:** admin UI to configure providers in the DB (secrets encrypted at rest with the
  keyring-derived field key), email-domain allowlists, claim mapping, group-to-role mapping.
  **SSRF guard** on server-side fetch of admin-supplied discovery URLs (not needed while providers
  come from operator-controlled config).
- **Phase 3:** SAML 2.0 SP (`python3-saml`, `xmlsec`, `defusedxml`), SP metadata endpoint,
  IdP metadata import.
- **Phase 4:** optional local password provider (Argon2id) for bootstrapping, invite tokens,
  shared rate limiting (Redis) instead of the in-process limiter, audit log, PAT scopes per route.

## Known limitations of phase 1

- The device-code verification rate limiter is in-process. Run one worker or move it to Redis.
- Sessions are stateless JWTs (default 8 h). Revoke-all uses `users.session_version`.
- Schema is created with `create_all`. Add Alembic before the first production deploy.
