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
| PATs | `bcam_<id>_<secret>`; only a SHA-256 hash is stored; shown once; scopes, expiry, revoke, `last_used_at` | Secret has 256 bits of entropy, so a fast hash is correct; DB leak does not leak tokens. |
| PAT hygiene | PATs cannot manage PATs. Only a browser session can. | A stolen PAT cannot mint more PATs. |
| CSRF | `SameSite=Lax` + `Origin`/`Referer` check on unsafe, cookie-authenticated requests | Simple and robust; no token plumbing in forms. |
| Open redirect | `next` accepted only as a same-site relative path | Hardening checklist. |
| Client login | Device Authorization Grant (RFC 8628); PAT minted when the CLI polls after approval | Works with every IdP; CLI never sees IdP credentials. |

## Phases

- **Phase 1 (done):** project scaffold, security primitives, Google/GitHub/generic OIDC,
  sessions, account linking, PAT API + UI, device flow, CLI, tests with a fake IdP.
- **Phase 2 (done):** admin UI for providers, stored in the database. See "Phase 2 design".
- **Phase 3:** optional local password provider (Argon2id) for bootstrapping, invite tokens,
  shared rate limiting (Redis) instead of the in-process limiter, PAT scopes per route,
  claim mapping and group-to-role mapping, an admin page for users, Alembic migrations.

SAML is out of scope: the project does not need it.

## Phase 2 design

| Topic | Decision | Why |
| --- | --- | --- |
| Where providers live | Environment providers (bootstrap, read-only in the UI) plus `auth_providers` rows. The environment wins on an id clash. | You need one provider to sign in before you can open the admin UI. |
| Freshness | The registry reads the database on each use and rebuilds a provider only when its config fingerprint changes. | Changes apply at once on every worker; discovery/JWKS caches survive between requests. |
| Secrets | Client secrets are encrypted with a key derived from the keyring (JWE, `dir` + `A256GCM`), never rendered, never logged, never put in audit details. | Rotation works like the session keys: new key first, old keys decrypt. |
| Who is admin | `users.is_admin`, granted only by `python -m bookcam_server.manage grant-admin`. | Never trust an email address that a provider asserts. |
| New providers | Created **disabled**. Test the connection, then enable. | A typo cannot break sign-in. |
| SSRF | Database providers fetch through `GuardedClient`: https only, resolve once, refuse unless every address is public, connect to that IP with the original Host and TLS name, `Connection: close`, no redirects, 1 MiB cap on the decoded body. Environment providers are operator-trusted and skip it. | Admin-supplied URLs are fetched by the server. Pinning the IP closes DNS rebinding. `Connection: close` stops a TLS connection verified for host A being reused for host B on the same IP. |
| Lock-out rules | Cannot disable or delete the last enabled provider. Cannot delete a provider people have signed in with (disable it). | An admin mistake must not lock everyone out. |
| Domain allowlist | Per provider. Needs a *verified* email in a listed domain; subdomains are not implied. Applies to sign-in and linking. | Limits who can use a shared IdP such as Google. |
| Audit | `audit_events` records create, update (field names only), enable, disable, delete, test. | Changes to sign-in are security relevant. |

Not done in phase 2: claim and group mapping (needs a role model first), and SAML (dropped).

## Known limitations

- The device-code verification rate limiter is in-process. Run one worker or move it to Redis.
- Sessions are stateless JWTs (default 8 h). Revoke-all uses `users.session_version`.
- Schema is created with `create_all`, which does not alter existing tables. Phase 2 added
  `users.is_admin`, so delete a phase 1 development database or add the column by hand. Add Alembic
  before the first production deploy.
