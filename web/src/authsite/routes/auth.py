import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import (
    app_state,
    check_origin,
    get_db,
    optional_session_user,
    session_cookie_name,
    session_user_csrf,
)
from ..models import User
from ..providers.base import ExternalIdentity, ProviderError
from ..security.misc import pkce_pair, safe_next, sha256_hex
from ..security.sessions import issue_session
from ..security.state import InvalidState, open_state, seal_state
from ..services import users
from ..state import AppState
from ..web import error_page

log = logging.getLogger(__name__)
router = APIRouter()

BINDING_COOKIE = "oauth_binding"


def domain_allowed(allowed: list[str], identity: ExternalIdentity) -> bool:
    """Empty allowlist: everyone. Otherwise a *verified* email in a listed domain is required."""
    if not allowed:
        return True
    if not identity.email or not identity.email_verified:
        return False
    return identity.email.rpartition("@")[2].lower() in allowed


def _redirect_uri(state: AppState, provider_id: str) -> str:
    return f"{state.settings.base_url}/auth/{provider_id}/callback"


def set_session_cookie(response: Response, state: AppState, user: User) -> None:
    ttl = state.settings.session_ttl_seconds
    token = issue_session(state.keyring, user.id, user.session_version, ttl)
    response.set_cookie(
        session_cookie_name(state),
        token,
        max_age=ttl,
        httponly=True,
        secure=state.settings.cookie_secure,
        samesite="lax",
        path="/",
    )


async def _begin(
    request: Request,
    db: AsyncSession,
    provider_id: str,
    mode: str,
    next_url: str | None,
    user_id: str | None,
) -> Response:
    state = app_state(request)
    provider = await state.providers.get(db, provider_id)
    if provider is None:
        raise HTTPException(404, "unknown provider")

    verifier, challenge = pkce_pair()
    nonce = secrets.token_urlsafe(24)
    binding = secrets.token_urlsafe(24)
    sealed = seal_state(
        state.keyring,
        {
            "p": provider_id,
            "m": mode,
            "n": safe_next(next_url, "/account" if mode == "link" else "/"),
            "nonce": nonce,
            "v": verifier,
            "b": sha256_hex(binding),
            "u": user_id,
        },
    )
    try:
        url = await provider.authorization_url(
            _redirect_uri(state, provider_id), sealed, challenge, nonce
        )
    except ProviderError:
        log.exception("could not start login with %s", provider_id)
        return error_page(request, "The sign-in provider is unavailable. Try again later.", 502)
    response = RedirectResponse(url, status_code=303)
    response.set_cookie(
        BINDING_COOKIE,
        binding,
        max_age=state.settings.state_ttl_seconds,
        httponly=True,
        secure=state.settings.cookie_secure,
        samesite="lax",
        path="/auth",
    )
    return response


@router.get("/auth/{provider_id}/login")
async def login(
    request: Request,
    provider_id: str,
    next: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    return await _begin(request, db, provider_id, "login", next, None)


@router.get("/auth/{provider_id}/link")
async def link(
    request: Request,
    provider_id: str,
    user: User | None = Depends(optional_session_user),
    db: AsyncSession = Depends(get_db),
):
    if user is None:
        return RedirectResponse("/login?next=/account", status_code=303)
    return await _begin(request, db, provider_id, "link", "/account", user.id)


@router.get("/auth/{provider_id}/callback")
async def callback(
    request: Request,
    provider_id: str,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(optional_session_user),
):
    app = app_state(request)
    provider = await app.providers.get(db, provider_id)
    if provider is None:
        raise HTTPException(404, "unknown provider")
    if error or not code or not state:
        return error_page(request, "Sign-in was cancelled or rejected by the provider.")

    try:
        flow = open_state(app.keyring, state, app.settings.state_ttl_seconds)
    except InvalidState:
        return error_page(request, "This sign-in link is invalid or has expired. Start again.")

    binding = request.cookies.get(BINDING_COOKIE, "")
    if flow["p"] != provider_id or not binding or sha256_hex(binding) != flow["b"]:
        return error_page(request, "This sign-in was not started in this browser. Start again.")

    try:
        identity = await provider.complete(
            code, _redirect_uri(app, provider_id), flow["v"], flow["nonce"]
        )
    except ProviderError:
        log.exception("login with %s failed", provider_id)
        return error_page(request, "The provider could not verify your sign-in.", 401)

    if not domain_allowed(provider.config.allowed_email_domains, identity):
        return error_page(request, "Your email address is not allowed to sign in here.", 403)

    if flow["m"] == "link":
        if current_user is None or current_user.id != flow["u"]:
            return error_page(request, "Your session changed during linking. Start again.", 403)
        try:
            await users.link_identity(db, current_user, provider_id, identity)
        except users.LinkConflict:
            return error_page(request, "That account is already linked to a different user.", 409)
        response = RedirectResponse(flow["n"], status_code=303)
    else:
        user = await users.login_or_register(db, provider_id, identity)
        if not user.is_active:
            return error_page(request, "This account is disabled.", 403)
        response = RedirectResponse(flow["n"], status_code=303)
        set_session_cookie(response, app, user)

    response.delete_cookie(BINDING_COOKIE, path="/auth")
    return response


@router.post("/logout")
async def logout(request: Request, _: None = Depends(check_origin)):
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(session_cookie_name(app_state(request)), path="/")
    return response


@router.post("/account/sign-out-everywhere")
async def sign_out_everywhere(
    request: Request,
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    db_user = await db.get(User, user.id)
    db_user.session_version += 1  # type: ignore[union-attr]
    await db.commit()
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(session_cookie_name(app_state(request)), path="/")
    return response


@router.post("/account/identities/{identity_id}/unlink")
async def unlink(
    request: Request,
    identity_id: str,
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    db_user = await db.get(User, user.id)
    try:
        found = await users.unlink_identity(db, db_user, identity_id)  # type: ignore[arg-type]
    except users.LastIdentity:
        return error_page(request, "You cannot remove your only sign-in method.", 409)
    if not found:
        raise HTTPException(404, "identity not found")
    return RedirectResponse("/account", status_code=303)
