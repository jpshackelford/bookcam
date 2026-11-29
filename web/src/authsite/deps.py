from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from .models import PersonalAccessToken, User
from .security.sessions import InvalidSession, read_session
from .services import tokens
from .state import AppState

SESSION_COOKIE_SECURE = "__Host-session"
SESSION_COOKIE_PLAIN = "session"


def app_state(request: Request) -> AppState:
    return request.app.state.authsite


def session_cookie_name(state: AppState) -> str:
    # The __Host- prefix needs Secure, so it is only usable over https.
    return SESSION_COOKIE_SECURE if state.settings.cookie_secure else SESSION_COOKIE_PLAIN


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    async with app_state(request).sessionmaker() as session:
        yield session


async def optional_session_user(
    request: Request, db: AsyncSession = Depends(get_db)
) -> User | None:
    state = app_state(request)
    raw = request.cookies.get(session_cookie_name(state))
    if not raw:
        return None
    try:
        claims = read_session(state.keyring, raw)
    except InvalidSession:
        return None
    user = await db.get(User, claims["sub"])
    if user is None or not user.is_active or user.session_version != claims["sv"]:
        return None
    return user


async def session_user(user: User | None = Depends(optional_session_user)) -> User:
    if user is None:
        raise HTTPException(401, "authentication required")
    return user


def check_origin(request: Request) -> None:
    """CSRF defence for cookie-authenticated, state-changing requests.

    Browsers always send `Origin` on cross-site POSTs; `Referer` is the fallback. A request with
    neither is rejected rather than trusted.
    """
    state = app_state(request)
    allowed = urlsplit(state.settings.base_url)
    source = request.headers.get("origin") or request.headers.get("referer")
    parsed = urlsplit(source) if source else None
    if not parsed or (parsed.scheme, parsed.netloc) != (allowed.scheme, allowed.netloc):
        raise HTTPException(403, "cross-site request rejected")


async def session_user_csrf(
    _: None = Depends(check_origin), user: User = Depends(session_user)
) -> User:
    return user


@dataclass
class PatAuth:
    token: PersonalAccessToken
    user: User


def pat_auth(scope: str):
    async def dependency(request: Request, db: AsyncSession = Depends(get_db)) -> PatAuth:
        header = request.headers.get("authorization", "")
        scheme, _, raw = header.partition(" ")
        if scheme.lower() != "bearer" or not raw:
            raise HTTPException(
                401, "bearer token required", headers={"WWW-Authenticate": "Bearer"}
            )
        found = await tokens.authenticate_pat(db, raw.strip())
        if found is None:
            raise HTTPException(
                401, "invalid or expired token", headers={"WWW-Authenticate": "Bearer"}
            )
        row, user = found
        if scope not in row.scopes:
            raise HTTPException(403, f"token lacks the '{scope}' scope")
        return PatAuth(row, user)

    return dependency


def login_redirect_url(request: Request) -> str:
    target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    return f"/login?next={quote(target, safe='')}"


async def admin_page_user(
    request: Request, user: User | None = Depends(optional_session_user)
) -> User:
    if user is None:
        raise HTTPException(303, headers={"Location": login_redirect_url(request)})
    if not user.is_admin:
        raise HTTPException(403, "administrator access required")
    return user


async def admin_user_csrf(
    _: None = Depends(check_origin), user: User = Depends(session_user)
) -> User:
    if not user.is_admin:
        raise HTTPException(403, "administrator access required")
    return user
