from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import (
    app_state,
    get_db,
    login_redirect_url,
    optional_session_user,
    session_user_csrf,
)
from ..models import User
from ..security.misc import safe_next
from ..security.pat import SCOPES
from ..services import tokens
from ..web import error_page, render

router = APIRouter()


@router.get("/")
async def index(request: Request, user: User | None = Depends(optional_session_user)):
    return render(request, "index.html", user=user)


@router.get("/login")
async def login_page(
    request: Request,
    next: str | None = None,
    user: User | None = Depends(optional_session_user),
    db: AsyncSession = Depends(get_db),
):
    target = safe_next(next)
    if user is not None:
        return RedirectResponse(target, status_code=303)
    providers = [(p.id, p.name) for p in await app_state(request).providers.enabled(db)]
    return render(request, "login.html", providers=providers, next=target)


async def _account_page(
    request: Request,
    user: User,
    db: AsyncSession,
    new_token: str | None = None,
    problem: str | None = None,
    status_code: int = 200,
):
    state = app_state(request)
    linked = {i.provider for i in user.identities}
    configs = await state.providers.configs(db)
    names = {c.id: c.name for c in configs}
    enabled = {c.id for c in configs if c.enabled}
    return render(
        request,
        "account.html",
        status_code,
        user=user,
        identities=[(i, names.get(i.provider, i.provider)) for i in user.identities],
        linkable=[(pid, n) for pid, n in names.items() if pid in enabled and pid not in linked],
        pats=await tokens.list_pats(db, user),
        is_active=tokens.is_active,
        scopes=SCOPES,
        new_token=new_token,
        problem=problem,
    )


@router.get("/account")
async def account(
    request: Request,
    user: User | None = Depends(optional_session_user),
    db: AsyncSession = Depends(get_db),
):
    if user is None:
        return RedirectResponse(login_redirect_url(request), status_code=303)
    return await _account_page(request, user, db)


@router.post("/account/tokens")
async def create_token(
    request: Request,
    name: str = Form(),
    scopes: list[str] = Form(default=[]),
    expires_in_days: str = Form(default="30"),
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    days = int(expires_in_days) if expires_in_days.isdigit() else None
    try:
        _, raw = await tokens.create_pat(
            db, user, name, scopes, days, app_state(request).settings.pat_max_per_user
        )
    except tokens.InvalidTokenRequest as exc:
        return await _account_page(request, user, db, problem=str(exc), status_code=422)
    return await _account_page(request, user, db, new_token=raw)


@router.post("/account/tokens/{pat_id}/revoke")
async def revoke_token(
    request: Request,
    pat_id: str,
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    if not await tokens.revoke_pat(db, user, pat_id):
        return error_page(request, "Token not found.", 404)
    return RedirectResponse("/account", status_code=303)
