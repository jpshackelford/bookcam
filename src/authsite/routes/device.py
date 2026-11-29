from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import (
    app_state,
    get_db,
    login_redirect_url,
    optional_session_user,
    session_user_csrf,
)
from ..models import User
from ..services import device
from ..web import error_page, render

router = APIRouter()

GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"


# --- Endpoints called by the CLI (no cookies, no CSRF) -------------------------------------------


@router.post("/oauth/device/code")
async def device_code(
    request: Request, client_name: str = Form(default="CLI"), db: AsyncSession = Depends(get_db)
):
    state = app_state(request)
    code, grant = await device.start(db, state.settings, client_name)
    base = state.settings.base_url
    return {
        "device_code": code,
        "user_code": grant.user_code,
        "verification_uri": f"{base}/device",
        "verification_uri_complete": f"{base}/device?user_code={grant.user_code}",
        "expires_in": state.settings.device_code_ttl_seconds,
        "interval": state.settings.device_poll_interval_seconds,
    }


@router.post("/oauth/device/token")
async def device_token(
    request: Request,
    grant_type: str = Form(),
    device_code: str = Form(),
    db: AsyncSession = Depends(get_db),
):
    if grant_type != GRANT_TYPE:
        return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)
    result = await device.poll(db, app_state(request).settings, device_code)
    headers = {"Cache-Control": "no-store", "Pragma": "no-cache"}
    if result.error:
        return JSONResponse({"error": result.error}, status_code=400, headers=headers)
    return JSONResponse(
        {
            "access_token": result.token,
            "token_type": "Bearer",
            "scope": " ".join(result.scopes or []),
        },
        headers=headers,
    )


# --- Pages used by the human in the browser ------------------------------------------------------


@router.get("/device")
async def device_page(
    request: Request, user_code: str = "", user: User | None = Depends(optional_session_user)
):
    if user is None:
        return RedirectResponse(login_redirect_url(request), status_code=303)
    return render(request, "device.html", user=user, user_code=user_code)


def _throttled(request: Request, user: User) -> bool:
    return not app_state(request).device_limiter.allow(user.id)


@router.post("/device/lookup")
async def device_lookup(
    request: Request,
    user_code: str = Form(),
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    if _throttled(request, user):
        return error_page(request, "Too many attempts. Wait a minute and try again.", 429)
    grant = await device.find_pending(db, user_code)
    if grant is None:
        return render(
            request,
            "device.html",
            400,
            user=user,
            user_code=user_code,
            problem="That code is wrong or has expired.",
        )
    return render(request, "device_confirm.html", user=user, grant=grant)


@router.post("/device/decide")
async def device_decide(
    request: Request,
    user_code: str = Form(),
    decision: str = Form(),
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    if decision not in ("approve", "deny"):
        raise HTTPException(422, "decision must be approve or deny")
    if _throttled(request, user):
        return error_page(request, "Too many attempts. Wait a minute and try again.", 429)
    grant = await device.find_pending(db, user_code)
    if grant is None or not await device.decide(db, grant, user, decision == "approve"):
        return error_page(request, "That code is wrong or has expired.")
    return render(request, "device_done.html", user=user, approved=decision == "approve")
