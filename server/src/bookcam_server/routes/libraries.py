from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import app_state, get_db, login_redirect_url, optional_session_user, session_user_csrf
from ..models import Library, User
from ..permissions import Permission, authorize
from ..services import libraries
from ..web import render

router = APIRouter()


async def _libraries_page(
    request: Request,
    user: User,
    db: AsyncSession,
    problem: str | None = None,
    status_code: int = 200,
):
    return render(
        request,
        "libraries.html",
        status_code,
        user=user,
        libraries=await libraries.list_for_user(db, user),
        problem=problem,
    )


@router.get("/libraries")
async def libraries_page(
    request: Request,
    user: User | None = Depends(optional_session_user),
    db: AsyncSession = Depends(get_db),
):
    if user is None:
        return RedirectResponse(login_redirect_url(request), status_code=303)
    return await _libraries_page(request, user, db)


@router.post("/libraries")
async def create_library(
    request: Request,
    name: str = Form(),
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
):
    max_per_user = app_state(request).settings.library_max_per_user
    try:
        await libraries.create_library(db, user, name, max_per_user)
    except libraries.InvalidLibraryRequest as exc:
        return await _libraries_page(request, user, db, problem=str(exc), status_code=422)
    return await _libraries_page(request, user, db)


@router.get("/libraries/{library_id}")
async def library_detail_page(
    request: Request,
    library_id: str,
    user: User | None = Depends(optional_session_user),
    db: AsyncSession = Depends(get_db),
):
    if user is None:
        return RedirectResponse(login_redirect_url(request), status_code=303)
    member = await authorize(db, user, library_id, Permission.LIBRARY_READ)
    library = await db.get(Library, library_id)
    return render(request, "library.html", user=user, library=library, role=member.role)
