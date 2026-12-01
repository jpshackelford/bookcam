from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from ..deps import PatAuth, app_state, get_db, pat_auth, session_user, session_user_csrf
from ..models import Library, PersonalAccessToken, User
from ..permissions import Permission, authorize
from ..services import libraries, tokens
from ..services.libraries import InvalidLibraryRequest
from ..services.tokens import InvalidTokenRequest

router = APIRouter(prefix="/api")


class TokenOut(BaseModel):
    id: str
    name: str
    scopes: list[str]
    token_id: str
    created_at: datetime
    expires_at: datetime | None
    last_used_at: datetime | None
    revoked_at: datetime | None

    @classmethod
    def of(cls, row: PersonalAccessToken) -> "TokenOut":
        return cls.model_validate(row, from_attributes=True)


class TokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    scopes: list[str] = ["read"]
    expires_in_days: int | None = 30


class TokenCreated(TokenOut):
    token: str = Field(description="The full secret. It is shown only once.")


@router.get("/me")
async def me(auth: PatAuth = Depends(pat_auth("read"))):
    """Example resource for the client app: who owns this PAT?"""
    user = auth.user
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "token": {"id": auth.token.id, "name": auth.token.name, "scopes": auth.token.scopes},
    }


# Token management needs a browser session on purpose: a PAT cannot mint or revoke PATs.
@router.get("/tokens", response_model=list[TokenOut])
async def list_tokens(user: User = Depends(session_user), db: AsyncSession = Depends(get_db)):
    return [TokenOut.of(r) for r in await tokens.list_pats(db, user)]


@router.post("/tokens", response_model=TokenCreated, status_code=201)
async def create_token(
    body: TokenCreate,
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
    state=Depends(app_state),
):
    try:
        row, raw = await tokens.create_pat(
            db, user, body.name, body.scopes, body.expires_in_days, state.settings.pat_max_per_user
        )
    except InvalidTokenRequest as exc:
        raise HTTPException(422, str(exc)) from exc
    return TokenCreated(**TokenOut.of(row).model_dump(), token=raw)


@router.delete("/tokens/{pat_id}", status_code=204)
async def revoke_token(
    pat_id: str, user: User = Depends(session_user_csrf), db: AsyncSession = Depends(get_db)
):
    if not await tokens.revoke_pat(db, user, pat_id):
        raise HTTPException(404, "token not found")


class LibraryOut(BaseModel):
    id: str
    name: str
    created_by: str
    created_at: datetime
    role: str

    @classmethod
    def of(cls, row: Library, role: str) -> "LibraryOut":
        return cls(
            id=row.id,
            name=row.name,
            created_by=row.created_by,
            created_at=row.created_at,
            role=role,
        )


class LibraryCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


# Session-cookie auth only: PAT scoping to one library is issue #16.
@router.get("/libraries", response_model=list[LibraryOut])
async def list_libraries(user: User = Depends(session_user), db: AsyncSession = Depends(get_db)):
    return [LibraryOut.of(lib, role) for lib, role in await libraries.list_for_user(db, user)]


@router.post("/libraries", response_model=LibraryOut, status_code=201)
async def create_library(
    body: LibraryCreate,
    user: User = Depends(session_user_csrf),
    db: AsyncSession = Depends(get_db),
    state=Depends(app_state),
):
    try:
        library = await libraries.create_library(
            db, user, body.name, state.settings.library_max_per_user
        )
    except InvalidLibraryRequest as exc:
        raise HTTPException(422, str(exc)) from exc
    return LibraryOut.of(library, "owner")


@router.get("/libraries/{library_id}", response_model=LibraryOut)
async def get_library(
    library_id: str, user: User = Depends(session_user), db: AsyncSession = Depends(get_db)
):
    member = await authorize(db, user, library_id, Permission.LIBRARY_READ)
    library = await db.get(Library, library_id)
    return LibraryOut.of(library, member.role)
