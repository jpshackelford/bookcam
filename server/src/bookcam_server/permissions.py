"""Fixed, in-code roles and permissions for libraries. See issue #5's permission table.

The database stores only a role name (`LibraryMember.role`); the mapping from role to
permissions lives here, never in the database, so a role can never be edited to hold an
unintended permission.
"""

from enum import StrEnum

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import LibraryMember, User


class Permission(StrEnum):
    LIBRARY_READ = "library:read"
    CAPTURES_WRITE = "captures:write"
    BOOKS_WRITE = "books:write"
    BOOKS_DELETE = "books:delete"
    REFINE_RUN = "refine:run"
    MEMBERS_MANAGE = "members:manage"
    LIBRARY_SETTINGS = "library:settings"
    LIBRARY_DELETE = "library:delete"
    ACTIVITY_READ = "activity:read"


_VIEWER = frozenset({Permission.LIBRARY_READ})
_WRITER = _VIEWER | frozenset(
    {
        Permission.CAPTURES_WRITE,
        Permission.BOOKS_WRITE,
        Permission.BOOKS_DELETE,
        Permission.REFINE_RUN,
    }
)
_OWNER = _WRITER | frozenset(
    {
        Permission.MEMBERS_MANAGE,
        Permission.LIBRARY_SETTINGS,
        Permission.LIBRARY_DELETE,
        Permission.ACTIVITY_READ,
    }
)

ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    "viewer": _VIEWER,
    "writer": _WRITER,
    "owner": _OWNER,
}


async def authorize(
    db: AsyncSession, user: User, library_id: str, permission: Permission
) -> LibraryMember:
    """Looks up the caller's membership row and checks `permission` against their role.

    A non-member gets 404, never 403, so a library's existence is never revealed to
    someone who is not in it (see issue #5's conventions).
    """
    member = (
        await db.execute(
            select(LibraryMember).where(
                LibraryMember.library_id == library_id, LibraryMember.user_id == user.id
            )
        )
    ).scalar_one_or_none()
    if member is None:
        raise HTTPException(404, "library not found")
    if permission not in ROLE_PERMISSIONS[member.role]:
        raise HTTPException(403, f"role '{member.role}' lacks the '{permission}' permission")
    return member
