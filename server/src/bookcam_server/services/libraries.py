from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Library, LibraryMember, User
from . import audit


class InvalidLibraryRequest(ValueError):
    pass


async def create_library(db: AsyncSession, user: User, name: str, max_per_user: int) -> Library:
    name = name.strip()
    if not 1 <= len(name) <= 200:
        raise InvalidLibraryRequest("name must be 1-200 characters")

    owned = await db.scalar(
        select(func.count())
        .select_from(LibraryMember)
        .where(LibraryMember.user_id == user.id, LibraryMember.role == "owner")
    )
    if (owned or 0) >= max_per_user:
        raise InvalidLibraryRequest("too many libraries; delete one first")

    library = Library(name=name, created_by=user.id)
    db.add(library)
    await db.flush()
    db.add(LibraryMember(library_id=library.id, user_id=user.id, role="owner"))
    audit.record(db, user, "library.create", target=library.id, detail={"name": name})
    await db.commit()
    return library


async def list_for_user(db: AsyncSession, user: User) -> list[tuple[Library, str]]:
    stmt = (
        select(Library, LibraryMember.role)
        .join(LibraryMember, LibraryMember.library_id == Library.id)
        .where(LibraryMember.user_id == user.id)
        .order_by(Library.created_at)
    )
    return [(library, role) for library, role in (await db.execute(stmt)).all()]
