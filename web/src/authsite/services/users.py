from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Identity, User
from ..providers.base import ExternalIdentity


class LinkConflict(Exception):
    """The external identity already belongs to another account."""


class LastIdentity(Exception):
    """Refusing to remove the only way to sign in."""


async def _find_identity(db: AsyncSession, provider: str, subject: str) -> Identity | None:
    stmt = select(Identity).where(Identity.provider == provider, Identity.subject == subject)
    return (await db.execute(stmt)).scalar_one_or_none()


def _verified_email(ext: ExternalIdentity) -> str | None:
    return ext.email if ext.email_verified else None


async def login_or_register(db: AsyncSession, provider: str, ext: ExternalIdentity) -> User:
    """Finds the user for (provider, subject) or creates a new one. Never merges by email."""
    identity = await _find_identity(db, provider, ext.subject)
    if identity is not None:
        identity.last_login_at = datetime.now(UTC)
        identity.email = _verified_email(ext) or identity.email
        await db.commit()
        return identity.user

    user = User(email=_verified_email(ext), name=ext.name, avatar_url=ext.avatar_url)
    user.identities.append(
        Identity(provider=provider, subject=ext.subject, email=_verified_email(ext))
    )
    db.add(user)
    await db.commit()
    return user


async def link_identity(
    db: AsyncSession, user: User, provider: str, ext: ExternalIdentity
) -> Identity:
    existing = await _find_identity(db, provider, ext.subject)
    if existing is not None:
        if existing.user_id != user.id:
            raise LinkConflict
        return existing
    identity = Identity(
        user_id=user.id, provider=provider, subject=ext.subject, email=_verified_email(ext)
    )
    db.add(identity)
    await db.commit()
    return identity


async def unlink_identity(db: AsyncSession, user: User, identity_id: str) -> bool:
    identity = next((i for i in user.identities if i.id == identity_id), None)
    if identity is None:
        return False
    if len(user.identities) <= 1:
        raise LastIdentity
    await db.delete(identity)
    await db.commit()
    return True
