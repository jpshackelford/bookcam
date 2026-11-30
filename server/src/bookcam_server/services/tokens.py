from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import PersonalAccessToken, User
from ..security import pat

_LAST_USED_RESOLUTION = timedelta(minutes=1)
MAX_LIFETIME_DAYS = 365


class InvalidTokenRequest(ValueError):
    pass


async def create_pat(
    db: AsyncSession,
    user: User,
    name: str,
    scopes: list[str],
    expires_in_days: int | None,
    max_per_user: int,
) -> tuple[PersonalAccessToken, str]:
    name = name.strip()
    if not 1 <= len(name) <= 100:
        raise InvalidTokenRequest("name must be 1-100 characters")
    scopes = sorted(set(scopes))
    if not scopes or not set(scopes) <= set(pat.SCOPES):
        raise InvalidTokenRequest(f"scopes must be a non-empty subset of {list(pat.SCOPES)}")
    if expires_in_days is not None and not 1 <= expires_in_days <= MAX_LIFETIME_DAYS:
        raise InvalidTokenRequest(f"expiry must be 1-{MAX_LIFETIME_DAYS} days")

    active = await db.scalar(
        select(func.count())
        .select_from(PersonalAccessToken)
        .where(PersonalAccessToken.user_id == user.id, PersonalAccessToken.revoked_at.is_(None))
    )
    if (active or 0) >= max_per_user:
        raise InvalidTokenRequest("too many active tokens; revoke one first")

    token, token_id, token_hash = pat.generate()
    row = PersonalAccessToken(
        user_id=user.id,
        name=name,
        token_id=token_id,
        token_hash=token_hash,
        scopes=scopes,
        expires_at=(
            datetime.now(UTC) + timedelta(days=expires_in_days) if expires_in_days else None
        ),
    )
    db.add(row)
    await db.commit()
    return row, token


async def list_pats(db: AsyncSession, user: User) -> list[PersonalAccessToken]:
    stmt = (
        select(PersonalAccessToken)
        .where(PersonalAccessToken.user_id == user.id)
        .order_by(PersonalAccessToken.created_at.desc())
    )
    return list((await db.execute(stmt)).scalars())


async def revoke_pat(db: AsyncSession, user: User, pat_id: str) -> bool:
    row = await db.get(PersonalAccessToken, pat_id)
    if row is None or row.user_id != user.id:
        return False
    if row.revoked_at is None:
        row.revoked_at = datetime.now(UTC)
        await db.commit()
    return True


def is_active(row: PersonalAccessToken, now: datetime | None = None) -> bool:
    now = now or datetime.now(UTC)
    return row.revoked_at is None and (row.expires_at is None or row.expires_at > now)


async def authenticate_pat(db: AsyncSession, raw: str) -> tuple[PersonalAccessToken, User] | None:
    token_id = pat.parse_token_id(raw)
    if token_id is None:
        return None
    row = (
        await db.execute(
            select(PersonalAccessToken).where(PersonalAccessToken.token_id == token_id)
        )
    ).scalar_one_or_none()
    if row is None or not pat.matches(raw, row.token_hash):
        return None
    now = datetime.now(UTC)
    if not is_active(row, now) or not row.user.is_active:
        return None
    if row.last_used_at is None or now - row.last_used_at > _LAST_USED_RESOLUTION:
        row.last_used_at = now
        await db.commit()
    return row, row.user
