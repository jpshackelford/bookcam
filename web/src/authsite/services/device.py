"""OAuth 2.0 Device Authorization Grant (RFC 8628) that hands the CLI a PAT.

The PAT is minted at poll time, not at approval time, so its plaintext is never stored: only the
single poll that wins the `approved -> consumed` transition ever sees it.
"""

import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import Settings
from ..models import DeviceGrant, User
from ..security.misc import new_user_code, normalize_user_code, sha256_hex
from . import tokens

DEVICE_PAT_SCOPES = ["read", "write"]
DEVICE_PAT_DAYS = 90


@dataclass
class PollResult:
    error: str | None = None
    token: str | None = None
    scopes: list[str] | None = None


async def start(db: AsyncSession, settings: Settings, client_name: str) -> tuple[str, DeviceGrant]:
    device_code = secrets.token_urlsafe(32)
    for _ in range(5):
        grant = DeviceGrant(
            device_code_hash=sha256_hex(device_code),
            user_code=new_user_code(),
            client_name=client_name.strip()[:100] or "CLI",
            expires_at=datetime.now(UTC) + timedelta(seconds=settings.device_code_ttl_seconds),
        )
        db.add(grant)
        try:
            await db.commit()
            return device_code, grant
        except IntegrityError:  # user_code collision: retry with a new one
            await db.rollback()
    raise RuntimeError("could not allocate a user code")


async def find_pending(db: AsyncSession, raw_user_code: str) -> DeviceGrant | None:
    code = normalize_user_code(raw_user_code)
    if not code:
        return None
    grant = (
        await db.execute(select(DeviceGrant).where(DeviceGrant.user_code == code))
    ).scalar_one_or_none()
    if grant is None or grant.status != "pending" or grant.expires_at <= datetime.now(UTC):
        return None
    return grant


async def decide(db: AsyncSession, grant: DeviceGrant, user: User, approve: bool) -> bool:
    result = await db.execute(
        update(DeviceGrant)
        .where(DeviceGrant.id == grant.id, DeviceGrant.status == "pending")
        .values(status="approved" if approve else "denied", user_id=user.id)
    )
    await db.commit()
    return result.rowcount == 1


async def poll(db: AsyncSession, settings: Settings, device_code: str) -> PollResult:
    grant = (
        await db.execute(
            select(DeviceGrant).where(DeviceGrant.device_code_hash == sha256_hex(device_code))
        )
    ).scalar_one_or_none()
    now = datetime.now(UTC)
    if grant is None or grant.status == "consumed":
        return PollResult(error="invalid_grant")
    if grant.expires_at <= now:
        return PollResult(error="expired_token")
    if grant.status == "denied":
        return PollResult(error="access_denied")

    too_fast = (
        grant.last_polled_at is not None
        and (now - grant.last_polled_at).total_seconds() < settings.device_poll_interval_seconds
    )
    grant.last_polled_at = now
    if grant.status == "pending":
        await db.commit()
        return PollResult(error="slow_down" if too_fast else "authorization_pending")

    claimed = await db.execute(
        update(DeviceGrant)
        .where(DeviceGrant.id == grant.id, DeviceGrant.status == "approved")
        .values(status="consumed")
    )
    await db.commit()
    if claimed.rowcount != 1:
        return PollResult(error="invalid_grant")

    user = await db.get(User, grant.user_id)
    if user is None or not user.is_active:
        return PollResult(error="access_denied")
    try:
        row, token = await tokens.create_pat(
            db,
            user,
            f"CLI: {grant.client_name}",
            DEVICE_PAT_SCOPES,
            DEVICE_PAT_DAYS,
            settings.pat_max_per_user,
        )
    except tokens.InvalidTokenRequest:
        return PollResult(error="access_denied")
    return PollResult(token=token, scopes=row.scopes)
