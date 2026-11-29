import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import AuditEvent, User

log = logging.getLogger("authsite.audit")


def record(
    db: AsyncSession,
    actor: User,
    action: str,
    target: str | None = None,
    detail: dict | None = None,
) -> None:
    """Adds an event to the session; the caller commits it together with the change itself.

    `detail` must never contain secret values, only names of what changed.
    """
    label = actor.email or actor.name or actor.id
    db.add(
        AuditEvent(
            actor_id=actor.id, actor_label=label, action=action, target=target, detail=detail or {}
        )
    )
    log.info("%s by %s target=%s detail=%s", action, label, target, detail or {})


async def recent(db: AsyncSession, limit: int = 100) -> list[AuditEvent]:
    stmt = select(AuditEvent).order_by(AuditEvent.id.desc()).limit(limit)
    return list((await db.execute(stmt)).scalars())
