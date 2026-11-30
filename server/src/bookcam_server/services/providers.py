import re
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import AuthProvider, Identity, User
from ..providers.registry import ProviderRegistry
from ..security import fieldcrypt
from ..security.keys import Keyring
from ..security.ssrf import BlockedURL, check_url_syntax
from . import audit

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,31}$")
_SCOPE = re.compile(r"^[A-Za-z0-9_:./-]{1,100}$")
_DOMAIN = re.compile(r"^(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")
_URL_FIELDS = ("issuer", "authorization_url", "token_url", "api_base_url")
_EDITABLE = (
    "name", "client_id", "issuer", "authorization_url", "token_url", "api_base_url",
    "scopes", "allowed_email_domains",
)  # fmt: skip


class InvalidProvider(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class Refused(Exception):
    """A safety rule blocks the change. The message is safe to show to an admin."""


@dataclass
class ProviderForm:
    id: str = ""
    kind: str = "oidc"
    name: str = ""
    client_id: str = ""
    client_secret: str = ""
    issuer: str = ""
    authorization_url: str = ""
    token_url: str = ""
    api_base_url: str = ""
    scopes: str = ""
    allowed_email_domains: str = ""


def _words(value: str) -> list[str]:
    return [w for w in re.split(r"[\s,]+", value.strip()) if w]


def clean(form: ProviderForm, *, creating: bool, taken_ids: set[str]) -> dict:
    """Validates admin input. Returns column values; raises InvalidProvider with every problem."""
    errors: list[str] = []
    out: dict = {"kind": form.kind}

    if creating:
        if not _ID.match(form.id):
            errors.append("Id must be 2-32 characters: lower-case letters, digits, hyphens.")
        elif form.id in taken_ids:
            errors.append("That id is already in use.")
        out["id"] = form.id
    if form.kind not in ("oidc", "github"):
        errors.append("Type must be oidc or github.")

    out["name"] = form.name.strip()
    if not 1 <= len(out["name"]) <= 100:
        errors.append("Display name must be 1-100 characters.")
    out["client_id"] = form.client_id.strip()
    if not 1 <= len(out["client_id"]) <= 500:
        errors.append("Client id is required.")
    secret = form.client_secret.strip()
    if creating and not secret:
        errors.append("Client secret is required.")
    if len(secret) > 2000:
        errors.append("Client secret is too long.")
    out["client_secret"] = secret or None

    allowed_fields = {
        "oidc": ("issuer",),
        "github": ("authorization_url", "token_url", "api_base_url"),
    }
    for field in _URL_FIELDS:
        value = getattr(form, field).strip()
        if value and field not in allowed_fields.get(form.kind, ()):
            errors.append(f"{field} does not apply to {form.kind} providers.")
            value = ""
        if value:
            try:
                check_url_syntax(value)
            except BlockedURL as exc:
                errors.append(f"{field}: {exc}.")
        out[field] = value or None
    if form.kind == "oidc" and not out.get("issuer"):
        errors.append("Issuer is required for OIDC providers.")

    scopes = _words(form.scopes)
    if any(not _SCOPE.match(s) for s in scopes):
        errors.append("Scopes may contain only letters, digits and _ : . / -")
    if form.kind == "oidc" and scopes and "openid" not in scopes:
        errors.append("OIDC scopes must include 'openid'.")
    out["scopes"] = scopes or None

    domains = [d.lstrip("@").lower() for d in _words(form.allowed_email_domains)]
    bad = [d for d in domains if not _DOMAIN.match(d)]
    if bad:
        errors.append(f"Not a valid email domain: {', '.join(bad[:3])}")
    out["allowed_email_domains"] = list(dict.fromkeys(domains))

    if errors:
        raise InvalidProvider(errors)
    return out


async def _count_identities(db: AsyncSession, provider_id: str) -> int:
    stmt = select(func.count()).select_from(Identity).where(Identity.provider == provider_id)
    return (await db.scalar(stmt)) or 0


async def identity_counts(db: AsyncSession) -> dict[str, int]:
    rows = await db.execute(select(Identity.provider, func.count()).group_by(Identity.provider))
    return {provider: count for provider, count in rows}


async def create(db: AsyncSession, keyring: Keyring, actor: User, values: dict) -> AuthProvider:
    secret = values.pop("client_secret")
    row = AuthProvider(
        **values,
        client_secret_encrypted=fieldcrypt.encrypt(keyring, secret),
        enabled=False,  # test the connection first, then enable
    )
    db.add(row)
    audit.record(db, actor, "provider.create", row.id, {"kind": row.kind, "issuer": row.issuer})
    await db.commit()
    return row


async def update(
    db: AsyncSession, keyring: Keyring, actor: User, row: AuthProvider, values: dict
) -> list[str]:
    """Returns the names of the fields that changed (never their values)."""
    secret = values.pop("client_secret")
    changed = []
    for field in _EDITABLE:
        if getattr(row, field) != values.get(field):
            setattr(row, field, values.get(field))
            changed.append(field)
    if secret:
        row.client_secret_encrypted = fieldcrypt.encrypt(keyring, secret)
        changed.append("client_secret")
    if changed:
        audit.record(db, actor, "provider.update", row.id, {"changed": changed})
        await db.commit()
    return changed


async def _other_enabled(db: AsyncSession, registry: ProviderRegistry, provider_id: str) -> int:
    return len([c for c in await registry.enabled(db) if c.id != provider_id])


async def set_enabled(
    db: AsyncSession, registry: ProviderRegistry, actor: User, row: AuthProvider, enabled: bool
) -> None:
    if not enabled and await _other_enabled(db, registry, row.id) == 0:
        raise Refused("This is the only enabled provider. Disabling it would lock everyone out.")
    if row.enabled != enabled:
        row.enabled = enabled
        audit.record(db, actor, "provider.enable" if enabled else "provider.disable", row.id)
        await db.commit()


async def delete(
    db: AsyncSession, registry: ProviderRegistry, actor: User, row: AuthProvider
) -> None:
    if (n := await _count_identities(db, row.id)) > 0:
        raise Refused(
            f"{n} sign-in(s) use this provider; deleting it would lock those users out. "
            "Disable it instead."
        )
    if row.enabled and await _other_enabled(db, registry, row.id) == 0:
        raise Refused("This is the only enabled provider. Deleting it would lock everyone out.")
    audit.record(db, actor, "provider.delete", row.id)
    await db.delete(row)
    await db.commit()
