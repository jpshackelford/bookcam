import hashlib
import logging

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import ProviderConfig, Settings
from ..models import AuthProvider
from ..security import fieldcrypt
from ..security.keys import Keyring
from ..security.ssrf import GuardedClient, Resolver, system_resolver
from .github import GitHubProvider
from .oidc import OIDCProvider

log = logging.getLogger(__name__)

AnyProvider = OIDCProvider | GitHubProvider


def row_to_config(row: AuthProvider, keyring: Keyring) -> ProviderConfig:
    return ProviderConfig(
        id=row.id,
        kind=row.kind,  # type: ignore[arg-type]
        name=row.name,
        client_id=row.client_id,
        client_secret=fieldcrypt.decrypt(keyring, row.client_secret_encrypted),
        issuer=row.issuer,
        scopes=row.scopes,
        authorization_url=row.authorization_url,
        token_url=row.token_url,
        api_base_url=row.api_base_url,
        enabled=row.enabled,
        allowed_email_domains=row.allowed_email_domains or [],
        source="db",
    )


class ProviderRegistry:
    """Providers from the environment (trusted, bootstrap) plus the database (admin-managed).

    The database is read on each use, so admin changes apply at once on every worker. Provider
    objects, with their discovery/JWKS caches, are reused until their configuration changes.
    Database providers fetch through `GuardedClient`; environment providers are operator-trusted.
    """

    def __init__(
        self,
        settings: Settings,
        keyring: Keyring,
        http: AsyncClient,
        resolver: Resolver = system_resolver,
    ):
        self._env = settings.all_providers()
        self._keyring = keyring
        self._http = http
        self._guarded = GuardedClient(http, resolver)
        self._cache: dict[str, tuple[str, AnyProvider]] = {}

    @property
    def env_configs(self) -> list[ProviderConfig]:
        return list(self._env)

    @property
    def guarded_http(self) -> GuardedClient:
        return self._guarded

    async def configs(self, db: AsyncSession) -> list[ProviderConfig]:
        found = list(self._env)
        env_ids = {c.id for c in found}
        for row in (await db.execute(select(AuthProvider).order_by(AuthProvider.id))).scalars():
            if row.id in env_ids:
                continue  # the environment wins; the admin UI refuses to create these anyway
            try:
                found.append(row_to_config(row, self._keyring))
            except fieldcrypt.DecryptionError:
                log.error("cannot decrypt the secret of provider %s; skipping it", row.id)
        return found

    async def enabled(self, db: AsyncSession) -> list[ProviderConfig]:
        return [c for c in await self.configs(db) if c.enabled]

    async def get(self, db: AsyncSession, provider_id: str) -> AnyProvider | None:
        config = next((c for c in await self.enabled(db) if c.id == provider_id), None)
        return None if config is None else self.build(config)

    def build(self, config: ProviderConfig) -> AnyProvider:
        fingerprint = hashlib.sha256(config.model_dump_json().encode()).hexdigest()
        cached = self._cache.get(config.id)
        if cached and cached[0] == fingerprint:
            return cached[1]
        http = self._guarded if config.source == "db" else self._http
        provider: AnyProvider = (
            GitHubProvider(config, http) if config.kind == "github" else OIDCProvider(config, http)
        )
        self._cache[config.id] = (fingerprint, provider)
        return provider
