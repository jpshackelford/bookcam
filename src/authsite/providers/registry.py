from httpx import AsyncClient

from ..config import Settings
from .github import GitHubProvider
from .oidc import OIDCProvider

AnyProvider = OIDCProvider | GitHubProvider


def build_providers(settings: Settings, http: AsyncClient) -> dict[str, AnyProvider]:
    providers: dict[str, AnyProvider] = {}
    for cfg in settings.all_providers():
        providers[cfg.id] = (
            GitHubProvider(cfg, http) if cfg.kind == "github" else OIDCProvider(cfg, http)
        )
    return providers
