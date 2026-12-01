from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    kind: Literal["oidc", "github"]
    name: str
    client_id: str
    client_secret: str
    issuer: str | None = None
    scopes: list[str] | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    api_base_url: str | None = None
    enabled: bool = True
    allowed_email_domains: list[str] = []
    source: Literal["env", "db"] = "env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BOOKCAM_", env_file=".env", extra="ignore")

    base_url: str = "http://localhost:8000"
    database_url: str = "sqlite+aiosqlite:///./bookcam.db"
    auto_migrate: bool = True
    secret_keys: list[str] = Field(
        description="'kid:secret' entries. The first is active; the rest only verify/decrypt."
    )
    session_ttl_seconds: int = 8 * 3600
    state_ttl_seconds: int = 600
    device_code_ttl_seconds: int = 900
    device_poll_interval_seconds: int = 5
    pat_max_per_user: int = 50
    library_max_per_user: int = 10

    google_client_id: str | None = None
    google_client_secret: str | None = None
    github_client_id: str | None = None
    github_client_secret: str | None = None
    providers: list[ProviderConfig] = []

    @field_validator("secret_keys")
    @classmethod
    def _check_keys(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("at least one secret key is required")
        for entry in v:
            kid, sep, secret = entry.partition(":")
            if not sep or not kid or len(secret) < 32:
                raise ValueError("each secret key must look like 'kid:<at least 32 chars>'")
        return v

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def cookie_secure(self) -> bool:
        return self.base_url.startswith("https://")

    def all_providers(self) -> list[ProviderConfig]:
        found: list[ProviderConfig] = []
        if self.google_client_id and self.google_client_secret:
            found.append(
                ProviderConfig(
                    id="google",
                    kind="oidc",
                    name="Google",
                    issuer="https://accounts.google.com",
                    client_id=self.google_client_id,
                    client_secret=self.google_client_secret,
                )
            )
        if self.github_client_id and self.github_client_secret:
            found.append(
                ProviderConfig(
                    id="github",
                    kind="github",
                    name="GitHub",
                    client_id=self.github_client_id,
                    client_secret=self.github_client_secret,
                )
            )
        found.extend(self.providers)
        ids = [p.id for p in found]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate provider ids")
        return found


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
