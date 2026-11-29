from dataclasses import dataclass


class ProviderError(Exception):
    """The upstream IdP rejected the login or returned something we cannot trust."""


@dataclass(frozen=True)
class ExternalIdentity:
    subject: str
    email: str | None
    email_verified: bool
    name: str | None
    avatar_url: str | None
