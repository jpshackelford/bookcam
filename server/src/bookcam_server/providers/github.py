from urllib.parse import urlencode

from httpx import AsyncClient, HTTPError

from ..config import ProviderConfig
from ..security.ssrf import GuardedClient
from .base import ExternalIdentity, ProviderError


class GitHubProvider:
    """GitHub is OAuth 2.0 only (no id_token), so identity comes from the REST API."""

    def __init__(self, config: ProviderConfig, http: "AsyncClient | GuardedClient"):
        self.config = config
        self.id = config.id
        self.name = config.name
        self._http = http
        self._authorize = config.authorization_url or "https://github.com/login/oauth/authorize"
        self._token = config.token_url or "https://github.com/login/oauth/access_token"
        self._api = (config.api_base_url or "https://api.github.com").rstrip("/")

    async def check(self) -> str:
        """Used by the admin 'test connection' button."""
        try:
            resp = await self._http.get(f"{self._api}/", headers={"Accept": "application/json"})
        except HTTPError as exc:
            raise ProviderError("GitHub API is unreachable") from exc
        if resp.status_code >= 400:
            raise ProviderError(f"GitHub API answered HTTP {resp.status_code}")
        return f"API reachable at {self._api}."

    async def authorization_url(
        self, redirect_uri: str, state: str, code_challenge: str, nonce: str
    ) -> str:
        params = {
            "client_id": self.config.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self.config.scopes or ["read:user", "user:email"]),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{self._authorize}?{urlencode(params)}"

    async def complete(
        self, code: str, redirect_uri: str, code_verifier: str, nonce: str
    ) -> ExternalIdentity:
        try:
            resp = await self._http.post(
                self._token,
                data={
                    "client_id": self.config.client_id,
                    "client_secret": self.config.client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
            )
            body = resp.json()
        except (HTTPError, ValueError) as exc:
            raise ProviderError("GitHub token exchange failed") from exc
        access_token = body.get("access_token")
        if not access_token:
            raise ProviderError(f"GitHub rejected the code: {body.get('error', '?')}")

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/vnd.github+json",
        }
        try:
            user_resp = await self._http.get(f"{self._api}/user", headers=headers)
            user_resp.raise_for_status()
            user = user_resp.json()
            emails_resp = await self._http.get(f"{self._api}/user/emails", headers=headers)
            emails = emails_resp.json() if emails_resp.status_code == 200 else []
        except (HTTPError, ValueError) as exc:
            raise ProviderError("GitHub API request failed") from exc

        primary = next((e for e in emails if e.get("primary") and e.get("verified")), None)
        return ExternalIdentity(
            subject=str(user["id"]),
            email=primary["email"] if primary else None,
            email_verified=primary is not None,
            name=user.get("name") or user.get("login"),
            avatar_url=user.get("avatar_url"),
        )
