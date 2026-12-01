from urllib.parse import urlencode

import jwt
from httpx import AsyncClient, HTTPError

from ..config import ProviderConfig
from ..security.ssrf import GuardedClient
from .base import ExternalIdentity, ProviderError

# Asymmetric only. HS* is excluded so a public key can never be used as an HMAC secret.
_ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "ES256", "ES384", "EdDSA"]
_LEEWAY_SECONDS = 30


def _require_https(url: str) -> None:
    if not url.startswith("https://") and not url.startswith("http://localhost"):
        raise ProviderError(f"insecure URL from IdP configuration: {url}")


class OIDCProvider:
    def __init__(self, config: ProviderConfig, http: "AsyncClient | GuardedClient"):
        if not config.issuer:
            raise ValueError(f"provider {config.id}: issuer is required")
        _require_https(config.issuer)
        self.config = config
        self.id = config.id
        self.name = config.name
        self._http = http
        self._discovery: dict | None = None
        self._jwks: dict[str, dict] = {}

    async def _metadata(self) -> dict:
        if self._discovery is None:
            issuer = self.config.issuer.rstrip("/")  # type: ignore[union-attr]
            try:
                resp = await self._http.get(f"{issuer}/.well-known/openid-configuration")
                resp.raise_for_status()
                doc = resp.json()
            except (HTTPError, ValueError) as exc:
                raise ProviderError("OIDC discovery failed") from exc
            if doc.get("issuer", "").rstrip("/") != issuer:
                raise ProviderError("issuer in discovery document does not match configuration")
            for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
                if field not in doc:
                    raise ProviderError(f"discovery document lacks {field}")
                _require_https(doc[field])
            self._discovery = doc
        return self._discovery

    async def _load_jwks(self) -> None:
        doc = await self._metadata()
        try:
            resp = await self._http.get(doc["jwks_uri"])
            resp.raise_for_status()
            keys = resp.json()["keys"]
        except (HTTPError, ValueError, KeyError) as exc:
            raise ProviderError("could not fetch JWKS") from exc
        self._jwks = {k.get("kid", ""): k for k in keys}

    async def check(self) -> str:
        """Used by the admin 'test connection' button."""
        doc = await self._metadata()
        await self._load_jwks()
        return f"Discovery OK ({doc['issuer']}), {len(self._jwks)} signing key(s)."

    async def _signing_key(self, kid: str | None, refresh: bool = False) -> jwt.PyJWK:
        if refresh or not self._jwks:
            await self._load_jwks()
        jwk = self._jwks.get(kid or "")
        if jwk is None and not refresh:
            return await self._signing_key(kid, refresh=True)  # key rotation at the IdP
        if jwk is None:
            raise ProviderError("id_token signed with an unknown key")
        return jwt.PyJWK.from_dict(jwk)

    async def authorization_url(
        self, redirect_uri: str, state: str, code_challenge: str, nonce: str
    ) -> str:
        doc = await self._metadata()
        params = {
            "response_type": "code",
            "client_id": self.config.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self.config.scopes or ["openid", "email", "profile"]),
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{doc['authorization_endpoint']}?{urlencode(params)}"

    async def complete(
        self, code: str, redirect_uri: str, code_verifier: str, nonce: str
    ) -> ExternalIdentity:
        doc = await self._metadata()
        try:
            resp = await self._http.post(
                doc["token_endpoint"],
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "client_id": self.config.client_id,
                    "client_secret": self.config.client_secret,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
            )
            tokens = resp.json()
        except (HTTPError, ValueError) as exc:
            raise ProviderError("token exchange failed") from exc
        if resp.status_code != 200 or "id_token" not in tokens:
            raise ProviderError(f"token endpoint rejected the code: {tokens.get('error', '?')}")

        claims = await self._verify_id_token(tokens["id_token"], nonce)
        email = claims.get("email")
        verified = claims.get("email_verified") in (True, "true")
        name, picture = claims.get("name"), claims.get("picture")

        userinfo_url = doc.get("userinfo_endpoint")
        if not email and userinfo_url and "access_token" in tokens:
            info = await self._userinfo(userinfo_url, tokens["access_token"], claims["sub"])
            email = info.get("email")
            verified = info.get("email_verified") in (True, "true")
            name, picture = name or info.get("name"), picture or info.get("picture")

        return ExternalIdentity(
            subject=str(claims["sub"]),
            email=email,
            email_verified=bool(email) and verified,
            name=name,
            avatar_url=picture,
        )

    async def _verify_id_token(self, id_token: str, nonce: str) -> dict:
        try:
            header = jwt.get_unverified_header(id_token)
            key = await self._signing_key(header.get("kid"))
            claims = jwt.decode(
                id_token,
                key,
                algorithms=_ALGORITHMS,
                audience=self.config.client_id,
                issuer=self.config.issuer,
                leeway=_LEEWAY_SECONDS,
                options={"require": ["exp", "iat", "sub", "aud", "iss"]},
            )
        except jwt.PyJWTError as exc:
            raise ProviderError(f"invalid id_token: {exc}") from exc
        if claims.get("nonce") != nonce:
            raise ProviderError("id_token nonce mismatch")
        return claims

    async def _userinfo(self, url: str, access_token: str, expected_sub: str) -> dict:
        try:
            resp = await self._http.get(url, headers={"Authorization": f"Bearer {access_token}"})
            resp.raise_for_status()
            info = resp.json()
        except (HTTPError, ValueError) as exc:
            raise ProviderError("userinfo request failed") from exc
        if info.get("sub") != expected_sub:  # OIDC Core 5.3.2
            raise ProviderError("userinfo subject mismatch")
        return info
