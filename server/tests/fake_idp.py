"""An in-process IdP speaking real OIDC (RS256 id_tokens, PKCE) and GitHub-style OAuth.

It is a real ASGI app that the server under test calls through httpx, so the production HTTP,
JWKS, PKCE and id_token code paths all run unmodified.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlencode

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from jwt.algorithms import RSAAlgorithm

ISSUER = "https://idp.test"
CLIENT_ID = "oidc-client"
CLIENT_SECRET = "oidc-secret"
GH_CLIENT_ID = "gh-client"
GH_CLIENT_SECRET = "gh-secret"


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeIdP:
    def __init__(self, issuer: str = ISSUER) -> None:
        self.issuer = issuer
        self.key = _new_key()
        self.kid = "k1"
        self.identity: dict = {
            "sub": "u-1",
            "email": "ada@example.com",
            "email_verified": True,
            "name": "Ada",
        }
        self.gh_user: dict = {"id": 4242, "login": "ada", "name": "Ada", "avatar_url": None}
        self.gh_emails: list[dict] = [
            {"email": "ada@example.com", "primary": True, "verified": True}
        ]
        # Misbehaviour switches for negative tests.
        self.nonce_override: str | None = None
        self.audience_override: str | None = None
        self.signing_key_override: rsa.RSAPrivateKey | None = None
        self.hs256_confusion = False
        self.codes: dict[str, dict] = {}
        self.seen: list[tuple[str, str]] = []  # (connected-to host, Host header)
        self.app = self._build()

    def _jwks(self) -> dict:
        jwk = RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
        return {"keys": [{**jwk, "kid": self.kid, "use": "sig", "alg": "RS256"}]}

    def _id_token(self, nonce: str) -> str:
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": self.audience_override or CLIENT_ID,
            "iat": now,
            "exp": now + 300,
            "nonce": self.nonce_override or nonce,
            **self.identity,
        }
        if self.hs256_confusion:
            return self._hs256_with_public_key(claims)
        key = self.signing_key_override or self.key
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": self.kid})

    def _hs256_with_public_key(self, claims: dict) -> str:
        """The classic alg-confusion forgery: HMAC-sign using the public key as the secret."""
        from cryptography.hazmat.primitives import serialization

        def b64(raw: bytes) -> str:
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        pem = self.key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        head = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": self.kid}).encode())
        body = b64(json.dumps(claims).encode())
        sig = hmac.new(pem, f"{head}.{body}".encode(), hashlib.sha256).digest()
        return f"{head}.{body}.{b64(sig)}"

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.middleware("http")
        async def record(request: Request, call_next):
            self.seen.append((request.scope["server"][0], request.headers.get("host", "")))
            return await call_next(request)

        @app.get("/.well-known/openid-configuration")
        def discovery():
            return {
                "issuer": self.issuer,
                "authorization_endpoint": f"{self.issuer}/authorize",
                "token_endpoint": f"{self.issuer}/token",
                "jwks_uri": f"{self.issuer}/jwks",
            }

        @app.get("/jwks")
        def jwks():
            return self._jwks()

        def _approve(request: Request, client_id: str):
            q = request.query_params
            if q["client_id"] != client_id or q.get("code_challenge_method") != "S256":
                raise HTTPException(400, "bad authorization request")
            code = secrets.token_urlsafe(16)
            self.codes[code] = {
                "client_id": client_id,
                "redirect_uri": q["redirect_uri"],
                "challenge": q["code_challenge"],
                "nonce": q.get("nonce", ""),
            }
            return RedirectResponse(
                f"{q['redirect_uri']}?{urlencode({'code': code, 'state': q['state']})}", 302
            )

        def _redeem(code: str, client_id: str, secret: str, expect_secret: str, verifier, redirect):
            entry = self.codes.pop(code, None)
            if entry is None or client_id != entry["client_id"] or secret != expect_secret:
                return None
            digest = hashlib.sha256(verifier.encode()).digest()
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry["challenge"]:
                return None  # PKCE verification
            if redirect != entry["redirect_uri"]:
                return None
            return entry

        @app.get("/authorize")
        def authorize(request: Request):
            return _approve(request, CLIENT_ID)

        @app.post("/token")
        def token(
            code: str = Form(),
            client_id: str = Form(),
            client_secret: str = Form(),
            code_verifier: str = Form(),
            redirect_uri: str = Form(),
            grant_type: str = Form(),
        ):
            entry = _redeem(
                code, client_id, client_secret, CLIENT_SECRET, code_verifier, redirect_uri
            )
            if entry is None:
                return JSONResponse({"error": "invalid_grant"}, status_code=400)
            return {
                "access_token": "oidc-access",
                "token_type": "Bearer",
                "id_token": self._id_token(entry["nonce"]),
            }

        @app.get("/gh/authorize")
        def gh_authorize(request: Request):
            return _approve(request, GH_CLIENT_ID)

        @app.post("/gh/token")
        def gh_token(
            code: str = Form(),
            client_id: str = Form(),
            client_secret: str = Form(),
            code_verifier: str = Form(),
            redirect_uri: str = Form(),
        ):
            entry = _redeem(
                code, client_id, client_secret, GH_CLIENT_SECRET, code_verifier, redirect_uri
            )
            if entry is None:
                return {"error": "bad_verification_code"}  # GitHub answers 200 with an error body
            return {"access_token": "gh-access", "token_type": "bearer"}

        @app.get("/gh/api/")
        def gh_root():
            return {"current_user_url": "https://idp.test/gh/api/user"}

        @app.get("/gh/api/user")
        def gh_user(authorization: str = Header()):
            if authorization != "Bearer gh-access":
                raise HTTPException(401)
            return self.gh_user

        @app.get("/gh/api/user/emails")
        def gh_emails(authorization: str = Header()):
            if authorization != "Bearer gh-access":
                raise HTTPException(401)
            return self.gh_emails

        return app
