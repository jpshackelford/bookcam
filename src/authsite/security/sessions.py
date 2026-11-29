import time

import jwt

from .keys import Keyring

SESSION_AUDIENCE = "authsite:session"
ISSUER = "authsite"


class InvalidSession(Exception):
    pass


def issue_session(keyring: Keyring, user_id: str, session_version: int, ttl: int) -> str:
    key = keyring.active("session-jwt")
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": SESSION_AUDIENCE,
        "sub": user_id,
        "sv": session_version,
        "iat": now,
        "exp": now + ttl,
    }
    return jwt.encode(claims, key.material, algorithm="HS256", headers={"kid": key.kid})


def read_session(keyring: Keyring, token: str) -> dict:
    """Returns verified claims. The algorithm is pinned, so `alg=none`/RS256 confusion fails."""
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        key = keyring.get("session-jwt", kid) if isinstance(kid, str) else None
        if key is None:
            raise InvalidSession("unknown key id")
        return jwt.decode(
            token,
            key.material,
            algorithms=["HS256"],
            audience=SESSION_AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "sub", "aud", "iss", "sv"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidSession(str(exc)) from exc
