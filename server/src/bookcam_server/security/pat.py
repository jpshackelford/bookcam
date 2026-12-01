"""PAT format: `bcam_<token_id>_<secret>`.

`token_id` is a public lookup handle. `secret` is 256 random bits, so a plain SHA-256 is enough
to protect it at rest (there is nothing to brute-force). Only the hash is stored.
"""

import hmac
import secrets

from .misc import sha256_hex

PREFIX = "bcam"
SCOPES = ("read", "write")


def generate() -> tuple[str, str, str]:
    """Returns (full token, token_id, sha256 hash). The full token is shown once, never stored."""
    token_id = secrets.token_hex(6)
    secret = secrets.token_urlsafe(32)
    token = f"{PREFIX}_{token_id}_{secret}"
    return token, token_id, sha256_hex(token)


def parse_token_id(token: str) -> str | None:
    parts = token.split("_")
    if len(parts) < 3 or parts[0] != PREFIX or len(parts[1]) != 12:
        return None
    return parts[1]


def matches(token: str, stored_hash: str) -> bool:
    return hmac.compare_digest(sha256_hex(token), stored_hash)
