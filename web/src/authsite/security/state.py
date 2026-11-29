"""Encrypted round-trip `state` for OAuth/OIDC flows (a JWE pinned to dir + A256GCM)."""

import json
import time

from joserfc import jwe
from joserfc.errors import JoseError
from joserfc.jwk import OctKey

from .keys import Keyring

_ALGS = ["dir", "A256GCM"]
_PURPOSE = "oauth-state"


class InvalidState(Exception):
    pass


def seal_state(keyring: Keyring, payload: dict) -> str:
    key = keyring.active(_PURPOSE)
    body = json.dumps({**payload, "iat": int(time.time())})
    protected = {"alg": "dir", "enc": "A256GCM", "kid": key.kid}
    return jwe.encrypt_compact(protected, body, OctKey.import_key(key.material), algorithms=_ALGS)


def open_state(keyring: Keyring, token: str, max_age: int) -> dict:
    for key in keyring.all(_PURPOSE):
        try:
            result = jwe.decrypt_compact(token, OctKey.import_key(key.material), algorithms=_ALGS)
        except (JoseError, ValueError):
            continue
        payload = json.loads(result.plaintext)
        if time.time() - payload.get("iat", 0) > max_age:
            raise InvalidState("state expired")
        return payload
    raise InvalidState("state could not be decrypted")
