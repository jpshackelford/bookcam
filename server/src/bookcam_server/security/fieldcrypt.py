"""Authenticated encryption for secrets stored in the database (JWE, pinned dir + A256GCM)."""

from joserfc import jwe
from joserfc.errors import JoseError
from joserfc.jwk import OctKey

from .keys import Keyring

_ALGS = ["dir", "A256GCM"]
_PURPOSE = "field-encryption"


class DecryptionError(Exception):
    pass


def encrypt(keyring: Keyring, plaintext: str) -> str:
    key = keyring.active(_PURPOSE)
    protected = {"alg": "dir", "enc": "A256GCM", "kid": key.kid}
    return jwe.encrypt_compact(
        protected, plaintext, OctKey.import_key(key.material), algorithms=_ALGS
    )


def decrypt(keyring: Keyring, token: str) -> str:
    for key in keyring.all(_PURPOSE):
        try:
            result = jwe.decrypt_compact(token, OctKey.import_key(key.material), algorithms=_ALGS)
        except (JoseError, ValueError):
            continue
        return result.plaintext.decode()
    raise DecryptionError("no configured key can decrypt this value")
