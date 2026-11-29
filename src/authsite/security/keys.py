from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


@dataclass(frozen=True)
class Key:
    kid: str
    material: bytes


class Keyring:
    """Derives an independent 256-bit key per purpose from each master secret (HKDF-SHA256).

    The first master secret is active. Older ones stay valid for verification so keys can rotate
    with no downtime.
    """

    def __init__(self, entries: list[str]):
        self._masters = [(e.partition(":")[0], e.partition(":")[2].encode()) for e in entries]

    def _derive(self, secret: bytes, purpose: str) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=purpose.encode()).derive(
            secret
        )

    def active(self, purpose: str) -> Key:
        kid, secret = self._masters[0]
        return Key(kid, self._derive(secret, purpose))

    def get(self, purpose: str, kid: str) -> Key | None:
        for k, secret in self._masters:
            if k == kid:
                return Key(k, self._derive(secret, purpose))
        return None

    def all(self, purpose: str) -> list[Key]:
        return [Key(k, self._derive(s, purpose)) for k, s in self._masters]
