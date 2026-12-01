import pytest

from bookcam_server.security import fieldcrypt
from bookcam_server.security.keys import Keyring

OLD = "old:" + "a" * 40
NEW = "new:" + "b" * 40


def test_round_trip_and_ciphertext_hides_plaintext():
    ring = Keyring([NEW])
    token = fieldcrypt.encrypt(ring, "s3cr3t-client-secret")
    assert "s3cr3t" not in token
    assert fieldcrypt.decrypt(ring, token) == "s3cr3t-client-secret"


def test_encryption_is_randomised():
    ring = Keyring([NEW])
    assert fieldcrypt.encrypt(ring, "same") != fieldcrypt.encrypt(ring, "same")


def test_tampered_ciphertext_is_rejected():
    ring = Keyring([NEW])
    parts = fieldcrypt.encrypt(ring, "x").split(".")
    parts[3] = ("A" if parts[3][0] != "A" else "B") + parts[3][1:]
    with pytest.raises(fieldcrypt.DecryptionError):
        fieldcrypt.decrypt(ring, ".".join(parts))


def test_wrong_key_is_rejected():
    token = fieldcrypt.encrypt(Keyring([OLD]), "x")
    with pytest.raises(fieldcrypt.DecryptionError):
        fieldcrypt.decrypt(Keyring([NEW]), token)


def test_rotation_old_values_stay_readable_and_new_ones_use_the_new_key():
    token = fieldcrypt.encrypt(Keyring([OLD]), "x")
    rotated = Keyring([NEW, OLD])
    assert fieldcrypt.decrypt(rotated, token) == "x"
    fresh = fieldcrypt.encrypt(rotated, "y")
    with pytest.raises(fieldcrypt.DecryptionError):
        fieldcrypt.decrypt(Keyring([OLD]), fresh)


def test_session_key_cannot_decrypt_field_data():
    """Keys are derived per purpose, so a leaked session key does not open stored secrets."""
    ring = Keyring([NEW])
    assert ring.active("session-jwt").material != ring.active("field-encryption").material
