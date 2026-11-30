import time

import jwt
import pytest

from bookcam_server.security import pat
from bookcam_server.security.keys import Keyring
from bookcam_server.security.misc import normalize_user_code, pkce_pair, safe_next
from bookcam_server.security.sessions import InvalidSession, issue_session, read_session
from bookcam_server.security.state import InvalidState, open_state, seal_state

OLD = "old:" + "a" * 40
NEW = "new:" + "b" * 40


@pytest.mark.parametrize("value", ["/", "/account", "/a/b?x=1&y=2", "/device?user_code=ABCD-EFGH"])
def test_safe_next_keeps_local_paths(value):
    assert safe_next(value) == value


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "//evil.com",
        "https://evil.com",
        "/\\evil.com",
        "javascript:alert(1)",
        "evil.com",
        "/ok\r\nSet-Cookie: x=1",
        "///evil.com",
    ],
)
def test_safe_next_rejects_everything_else(value):
    assert safe_next(value) == "/"


def test_pkce_challenge_is_s256_of_verifier():
    import base64
    import hashlib

    verifier, challenge = pkce_pair()
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
    assert challenge == expected.decode()
    assert len(verifier) >= 43  # RFC 7636 minimum


def test_state_round_trip_and_confidentiality():
    ring = Keyring([NEW])
    sealed = seal_state(ring, {"v": "pkce-verifier-secret", "n": "/x"})
    assert "pkce-verifier-secret" not in sealed
    payload = open_state(ring, sealed, max_age=60)
    assert payload["v"] == "pkce-verifier-secret" and payload["n"] == "/x"


def test_state_tampering_is_rejected():
    ring = Keyring([NEW])
    sealed = seal_state(ring, {"n": "/x"})
    parts = sealed.split(".")
    parts[3] = ("A" if parts[3][0] != "A" else "B") + parts[3][1:]
    with pytest.raises(InvalidState):
        open_state(ring, ".".join(parts), max_age=60)


def test_state_expires():
    ring = Keyring([NEW])
    sealed = seal_state(ring, {"n": "/x"})
    time.sleep(1.1)
    with pytest.raises(InvalidState):
        open_state(ring, sealed, max_age=0)


def test_state_from_another_key_is_rejected():
    sealed = seal_state(Keyring([OLD]), {"n": "/x"})
    with pytest.raises(InvalidState):
        open_state(Keyring([NEW]), sealed, max_age=60)


def test_state_survives_key_rotation():
    sealed = seal_state(Keyring([OLD]), {"n": "/x"})
    assert open_state(Keyring([NEW, OLD]), sealed, max_age=60)["n"] == "/x"


def test_session_round_trip():
    ring = Keyring([NEW])
    claims = read_session(ring, issue_session(ring, "user-1", 3, ttl=60))
    assert (claims["sub"], claims["sv"], claims["aud"]) == ("user-1", 3, "bookcam:session")


def test_session_rotation_keeps_old_tokens_valid_but_signs_with_new():
    old_token = issue_session(Keyring([OLD]), "u", 0, ttl=60)
    rotated = Keyring([NEW, OLD])
    assert read_session(rotated, old_token)["sub"] == "u"
    new_token = issue_session(rotated, "u", 0, ttl=60)
    assert jwt.get_unverified_header(new_token)["kid"] == "new"
    with pytest.raises(InvalidSession):
        read_session(Keyring([OLD]), new_token)  # after the new key is retired from old pods


def test_session_rejects_wrong_audience_expired_and_alg_none():
    ring = Keyring([NEW])
    key = ring.active("session-jwt")
    base = {"iss": "bookcam", "sub": "u", "sv": 0, "exp": int(time.time()) + 60}

    wrong_aud = jwt.encode(
        {**base, "aud": "bookcam:invite"}, key.material, "HS256", headers={"kid": key.kid}
    )
    expired = jwt.encode(
        {**base, "aud": "bookcam:session", "exp": int(time.time()) - 120},
        key.material,
        "HS256",
        headers={"kid": key.kid},
    )
    none_alg = jwt.encode(
        {**base, "aud": "bookcam:session"}, None, "none", headers={"kid": key.kid}
    )
    for bad in (wrong_aud, expired, none_alg, "garbage"):
        with pytest.raises(InvalidSession):
            read_session(ring, bad)


def test_pat_format_hash_and_parse():
    token, token_id, token_hash = pat.generate()
    assert token.startswith(f"bcam_{token_id}_")
    assert pat.parse_token_id(token) == token_id
    assert token not in token_hash and len(token_hash) == 64
    assert pat.matches(token, token_hash)
    assert not pat.matches(token + "x", token_hash)


@pytest.mark.parametrize(
    "bad", ["", "bcam", "bcam_short_secret", "xxx_aaaaaaaaaaaa_secret", "Bearer"]
)
def test_pat_parse_rejects_malformed(bad):
    assert pat.parse_token_id(bad) is None


def test_user_code_normalisation():
    assert normalize_user_code("bcdf ghjk") == "BCDF-GHJK"
    assert normalize_user_code("bcdf-ghjk") == "BCDF-GHJK"
    assert normalize_user_code("short") == ""
