import gzip

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response

from bookcam_server.security.ssrf import (
    MAX_RESPONSE_BYTES,
    BlockedURL,
    GuardedClient,
    check_url_syntax,
    is_public_ip,
)

PUBLIC = "93.184.216.34"


@pytest.mark.parametrize(
    "ip",
    [
        "8.8.8.8", PUBLIC, "2606:4700:4700::1111",
        "::ffff:8.8.8.8",
    ],
)  # fmt: skip
def test_public_addresses_are_allowed(ip):
    assert is_public_ip(ip)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254",  # cloud metadata
        "100.64.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255", "192.0.2.1",
        "::1", "fe80::1", "fc00::1", "ff02::1", "::ffff:127.0.0.1", "::ffff:169.254.169.254",
        "fe80::1%eth0",
        "64:ff9b::a00:1",  # NAT64 form of 10.0.0.1
        "64:ff9b::7f00:1", "64:ff9b:1::a00:1", "2002:a00:1::1",
    ],
)  # fmt: skip
def test_non_public_addresses_are_blocked(ip):
    assert not is_public_ip(ip)


@pytest.mark.parametrize(
    "url,fragment",
    [
        ("http://example.com", "https"),
        ("ftp://example.com", "https"),
        ("https://user:pw@example.com", "credentials"),
        ("https://example.com/#frag", "fragment"),
        ("https://127.0.0.1/", "non-public"),
        ("https://[::1]/", "non-public"),
        ("https://169.254.169.254/latest/meta-data", "non-public"),
        ("https://10.0.0.1:8443", "non-public"),
        ("not a url", "https"),
        ("https:///path", "host"),
    ],
)
def test_url_syntax_rejections(url, fragment):
    with pytest.raises(BlockedURL, match=fragment):
        check_url_syntax(url)


def test_url_syntax_accepts_https_hostnames_and_public_ips():
    check_url_syntax("https://login.example.com/.well-known/openid-configuration")
    check_url_syntax("https://login.example.com:8443/x")
    check_url_syntax(f"https://{PUBLIC}/x")


def _target_app() -> tuple[FastAPI, list]:
    seen: list = []
    connection: list = []
    app = FastAPI()
    app.state.connection = connection

    @app.api_route("/echo", methods=["GET", "POST"])
    async def echo(request: Request):
        seen.append((request.scope["server"][0], request.headers["host"], request.method))
        connection.append(request.headers.get("connection"))
        return {"ok": True}

    @app.get("/gzip")
    async def gzipped():
        return Response(
            gzip.compress(b'{"ok": true}'),
            media_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )

    @app.get("/bomb")
    async def bomb():
        return Response(
            gzip.compress(b"x" * (MAX_RESPONSE_BYTES * 20)), headers={"Content-Encoding": "gzip"}
        )

    @app.get("/big")
    async def big():
        return Response(b"x" * (MAX_RESPONSE_BYTES + 1))

    @app.get("/redirect")
    async def redirect():
        seen.append("redirect-hit")
        return RedirectResponse("https://elsewhere.test/secret", status_code=302)

    return app, seen


def _guarded(resolver) -> tuple[GuardedClient, list]:
    app, seen = _target_app()
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    return GuardedClient(client, resolver), seen


async def _resolves(mapping):
    async def resolver(host, port):
        return mapping[host]

    return resolver


async def test_connects_to_the_vetted_ip_but_keeps_the_original_host_header():
    guarded, seen = _guarded(await _resolves({"idp.example.com": [PUBLIC]}))
    resp = await guarded.get("https://idp.example.com/echo")
    assert resp.status_code == 200 and resp.json() == {"ok": True}
    assert seen == [(PUBLIC, "idp.example.com", "GET")]


async def test_every_request_closes_its_connection_so_pooled_tls_cannot_cross_hosts():
    app, _ = _target_app()
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    guarded = GuardedClient(client, await _resolves({"a.example.com": [PUBLIC]}))
    await guarded.get("https://a.example.com/echo")
    assert app.state.connection == ["close"]


async def test_compressed_responses_are_decoded_exactly_once():
    guarded, _ = _guarded(await _resolves({"a.example.com": [PUBLIC]}))
    resp = await guarded.get("https://a.example.com/gzip")
    assert resp.json() == {"ok": True}
    assert "content-encoding" not in resp.headers


async def test_the_size_cap_applies_after_decompression():
    guarded, _ = _guarded(await _resolves({"a.example.com": [PUBLIC]}))
    with pytest.raises(BlockedURL, match="too large"):
        await guarded.get("https://a.example.com/bomb")  # ~1 KB on the wire, 20 MB decoded


async def test_post_and_non_default_port_keep_host_with_port():
    guarded, seen = _guarded(await _resolves({"idp.example.com": [PUBLIC]}))
    await guarded.post("https://idp.example.com:8443/echo", data={"a": "b"})
    assert seen == [(PUBLIC, "idp.example.com:8443", "POST")]


@pytest.mark.parametrize(
    "answers",
    [["10.0.0.5"], ["127.0.0.1"], ["169.254.169.254"], ["::1"], [PUBLIC, "127.0.0.1"], []],
)
async def test_blocks_when_any_resolved_address_is_non_public(answers):
    guarded, seen = _guarded(await _resolves({"evil.example.com": answers}))
    with pytest.raises(BlockedURL, match="non-public"):
        await guarded.get("https://evil.example.com/echo")
    assert seen == []  # nothing was sent


async def test_ip_literal_urls_are_checked_without_dns():
    guarded, seen = _guarded(await _resolves({}))
    with pytest.raises(BlockedURL):
        await guarded.get("https://10.0.0.5/echo")
    resp = await guarded.get(f"https://{PUBLIC}/echo")
    assert resp.status_code == 200
    assert seen[0][:2] == (PUBLIC, PUBLIC)


async def test_plain_http_is_refused():
    guarded, seen = _guarded(await _resolves({"a.example.com": [PUBLIC]}))
    with pytest.raises(BlockedURL, match="https"):
        await guarded.get("http://a.example.com/echo")
    assert seen == []


async def test_redirects_are_returned_not_followed():
    guarded, seen = _guarded(await _resolves({"a.example.com": [PUBLIC]}))
    resp = await guarded.get("https://a.example.com/redirect")
    assert resp.status_code == 302 and seen == ["redirect-hit"]


async def test_oversized_responses_are_rejected():
    guarded, _ = _guarded(await _resolves({"a.example.com": [PUBLIC]}))
    with pytest.raises(BlockedURL, match="too large"):
        await guarded.get("https://a.example.com/big")


async def test_unresolvable_host_is_a_clean_error():
    async def resolver(host, port):
        raise BlockedURL("host name does not resolve")

    guarded, _ = _guarded(resolver)
    with pytest.raises(BlockedURL, match="resolve"):
        await guarded.get("https://nope.example.com/echo")
