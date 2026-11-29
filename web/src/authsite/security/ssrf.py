"""SSRF protection for server-side fetches of admin-supplied URLs.

Checking a hostname and then letting the HTTP client resolve it again is a TOCTOU hole (DNS
rebinding). `GuardedClient` resolves once, rejects anything that is not a public address, and then
connects to that exact IP while keeping the original Host header and TLS server name.
"""

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable

import httpx

MAX_RESPONSE_BYTES = 1024 * 1024
_REBUILT_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}

Resolver = Callable[[str, int], Awaitable[list[str]]]


class BlockedURL(httpx.HTTPError):
    """The URL is not allowed to be fetched. The message is safe to show to an admin."""


# Transition ranges that embed an IPv4 address. A NAT64 gateway turns 64:ff9b::a00:1 into 10.0.0.1,
# and `is_global` says True for it, so these are refused outright.
_EMBEDDED_IPV4 = tuple(
    ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16")
)


def is_public_ip(value: str) -> bool:
    ip = ipaddress.ip_address(value.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif any(ip in net for net in _EMBEDDED_IPV4):
            return False
    return ip.is_global and not ip.is_multicast


async def system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BlockedURL("host name does not resolve") from exc
    return list(dict.fromkeys(info[4][0] for info in infos))


def check_url_syntax(url: str) -> httpx.URL:
    """Static checks that need no network. Raises BlockedURL."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise BlockedURL("not a valid URL") from exc
    if parsed.scheme != "https":
        raise BlockedURL("URL must use https")
    if not parsed.host:
        raise BlockedURL("URL has no host")
    if parsed.userinfo or parsed.fragment:
        raise BlockedURL("URL must not contain credentials or a fragment")
    try:
        if not is_public_ip(parsed.host):
            raise BlockedURL("URL points at a non-public address")
    except ValueError:
        pass  # a host name, resolved and checked at fetch time
    return parsed


class GuardedClient:
    """Drop-in for the `get`/`post` subset of httpx.AsyncClient that the providers use."""

    def __init__(self, client: httpx.AsyncClient, resolver: Resolver = system_resolver):
        self._client = client
        self._resolver = resolver

    async def get(self, url: str, **kwargs) -> httpx.Response:
        return await self._send("GET", url, **kwargs)

    async def post(self, url: str, **kwargs) -> httpx.Response:
        return await self._send("POST", url, **kwargs)

    async def _send(self, method: str, url: str, headers=None, **kwargs) -> httpx.Response:
        parsed = check_url_syntax(url)
        port = parsed.port or 443
        try:
            ipaddress.ip_address(parsed.host)
            addresses = [parsed.host]
        except ValueError:
            addresses = await self._resolver(parsed.host, port)
        if not addresses or not all(is_public_ip(a) for a in addresses):
            raise BlockedURL("host resolves to a non-public address")

        request = self._client.build_request(
            method,
            parsed.copy_with(host=addresses[0]),
            # The pool is keyed by the pinned IP, not the host name. Without `close`, a connection
            # whose certificate was verified for host A could be reused for host B on the same IP.
            headers={**(headers or {}), "Host": parsed.netloc.decode(), "Connection": "close"},
            extensions={"sni_hostname": parsed.host},
            **kwargs,
        )
        response = await self._client.send(request, stream=True, follow_redirects=False)
        try:
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MAX_RESPONSE_BYTES:
                    raise BlockedURL("response is too large")
        finally:
            await response.aclose()
        # `body` is already decoded, so the headers that describe the wire encoding must go.
        headers = [
            (k, v) for k, v in response.headers.multi_items() if k.lower() not in _REBUILT_HEADERS
        ]
        return httpx.Response(
            response.status_code, headers=headers, content=bytes(body), request=request
        )
