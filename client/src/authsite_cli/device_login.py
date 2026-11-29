"""Client side of the OAuth 2.0 Device Authorization Grant (RFC 8628)."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
SLOW_DOWN_PENALTY = 5.0


class LoginError(Exception):
    pass


@dataclass
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    expires_in: int
    interval: float


def check_server_url(url: str) -> str:
    """A PAT must never travel in clear text, except to a local dev server."""
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise LoginError("server URL must use https (http is allowed only for localhost)")
    return url.rstrip("/")


def request_code(http: httpx.Client, server: str, client_name: str) -> DeviceCode:
    resp = http.post(f"{server}/oauth/device/code", data={"client_name": client_name})
    resp.raise_for_status()
    return DeviceCode(**resp.json())


def poll_for_token(
    http: httpx.Client,
    server: str,
    code: DeviceCode,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    deadline = clock() + code.expires_in
    interval = code.interval
    while clock() < deadline:
        sleep(interval)
        resp = http.post(
            f"{server}/oauth/device/token",
            data={"grant_type": GRANT_TYPE, "device_code": code.device_code},
        )
        body = resp.json()
        if resp.status_code == 200:
            return body["access_token"]
        error = body.get("error")
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += SLOW_DOWN_PENALTY
            continue
        messages = {
            "access_denied": "the request was denied in the browser",
            "expired_token": "the code expired; run login again",
        }
        raise LoginError(messages.get(error, f"login failed: {error}"))
    raise LoginError("timed out waiting for browser approval")
