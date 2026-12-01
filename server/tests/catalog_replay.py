"""Replay recorded HTTP responses from the real catalog services so tests need no network.

Set CATALOG_RECORD=1 to call the real services and refresh the files in fixtures/catalog/.
"""

import hashlib
import json
import os
from pathlib import Path

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "catalog"
RECORD = os.environ.get("CATALOG_RECORD") == "1"


def _key(request: httpx.Request) -> str:
    return hashlib.sha256(f"{request.method} {request.url}".encode()).hexdigest()[:20]


class ReplayTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self._real = httpx.AsyncHTTPTransport(retries=2) if RECORD else None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        key = _key(request)
        meta_path, body_path = FIXTURES / f"{key}.json", FIXTURES / f"{key}.body"
        if self._real:
            response = await self._real.handle_async_request(request)
            body = await response.aread()
            headers = {k: v for k, v in response.headers.items() if k.lower() == "location"}
            meta = {"url": str(request.url), "status": response.status_code, "headers": headers}
            FIXTURES.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=1) + "\n")
            body_path.write_bytes(body)
        if not meta_path.exists():
            raise AssertionError(f"not recorded: {request.url}; run with CATALOG_RECORD=1")
        meta = json.loads(meta_path.read_text())
        return httpx.Response(
            meta["status"], headers=meta["headers"], content=body_path.read_bytes()
        )

    async def aclose(self) -> None:
        if self._real:
            await self._real.aclose()
