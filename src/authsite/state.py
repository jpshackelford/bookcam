import time
from collections import defaultdict, deque
from dataclasses import dataclass

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from .config import Settings
from .providers.registry import AnyProvider
from .security.keys import Keyring


class RateLimiter:
    """Sliding window, in-process. Replace with a shared store when running several workers."""

    def __init__(self, limit: int, window_seconds: float):
        self.limit, self.window = limit, window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


@dataclass
class AppState:
    settings: Settings
    keyring: Keyring
    engine: AsyncEngine
    sessionmaker: async_sessionmaker[AsyncSession]
    http: AsyncClient
    providers: dict[str, AnyProvider]
    device_limiter: RateLimiter
