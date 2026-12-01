import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from httpx import AsyncClient, Timeout

from .config import Settings, get_settings
from .db import make_engine, make_sessionmaker
from .migrate import current, head, pending, upgrade
from .providers.registry import ProviderRegistry
from .routes import admin, api, auth, device, libraries, pages
from .security.keys import Keyring
from .security.ssrf import Resolver, system_resolver
from .state import AppState, RateLimiter
from .web import BASE_DIR

logger = logging.getLogger(__name__)

_CSP = (
    "default-src 'self'; img-src 'self' https: data:; frame-ancestors 'none'; "
    "form-action 'self' https:; base-uri 'none'"
)


async def _ensure_schema(database_url: str, auto_migrate: bool) -> None:
    """Migrate to head, or refuse to start if a migration is pending.

    The schema only ever changes through Alembic; there is no other fallback.
    """
    if auto_migrate:
        await upgrade(database_url)
        return
    if await pending(database_url):
        current_rev, head_rev = await current(database_url), head()
        logger.error(
            "Pending migration: database is at %s, head is %s. Run: "
            "python -m bookcam_server.manage db upgrade",
            current_rev,
            head_rev,
        )
        raise RuntimeError(
            f"Pending migration: database is at {current_rev}, head is {head_rev}. "
            "BOOKCAM_AUTO_MIGRATE is false, so the server refuses to start. Run: "
            "python -m bookcam_server.manage db upgrade"
        )


def create_app(
    settings: Settings | None = None,
    http: AsyncClient | None = None,
    resolver: Resolver = system_resolver,
) -> FastAPI:
    """`http` and `resolver` let tests route outbound IdP calls to an in-process fake IdP."""
    settings = settings or get_settings()
    owns_http = http is None
    http = http or AsyncClient(timeout=Timeout(10.0), follow_redirects=False)
    engine = make_engine(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await _ensure_schema(settings.database_url, settings.auto_migrate)
        yield
        if owns_http:
            await http.aclose()
        await engine.dispose()

    app = FastAPI(title="bookcam", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    keyring = Keyring(settings.secret_keys)
    app.state.bookcam = AppState(
        settings=settings,
        keyring=keyring,
        engine=engine,
        sessionmaker=make_sessionmaker(engine),
        http=http,
        providers=ProviderRegistry(settings, keyring, http, resolver),
        device_limiter=RateLimiter(limit=10, window_seconds=60),
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", _CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        is_static = request.url.path.startswith("/static")
        response.headers.setdefault("Cache-Control", "no-cache" if is_static else "no-store")
        if settings.cookie_secure:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        return response

    app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
    for router in (
        pages.router,
        auth.router,
        device.router,
        api.router,
        admin.router,
        libraries.router,
    ):
        app.include_router(router)
    return app


def app_factory() -> FastAPI:
    """`uvicorn bookcam_server.main:app_factory --factory`"""
    return create_app()
