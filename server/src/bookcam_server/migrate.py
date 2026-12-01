"""Programmatic access to the Alembic migration chain.

`upgrade()` serializes concurrent callers. On SQLite, the migration connection takes
the write lock (`BEGIN IMMEDIATE`) before it reads `alembic_version`, using the
SQLAlchemy pysqlite "transactional DDL" recipe
(https://docs.sqlalchemy.org/en/20/dialects/sqlite.html#serializable-isolation-savepoints-transactional-ddl).
This is applied to a dedicated migration engine only; the application engine
(`db.make_engine`) keeps SQLite's normal deferred-transaction behaviour.
"""

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import event
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncEngine

from .db import make_engine

SCRIPT_LOCATION = "bookcam_server:migrations"


def _alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    return config


def head() -> str | None:
    """The newest revision id known to the migration scripts."""
    script = ScriptDirectory.from_config(_alembic_config())
    return script.get_current_head()


def _migration_engine(url: str) -> AsyncEngine:
    engine = make_engine(url)
    if engine.dialect.name == "sqlite":
        sync_engine = engine.sync_engine

        @event.listens_for(sync_engine, "connect")
        def _disable_implicit_transactions(dbapi_connection, _record) -> None:
            # pysqlite normally opens its own transaction lazily, on the first DML
            # statement. Disabling that lets us open it ourselves, with BEGIN IMMEDIATE.
            dbapi_connection.isolation_level = None

        @event.listens_for(sync_engine, "begin")
        def _begin_immediate(connection) -> None:
            connection.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def _current_revision(connection: Connection) -> str | None:
    return MigrationContext.configure(connection).get_current_revision()


def _run_upgrade(connection: Connection) -> None:
    config = _alembic_config()
    config.attributes["connection"] = connection
    command.upgrade(config, "head")


async def current(url: str) -> str | None:
    """The revision id applied to the database at `url`, or `None` if unmigrated."""
    engine = _migration_engine(url)
    try:
        async with engine.connect() as conn:
            return await conn.run_sync(_current_revision)
    finally:
        await engine.dispose()


async def pending(url: str) -> bool:
    """Whether the database at `url` is behind the migration head."""
    return await current(url) != head()


async def upgrade(url: str) -> None:
    """Migrate the database at `url` to head.

    A second, concurrent call waits for the `BEGIN IMMEDIATE` write lock, then finds
    the database already at head and applies nothing.
    """
    engine = _migration_engine(url)
    try:
        async with engine.connect() as conn:
            await conn.run_sync(_run_upgrade)
    finally:
        await engine.dispose()
