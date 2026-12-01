"""Alembic environment.

Ships inside the package (`script_location = "bookcam_server:migrations"`) so the
migration scripts are part of the installed wheel, not a repo-relative path.

Two ways to run migrations:

- From the command line (`uv run alembic ...`), `config.attributes["connection"]` is
  unset, so this module opens its own async engine from `get_settings().database_url`.
- From `bookcam_server.migrate`, the caller already has an open connection (inside an
  async context) and passes it through `config.attributes["connection"]`. This module
  then runs migrations on that connection with no engine of its own, which is what lets
  `migrate.upgrade()` share one transaction with the SQLite write-lock it took.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

import bookcam_server.models  # noqa: F401  (registers every table on Base.metadata)
from bookcam_server.config import get_settings
from bookcam_server.db import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_url() -> str:
    return get_settings().database_url


def run_migrations_offline() -> None:
    context.configure(
        url=get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
        compare_type=True,
        # SQLite's Alembic dialect defaults transactional_ddl to False. Force it on so
        # `begin_transaction()` opens a real transaction: that is what lets
        # `migrate.upgrade()` take the SQLite write lock before reading
        # `alembic_version` (see migrate.py).
        transactional_ddl=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Alembic driving its own, throwaway engine (CLI usage: `alembic revision`, etc.)."""
    connectable = async_engine_from_config(
        {"sqlalchemy.url": get_url()},
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        do_run_migrations(connection)
    else:
        asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
