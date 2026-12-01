# Migrations

The schema changes only through versioned Alembic migrations. There is no `create_all`
anywhere in `src/`: a fresh database starts empty, and only `python -m bookcam_server.manage
db upgrade` (or the server's own startup check) brings it to head.

## The one rule that matters

**A migration must work with the previous release of the code.**

Deploy (see issue #30) rolls back by restoring the old code only; it never runs a migration
backwards. If release N+1 adds a migration and then release N+1 is rolled back to N, the
database is still at N+1's schema, and N's code must keep working against it. In practice
this means:

- **Adding** a column, table, or index is safe on its own.
- **Removing** a column, table, or index is only safe once no deployed release still reads
  or writes it. Add the replacement in one release; remove the old one in a later release
  (expand/contract), never both in the same migration.
- Renaming is a remove-and-add; do it as two migrations across two releases, with a
  deploy in between that only adds.
- A new `NOT NULL` column needs a server default or a backfill step; the previous
  release's `INSERT` statements don't know about it.

## Creating a revision

1. Change the model in `models.py`.
2. From `server/`, with `.env` pointing at a scratch database:

   ```bash
   uv run alembic revision --autogenerate -m "add some_column to some_table"
   ```

   This writes a new file under `src/bookcam_server/migrations/versions/`. Autogenerate
   compares `Base.metadata` against the live database, so point `BOOKCAM_DATABASE_URL`
   at a database that is already at head, or the diff will include every earlier change
   too.
3. **Read the generated file.** Autogenerate is a starting point, not the answer:
   - It renders `UTCDateTime` (our timezone-aware `TypeDecorator`, see `db.py`) as the
     fully qualified Python class. Replace that with plain `sa.DateTime(timezone=True)`;
     migrations describe the physical column, not the application's Python type, which
     can change later without touching the schema.
   - Check that indexes, unique constraints, and `ON DELETE CASCADE` match the model.
   - Only `op.*` calls belong in a migration body. No raw SQL: `op.execute()` bypasses
     `render_as_batch` and the naming convention, and breaks on dialects we don't use yet.
4. Run `uv run pytest`. `tests/test_migrations.py` compares a freshly migrated database
   against `Base.metadata` with `alembic.autogenerate.compare_metadata`; a non-empty diff
   fails the test. This is what catches a model change with no matching migration.
5. Commit the new file under `versions/`. **Never edit a migration that has already
   shipped** — even a typo fix. Add a new migration instead; anyone who already applied
   the old one must reach the same end state.

## Batch mode

SQLite can't `ALTER TABLE ... ADD CONSTRAINT` or drop a column. Alembic's "batch mode"
works around this by rebuilding the table: create a new table with the desired shape, copy
the rows, drop the old table, rename. `env.py` sets `render_as_batch=True` for every
migration, so `op.batch_alter_table(...)` is always available and autogenerate emits it
automatically for anything that needs it (adding a `UniqueConstraint`, changing a column
type, dropping a column, and so on). Plain `op.create_table` / `op.drop_table` /
`op.create_index` don't need batch mode and autogenerate won't wrap them in it.

## Naming convention

`db.py` gives `Base.metadata` an explicit naming convention for indexes, unique
constraints, check constraints, foreign keys, and primary keys (`ix_`, `uq_`, `ck_`,
`fk_`, `pk_` prefixes). Batch mode rebuilds a table by copying its constraints by name;
an unnamed, database-generated constraint name can't be found reliably across SQLite
versions. Keep every new constraint covered by the convention — don't pass an explicit
`name=` unless you have a specific reason to.

## Portable SQL

Application queries (routes, services) must run on any SQL database we might use later:
no SQLite-only functions, no `PRAGMA` outside `db.py`, no reliance on SQLite's dynamic
typing. The only SQLite-specific code in the application is the pair of pragmas in
`db.py`'s connect hook (`journal_mode=WAL`, `busy_timeout`) and the migration-locking
hook in `migrate.py`; both are infrastructure, not application SQL.

## Concurrency and locking

`bookcam_server.migrate.upgrade()` is safe to call from two processes at once (the
server's own startup check and a manual `manage db upgrade`, for instance). On SQLite,
the migration engine takes the write lock (`BEGIN IMMEDIATE`) before it reads
`alembic_version`, using SQLAlchemy's pysqlite "transactional DDL" recipe. A second,
concurrent caller blocks (up to the `busy_timeout`), then finds the database already at
head and applies nothing. This lock is specific to the dedicated migration engine; the
application's own engine (`db.make_engine`) keeps SQLite's normal, faster, deferred-
transaction behaviour.

## Startup check

`BOOKCAM_AUTO_MIGRATE` (default `true`) controls what the server does with a pending
migration at startup:

- `true` (development default): migrate to head automatically.
- `false` (set this in production — see issue #30): refuse to start if a migration is
  pending. The log names the current and head revisions and prints the exact command to
  run: `python -m bookcam_server.manage db upgrade`.

`grant-admin`, `revoke-admin`, and `list-users` follow the same rule.
