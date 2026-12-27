"""Alembic environment: online migrations only, serialized across processes by a Postgres advisory lock."""

from __future__ import annotations

import psycopg
from alembic import context
from sqlalchemy import create_engine, text

# Held for the whole upgrade so two processes starting together apply each revision once.
MIGRATION_LOCK_KEY = 5_201_704_401


def run_migrations_online() -> None:
    url = context.config.get_main_option("sqlalchemy.url")
    assert url is not None
    dsn = context.config.get_main_option("exchange.dsn")
    assert dsn is not None
    # SQLAlchemy keeps a percent-escaped database name in the URL as written; libpq decodes it, as the store does.
    engine = create_engine(url, creator=lambda: psycopg.connect(dsn))
    with engine.connect() as connection:
        connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": MIGRATION_LOCK_KEY})
        connection.commit()
        try:
            context.configure(connection=connection, target_metadata=None)
            with context.begin_transaction():
                context.run_migrations()
            connection.commit()
        finally:
            connection.rollback()
            connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": MIGRATION_LOCK_KEY})
            connection.commit()
    engine.dispose()


run_migrations_online()
