"""Postgres schema migrations, run by Alembic; SQLite keeps its own ``user_version`` runner in ``domain.db``."""

from __future__ import annotations

import threading
from pathlib import Path

# Alembic's command API keeps module-level state, so two threads of one process must not run it together;
# separate processes are serialized by the advisory lock in env.py instead.
_IN_PROCESS = threading.Lock()


# The newest revision under versions/; a test compares it with Alembic's own head. It lets a store that opens an
# already-current database skip loading Alembic, which every client of a busy deployment does.
HEAD_REVISION = "0003"


def _is_current(database_url: str) -> bool:
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as conn:
        has_table = conn.execute("SELECT to_regclass('alembic_version') IS NOT NULL").fetchone()
        if has_table is None or not has_table[0]:
            return False
        row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
        return row is not None and row[0] == HEAD_REVISION


def upgrade_to_head(database_url: str) -> None:
    """Bring a Postgres database to the latest revision; safe when several processes start at once (see env.py)."""
    if _is_current(database_url):
        return
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent))
    # The store speaks psycopg 3; SQLAlchemy needs the driver named in the URL, and % is the ini file's escape.
    url = database_url.replace("postgres://", "postgresql://", 1).replace("postgresql://", "postgresql+psycopg://", 1)
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    config.set_main_option("exchange.dsn", database_url.replace("%", "%%"))
    with _IN_PROCESS:
        command.upgrade(config, "head")
