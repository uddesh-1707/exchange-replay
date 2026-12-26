"""Postgres connection adapter: lets the store's SQL, written with ``?`` placeholders, run on psycopg unchanged."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from typing import Any

POSTGRES_SCHEMES = ("postgresql://", "postgres://")

# Both marker styles the store uses: positional ``?`` and the named ``:span_id`` of the trace batch insert.
_NAMED = re.compile(r"(?<![:\w]):([A-Za-z_]\w*)")


try:
    from psycopg.errors import UniqueViolation

    UNIQUE_VIOLATIONS: tuple[type[BaseException], ...] = (sqlite3.IntegrityError, UniqueViolation)
except ImportError:  # SQLite-only installs have no driver
    UNIQUE_VIOLATIONS = (sqlite3.IntegrityError,)


def is_database_url(value: object) -> bool:
    return isinstance(value, str) and value.startswith(POSTGRES_SCHEMES)


def translate(sql: str, named: bool = False) -> str:
    """Rewrite ``?`` (or ``:name``) markers to psycopg's, doubling literal ``%`` so it survives."""
    sql = sql.replace("%", "%%")
    if named:
        return _NAMED.sub(r"%(\1)s", sql)
    return sql.replace("?", "%s")


# Opening a Postgres connection costs a TCP handshake and a login, which dwarfs the statements of one store call;
# closed connections go back here instead, keyed by what makes them interchangeable.
_IDLE_LIMIT = 16
_IDLE_SECONDS = 30.0
_pools: dict[tuple[str, bool], list[tuple[Any, float]]] = {}
_pools_lock = threading.Lock()


def _acquire(url: str, read_only: bool, fresh: bool = False) -> Any:
    import psycopg
    from psycopg.pq import TransactionStatus
    from psycopg.rows import dict_row

    key = (url, read_only)
    while not fresh:
        with _pools_lock:
            idle = _pools.get(key)
            entry = idle.pop() if idle else None
        if entry is None:
            break
        conn, since = entry
        if not conn.closed and not conn.broken and time.monotonic() - since < _IDLE_SECONDS \
                and conn.info.transaction_status == TransactionStatus.IDLE:
            return conn
        _discard(conn)
    conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)
    if read_only:
        # The server enforces it: psycopg's read_only flag only shapes transactions the driver starts, and this
        # adapter starts its own with BEGIN.
        conn.execute("SET default_transaction_read_only = on")
    return conn


def _discard(conn: Any) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _release(url: str, read_only: bool, conn: Any) -> None:
    from psycopg.pq import TransactionStatus

    if conn.closed or conn.broken or conn.info.transaction_status != TransactionStatus.IDLE:
        _discard(conn)  # an open transaction would leak its locks to the next borrower
        return
    with _pools_lock:
        idle = _pools.setdefault((url, read_only), [])
        if len(idle) < _IDLE_LIMIT:
            idle.append((conn, time.monotonic()))
            return
    _discard(conn)


def close_pool(url: str) -> None:
    """Close every idle connection to a database, e.g. before it is dropped."""
    with _pools_lock:
        entries = [e for key in [k for k in _pools if k[0] == url] for e in _pools.pop(key)]
    for conn, _ in entries:
        _discard(conn)


class PgConnection:
    """A psycopg connection in autocommit mode with the sqlite3 calls the store uses: execute, executemany, close.

    Transactions are explicit ``BEGIN``/``COMMIT`` statements exactly as on SQLite, so ``_tx`` is shared by both.
    Rows are dicts, which support the ``row["col"]`` and ``dict(row)`` forms the store relies on. ``close`` hands
    the connection back to a small idle pool.
    """

    def __init__(self, url: str, *, read_only: bool = False, dedicated: bool = False) -> None:
        """``dedicated`` opens a connection outside the pool that ``close`` really closes, for session state."""
        self._url, self._read_only, self._dedicated = url, read_only, dedicated
        self._conn: Any = _acquire(url, read_only, fresh=dedicated)

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any:
        return self._conn.execute(translate(sql), params)

    def executemany(self, sql: str, rows: Sequence[dict[str, Any]]) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(translate(sql, named=True), rows)

    def close(self) -> None:
        if self._conn is not None:
            conn, self._conn = self._conn, None
            if self._dedicated:
                _discard(conn)
            else:
                _release(self._url, self._read_only, conn)
