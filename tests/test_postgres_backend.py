"""EXR-52 postgres-backend: the database URL selects Postgres, Alembic owns its schema, SQLite stays the default."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.api import create_app
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import ReadOnlyModeError
from exchange_replay.fixtures.case0 import CASE0_ID, seed_case0
from exchange_replay.pg_migrations import HEAD_REVISION

# A URL nothing listens on: any attempt to connect to it fails the test.
UNREACHABLE_URL = "postgresql://nobody:nothing@127.0.0.1:1/none"


def _scalar(url: str, sql: str) -> Any:
    import psycopg

    with psycopg.connect(url) as conn:
        return conn.execute(sql).fetchone()[0]


def test_alembic_head_is_the_revision_the_store_checks_for() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    import exchange_replay.pg_migrations as pkg

    config = Config()
    config.set_main_option("script_location", str(Path(pkg.__file__).parent))
    assert ScriptDirectory.from_config(config).get_heads() == [HEAD_REVISION]


def test_a_new_database_is_built_by_alembic_and_reopening_changes_nothing(pg_server: Any) -> None:
    url = pg_server.new_database()
    ExchangeStore(url)
    ExchangeStore(url)

    assert _scalar(url, "SELECT version_num FROM alembic_version") == HEAD_REVISION
    assert _scalar(url, "SELECT COUNT(*) FROM alembic_version") == 1
    tables = _scalar(url, "SELECT string_agg(table_name, ',' ORDER BY table_name) FROM information_schema.tables "
                          "WHERE table_schema = 'public'")
    assert "stock_reservations" in tables and "catalog_variants" in tables


def test_processes_starting_together_apply_each_revision_once(pg_server: Any) -> None:
    url = pg_server.new_database()
    src = str(Path(__file__).resolve().parent.parent / "src")
    code = "import sys; from exchange_replay.pg_migrations import upgrade_to_head; upgrade_to_head(sys.argv[1])"
    env = {**os.environ, "PYTHONPATH": src}
    starts = [subprocess.Popen([sys.executable, "-c", code, url], env=env, stderr=subprocess.PIPE, text=True) for _ in range(4)]
    failures = [p.stderr.read() for p in starts if (p.wait(timeout=120) != 0)]

    assert failures == []
    assert _scalar(url, "SELECT version_num FROM alembic_version") == HEAD_REVISION
    assert _scalar(url, "SELECT COUNT(*) FROM stock_reservations") == 0


def test_threads_of_one_process_opening_stores_together_all_succeed(pg_server: Any) -> None:
    url = pg_server.new_database()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for outcome in [pool.submit(ExchangeStore, url) for _ in range(6)]:
            assert outcome.result().postgres is True
    assert _scalar(url, "SELECT version_num FROM alembic_version") == HEAD_REVISION


def test_a_read_only_store_on_postgres_refuses_writes(pg_server: Any) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    reader = ExchangeStore(url, read_only=True)

    assert reader.get_case_bundle(CASE0_ID)["case"]["case_id"] == CASE0_ID
    with pytest.raises(ReadOnlyModeError):
        reader.claim_case_start(case_id=CASE0_ID)


def test_trace_spans_share_the_database_and_a_retried_batch_adds_nothing(pg_server: Any) -> None:
    store = ExchangeStore(pg_server.new_database())
    seed_case0(store)
    spans = [
        dict(span_id=f"s{i}", case_id=CASE0_ID, trace_id="t1", parent_span_id=None, name=f"step.{i}",
             duration_ms=1.5, attributes_json="{}", status="OK", created_at=f"2026-01-01T00:00:0{i}+00:00")
        for i in range(3)
    ]
    store.record_trace_spans(spans)
    store.record_trace_spans(spans)

    assert [s["name"] for s in store.get_trace_spans(CASE0_ID)] == ["step.0", "step.1", "step.2"]


def test_a_second_run_on_one_case_is_refused_while_the_first_holds_it(pg_server: Any, tmp_path: Path) -> None:
    store = ExchangeStore(pg_server.new_database())
    runner = ExchangeWorkflowRunner(store, str(tmp_path / "ck.db"))
    with runner._lifecycle_lock(CASE0_ID) as first:
        with runner._lifecycle_lock(CASE0_ID) as second:
            with runner._lifecycle_lock("another_case") as other:
                assert (first, second, other) == (True, False, True)
    with runner._lifecycle_lock(CASE0_ID) as after:
        assert after is True


def test_the_app_uses_the_database_url_but_a_demo_sandbox_and_an_explicit_path_stay_on_sqlite(
        pg_server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_DATA_DIR", str(tmp_path / "data"))
    url = pg_server.new_database()
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", url)

    assert create_app(checkpoint_db_path=tmp_path / "ck1.db").state.store.postgres is True
    assert _scalar(url, "SELECT COUNT(*) FROM cases") == 1  # the demo case was seeded into Postgres

    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", UNREACHABLE_URL)
    explicit = create_app(db_path=tmp_path / "own.db", checkpoint_db_path=tmp_path / "ck2.db")
    assert explicit.state.store.postgres is False
    sandbox = create_app(public_demo=True, checkpoint_db_path=tmp_path / "ck3.db")
    assert sandbox.state.store.postgres is False
    assert (tmp_path / "data" / "exchange.db").exists()


def test_without_a_database_url_the_app_keeps_its_sqlite_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("EXCHANGE_REPLAY_DATABASE_URL", raising=False)

    app = create_app(checkpoint_db_path=tmp_path / "ck.db")

    assert app.state.store.postgres is False
    assert (tmp_path / "data" / "exchange.db").exists()
