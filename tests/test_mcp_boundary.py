"""The MCP read server runs as its own process; its tokens are scoped to one customer and case (EXR-52 mcp-boundary)."""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, CASE0_PREFERENCES, seed_case0
from exchange_replay.mcp_auth import TokenError, mint_token, verify_token
from exchange_replay.mcp_server import ReadOnlyMCPClient, RemoteMCPClient, RemoteToolError, ScopedRemoteClient

SECRET = "test-only-signing-secret-0123456789"
REPO = Path(__file__).resolve().parent.parent
ROLE_SQL = REPO / "ops" / "postgres" / "mcp_reader.sql"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_server(env_extra: dict[str, str]) -> Iterator[str]:
    port = _free_port()
    env = {**os.environ, "EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_PORT": str(port),
           "PYTHONPATH": str(REPO / "src"), **env_extra}
    proc = subprocess.Popen([sys.executable, "-m", "exchange_replay.mcp_server"], env=env, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"MCP server did not start: {proc.stderr.read() if proc.stderr else ''}")
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture
def seeded(tmp_path: Path) -> Path:
    path = tmp_path / "exchange.db"
    seed_case0(ExchangeStore(path))
    return path


@pytest.fixture
def server_url(seeded: Path) -> Iterator[str]:
    yield from _start_server({"EXCHANGE_REPLAY_MCP_DB_PATH": str(seeded)})


def _call(url: str, token: str, tool: str, args: dict[str, Any]) -> Any:
    return ScopedRemoteClient(url, token).call_tool(tool, args)


def test_a_token_for_another_customer_is_refused(server_url: str) -> None:
    """The task's words: a read for another customer fails."""
    token = mint_token(SECRET, customer_id="someone_else_1234", case_id=CASE0_ID)
    with pytest.raises(RemoteToolError, match="customer_out_of_scope"):
        _call(server_url, token, "find_customer", {"customer_id": CASE0_CUSTOMER_ID})
    with pytest.raises(RemoteToolError, match="customer_out_of_scope"):
        _call(server_url, token, "get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})


def test_a_token_for_another_case_cannot_read_this_cases_order(server_url: str) -> None:
    token = mint_token(SECRET, customer_id=CASE0_CUSTOMER_ID, case_id="case_other")
    result = _call(server_url, token, "get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
    assert result == {"error": "order_not_found_or_unauthorized"}


def test_an_expired_token_is_refused_before_any_tool_runs(server_url: str) -> None:
    token = mint_token(SECRET, customer_id=CASE0_CUSTOMER_ID, case_id=CASE0_ID, ttl=-1)
    with pytest.raises(RemoteToolError, match="unauthorized"):
        _call(server_url, token, "get_policy_rules", {})


@pytest.mark.parametrize("token", ["", "garbage", "a.b"])
def test_a_missing_or_malformed_token_is_refused(server_url: str, token: str) -> None:
    with pytest.raises(RemoteToolError, match="unauthorized"):
        _call(server_url, token, "get_policy_rules", {})


def test_a_token_signed_with_another_secret_is_refused(server_url: str) -> None:
    forged = mint_token("a-different-secret-0123456789ab", customer_id=CASE0_CUSTOMER_ID, case_id=CASE0_ID)
    with pytest.raises(RemoteToolError, match="unauthorized"):
        _call(server_url, forged, "get_policy_rules", {})


def test_a_token_is_valid_until_its_expiry_second_and_refused_from_it() -> None:
    token = mint_token(SECRET, customer_id="c", case_id="k", now=1000.0, ttl=60)
    assert verify_token(SECRET, token, now=1059.0).case_id == "k"
    with pytest.raises(TokenError) as expired:
        verify_token(SECRET, token, now=1060.0)
    assert expired.value.code == "token_expired"


def test_a_signing_secret_shorter_than_sixteen_bytes_is_refused() -> None:
    with pytest.raises(ValueError):
        mint_token("short", customer_id="c", case_id="k")


def test_the_http_server_returns_what_the_in_process_client_returns(server_url: str, seeded: Path) -> None:
    local = ReadOnlyMCPClient(ExchangeStore(seeded))
    remote = RemoteMCPClient(server_url, SECRET).for_run(CASE0_CUSTOMER_ID, CASE0_ID)
    category = local.call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})["items"][0]["category"]
    calls = [("find_customer", {"customer_id": CASE0_CUSTOMER_ID}),
             ("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID}),
             ("search_catalog", {"category": category}), ("get_policy_rules", {})]
    for name, args in calls:
        assert remote.call_tool(name, args) == local.call_tool(name, args), name


def test_a_run_over_http_prepares_the_same_first_proposal_as_the_in_process_run(
        server_url: str, seeded: Path, tmp_path: Path) -> None:
    remote_store = ExchangeStore(seeded)
    runner = ExchangeWorkflowRunner(remote_store, str(tmp_path / "ck1.db"), mcp=RemoteMCPClient(server_url, SECRET))
    runner.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    runner.close()

    local_store = ExchangeStore(tmp_path / "local.db")
    seed_case0(local_store)
    local = ExchangeWorkflowRunner(local_store, str(tmp_path / "ck2.db"))
    local.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    local.close()

    remote_bundle, local_bundle = remote_store.get_case_bundle(CASE0_ID), local_store.get_case_bundle(CASE0_ID)
    assert remote_bundle["case"]["status"] == local_bundle["case"]["status"] == "awaiting_review"
    assert remote_bundle["proposals"][0]["item_pairs"] == local_bundle["proposals"][0]["item_pairs"]


def test_a_sqlite_reader_connection_cannot_write(seeded: Path) -> None:
    with sqlite3.connect(seeded) as check:
        before = check.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0]
    conn = ExchangeStore(seeded, read_only=True)._connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("UPDATE catalog_variants SET available = 0")
    conn.close()
    with sqlite3.connect(seeded) as check:
        assert check.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0] == before


def _grant_reader(pg_server: Any, database: str, password: str) -> str:
    out = subprocess.run(
        ["docker", "exec", "-i", pg_server.container, "psql", "-v", "ON_ERROR_STOP=1", "-v", f"reader_password={password}",
         "-U", "postgres", "-d", database],
        input=ROLE_SQL.read_text(encoding="utf-8"), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return pg_server.url(database).replace("postgres:test-only-password", f"exchange_mcp_reader:{password}")


def test_the_postgres_reader_role_reads_its_tables_and_cannot_write_or_read_others(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    database = url.rsplit("/", 1)[1]
    with psycopg.connect(url, autocommit=True) as owner:
        available_before = owner.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0]
    reader_url = _grant_reader(pg_server, database, "reader-only-pw")
    _grant_reader(pg_server, database, "reader-only-pw")  # a second run is harmless

    with psycopg.connect(reader_url, autocommit=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] >= 1
        writes = ("UPDATE catalog_variants SET available = 0", "DELETE FROM order_items",
                  "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES ('x','x','x','x')")
        for statement in writes:  # the role's default read-only mode stops these first
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute(statement)
        # A session that switches the mode off meets the grants themselves.
        conn.execute("SET default_transaction_read_only = off")
        for statement in (*writes, "DROP TABLE customers", "CREATE TABLE sneaky (id int)"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)
        for table in ("proposals", "receipts", "approval_decisions", "audit_events", "customer_messages", "trace_spans"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"SELECT 1 FROM {table}")
    with psycopg.connect(url, autocommit=True) as owner:
        assert owner.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0] == available_before


def test_the_server_process_reads_through_the_postgres_reader_role(pg_server: Any) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    reader_url = _grant_reader(pg_server, url.rsplit("/", 1)[1], "reader-only-pw")
    servers = _start_server({"EXCHANGE_REPLAY_MCP_DATABASE_URL": reader_url})
    try:
        scoped = RemoteMCPClient(next(servers), SECRET).for_run(CASE0_CUSTOMER_ID, CASE0_ID)
        order = scoped.call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
        assert order["order_id"] == CASE0_ORDER_ID
    finally:
        servers.close()
