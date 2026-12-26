"""Storage hardening from the principal review of Exchange Replay: WAL, indexes, migrations, stock and trace storage."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from exchange_replay.domain.db import MIGRATIONS, SCHEMA_SQL, ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, ItemPair, Role
from exchange_replay.fixtures.case0 import (
    CASE0_ID,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    seed_case0,
)

PAIR = ItemPair(KBD_ORIGINAL, KBD_NO_BACKLIGHT, "Mechanical Keyboard", "Mechanical Keyboard", 27233, 26916)
SECOND_CASE = "case_last_unit"


def _scalar(path: Path, sql: str, *args: object):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, args).fetchone()[0]
    finally:
        conn.close()


def test_new_database_is_wal_at_the_latest_schema_version(tmp_path: Path) -> None:
    """EXR-44: WAL plus synchronous=NORMAL, and a migration runner keyed on user_version."""
    store = ExchangeStore(tmp_path / "ex.db")
    assert _scalar(tmp_path / "ex.db", "PRAGMA journal_mode") == "wal"
    assert _scalar(tmp_path / "ex.db", "PRAGMA user_version") == len(MIGRATIONS)
    conn = store._connect()
    try:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    finally:
        conn.close()


def test_reopening_a_current_database_changes_nothing(tmp_path: Path) -> None:
    ExchangeStore(tmp_path / "ex.db")
    ExchangeStore(tmp_path / "ex.db")
    assert _scalar(tmp_path / "ex.db", "PRAGMA user_version") == len(MIGRATIONS)


def test_database_from_before_the_runner_upgrades_and_keeps_its_rows(tmp_path: Path) -> None:
    """A file created by the old create-if-missing schema has user_version 0 and a boolean availability flag."""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT INTO catalog_variants VALUES ('v_in', 'p1', 'keyboards', 'In stock', '{}', 1000, 1)")
    conn.execute(
        "INSERT INTO catalog_variants VALUES ('v_out', 'p1', 'keyboards', 'Sold out', '{}', 1000, 0)")
    conn.commit()
    conn.close()
    assert _scalar(path, "PRAGMA user_version") == 0

    ExchangeStore(path)

    assert _scalar(path, "PRAGMA user_version") == len(MIGRATIONS)
    assert _scalar(path, "SELECT stock_qty FROM catalog_variants WHERE variant_id = 'v_in'") == 1
    assert _scalar(path, "SELECT stock_qty FROM catalog_variants WHERE variant_id = 'v_out'") == 0


@pytest.mark.parametrize(
    "table",
    ["audit_events", "customer_messages", "proposals", "approval_decisions", "receipts"],
)
def test_case_history_reads_use_a_case_and_time_index(tmp_path: Path, table: str) -> None:
    """EXR-44: indexes on (case_id, created_at) so a case's history never scans the table."""
    store = ExchangeStore(tmp_path / "ex.db")
    conn = store._connect()
    try:
        plan = " ".join(
            row[3] for row in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT * FROM {table} WHERE case_id = ? ORDER BY created_at", ("c",)))
    finally:
        conn.close()
    assert "USING INDEX" in plan or "USING COVERING INDEX" in plan
    assert "idx_" in plan and "case_id=?" in plan


def test_trace_spans_use_their_own_database_in_one_transaction(tmp_path: Path) -> None:
    """EXR-44: trace spans in their own database, written as a batch."""
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)
    spans = [
        dict(span_id=f"s{i}", case_id=CASE0_ID, trace_id="t1", parent_span_id=None, name=f"step.{i}",
             duration_ms=1.5, attributes_json="{}", status="OK", created_at=f"2026-01-01T00:00:0{i}+00:00")
        for i in range(3)
    ]
    store.record_trace_spans(spans)
    store.record_trace_spans(spans)  # a retried batch must not duplicate spans

    assert [s["name"] for s in store.get_trace_spans(CASE0_ID)] == ["step.0", "step.1", "step.2"]
    assert _scalar(tmp_path / "ex.db.traces", "SELECT COUNT(*) FROM trace_spans") == 3
    assert _scalar(tmp_path / "ex.db", "SELECT COUNT(*) FROM trace_spans") == 0
    assert _scalar(tmp_path / "ex.db.traces", "PRAGMA journal_mode") == "wal"


def test_spans_in_a_database_from_before_the_split_stay_readable(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "ex.db")
    conn = sqlite3.connect(tmp_path / "ex.db")
    conn.execute(
        "INSERT INTO trace_spans VALUES ('old', ?, 't0', NULL, 'legacy', 1.0, '{}', 'OK', '2025-01-01T00:00:00+00:00')",
        (CASE0_ID,))
    conn.commit()
    conn.close()
    store.record_trace_spans([dict(span_id="new", case_id=CASE0_ID, trace_id="t1", parent_span_id=None, name="fresh",
                                   duration_ms=1.0, attributes_json="{}", status="OK",
                                   created_at="2026-01-01T00:00:00+00:00")])
    assert [s["name"] for s in store.get_trace_spans(CASE0_ID)] == ["legacy", "fresh"]
    assert [s["name"] for s in ExchangeStore(tmp_path / "ex.db", read_only=True).get_trace_spans(CASE0_ID)] == [
        "legacy", "fresh"]


def _seed_second_case(store: ExchangeStore) -> None:
    """A second customer with the same order lines, so two cases can ask for the same replacement."""
    conn = store._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        case0 = conn.execute("SELECT * FROM cases WHERE case_id = ?", (CASE0_ID,)).fetchone()
        customer = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (case0["customer_id"],)).fetchone()
        order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (case0["order_id"],)).fetchone()
        conn.execute("INSERT INTO customers VALUES ('cust_two', ?, ?, ?)",
                     (customer["name"], customer["email_masked"], customer["zip_code"]))
        conn.execute("INSERT INTO orders VALUES ('#W_TWO', 'cust_two', ?, 1, ?, ?, ?)",
                     (order["status"], order["payment_method_id"], order["payment_masked"], order["updated_at"]))
        conn.execute(
            "INSERT INTO order_items SELECT '#W_TWO', item_id, variant_id, title, price_cents "
            "FROM order_items WHERE order_id = ?", (case0["order_id"],))
        conn.execute(
            "INSERT INTO cases VALUES (?, 'cust_two', '#W_TWO', ?, NULL, NULL, ?, ?)",
            (SECOND_CASE, case0["status"], case0["created_at"], case0["updated_at"]))
        conn.execute("COMMIT")
    finally:
        conn.close()


def _approved(store: ExchangeStore, case_id: str, customer_id: str) -> dict:
    prop = store.create_proposal(case_id=case_id, item_pairs=[PAIR], reason="Replacement")
    for role, actor, decision in (
        (Role.CUSTOMER, customer_id, DecisionKind.CUSTOMER_CONFIRM),
        (Role.SUPERVISOR, "sup_01", DecisionKind.SUPERVISOR_APPROVE),
    ):
        store.record_decision(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=1,
                              terms_hash=prop["terms_hash"], actor_role=role, actor_id=actor, decision=decision)
    return prop


def _commit(store: ExchangeStore, case_id: str, prop: dict):
    return store.commit_exchange(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=1,
                                 terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT,
                                 idempotency_key=f"idem_{case_id}")


def test_two_cases_racing_for_the_last_unit_commit_exactly_one(tmp_path: Path) -> None:
    """EXR-44: last-unit contention. stock_qty is decremented inside the commit, so the loser is blocked."""
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)
    _seed_second_case(store)
    DemoFaultAdapter(store).set_variant_availability(
        variant_id=KBD_NO_BACKLIGHT, available=True, actor_role=Role.DEMO_FAULT)
    conn = store._connect()
    conn.execute("UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", (KBD_NO_BACKLIGHT,))
    conn.close()
    first = _approved(store, CASE0_ID, store.get_case_bundle(CASE0_ID)["case"]["customer_id"])
    second = _approved(store, SECOND_CASE, "cust_two")

    barrier = Barrier(2)

    def race(case_id: str, prop: dict):
        barrier.wait()
        return _commit(store, case_id, prop)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda args: race(*args), [(CASE0_ID, first), (SECOND_CASE, second)]))

    assert sorted(r.committed for r in results) == [False, True]
    loser = next(r for r in results if not r.committed)
    assert loser.details["reason_code"] == "variant_unavailable"
    path = tmp_path / "ex.db"
    assert _scalar(path, "SELECT COUNT(*) FROM receipts") == 1
    assert _scalar(path, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT) == 0
    assert _scalar(path, "SELECT available FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT) == 0


def test_commit_takes_one_unit_and_leaves_the_variant_available_while_stock_remains(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)
    before = _scalar(tmp_path / "ex.db", "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    assert before > 1
    prop = _approved(store, CASE0_ID, store.get_case_bundle(CASE0_ID)["case"]["customer_id"])
    assert _commit(store, CASE0_ID, prop).committed
    assert _scalar(tmp_path / "ex.db", "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?",
                   KBD_NO_BACKLIGHT) == before - 1
    assert _scalar(tmp_path / "ex.db", "SELECT available FROM catalog_variants WHERE variant_id = ?",
                   KBD_NO_BACKLIGHT) == 1
