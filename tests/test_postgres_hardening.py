"""EXR-52 postgres-backend, review fixes: races and boundaries the Postgres backend must hold.

Sources: "the commit re-checks ... in one transaction with row locks", "a reservation row holds units from approval
until commit or expiry, so the last unit cannot be promised twice", and "SQLite stays the default and the public demo
sandboxes". The Postgres tests skip with a reason when Docker is absent.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.store_helpers import (
    PAIR,
    SECOND_CASE,
    SECOND_CUSTOMER,
    approved,
    commit,
    customer_confirm,
    run,
    scalar,
    seed_second_case,
    supervisor_approve,
)

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.api import create_app
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DomainGuardError, Role
from exchange_replay.fixtures.case0 import CASE0_ID, KBD_NO_BACKLIGHT, seed_case0
from exchange_replay.public_demo import create_public_app

UNREACHABLE_URL = "postgresql://nobody:nothing@127.0.0.1:1/none"


def _customer_of(store: ExchangeStore, case_id: str) -> str:
    return str(store.get_case_bundle(case_id)["case"]["customer_id"])


def test_customer_messages_that_share_a_timestamp_keep_their_insertion_order(store_target: Path | str) -> None:
    store = ExchangeStore(store_target)
    seed_case0(store)
    moment = datetime(2026, 1, 1, tzinfo=UTC)
    with store._tx(immediate=True) as conn:
        for text in ("first", "second", "third"):
            store._message(conn, case_id=CASE0_ID, proposal_id=None, kind="proposal", text=text, now=moment)

    assert [m["text"] for m in store.get_case_bundle(CASE0_ID)["customer_messages"]] == ["first", "second", "third"]


def test_a_hosted_visitor_sandbox_ignores_an_inherited_database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", UNREACHABLE_URL)
    client = TestClient(create_public_app(tmp_path), follow_redirects=False)

    assert client.get(f"/?case_id={CASE0_ID}").status_code in (200, 302, 303)
    assert len(list(tmp_path.rglob("exchange.db"))) == 1


def test_a_read_only_postgres_session_rejects_a_write_made_through_the_connection(pg_server: Any) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    conn = ExchangeStore(url, read_only=True)._connect()
    try:
        with pytest.raises(Exception, match="read-only transaction"):
            conn.execute("UPDATE catalog_variants SET stock_qty = 0")
    finally:
        conn.close()


def test_apps_booting_together_on_one_database_seed_the_demo_case_once(
        pg_server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_DATA_DIR", str(tmp_path / "data"))
    url = pg_server.new_database()
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", url)
    ExchangeStore(url)
    barrier = threading.Barrier(4)

    def boot(index: int) -> bool:
        barrier.wait(timeout=30)
        return bool(create_app(checkpoint_db_path=tmp_path / f"ck{index}.db").state.store.postgres)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert [f.result() for f in [pool.submit(boot, i) for i in range(4)]] == [True] * 4
    assert scalar(ExchangeStore(url), "SELECT COUNT(*) FROM cases") == 1


def test_a_lifecycle_lock_does_not_outlive_its_run_on_any_pooled_connection(pg_server: Any, tmp_path: Path) -> None:
    store = ExchangeStore(pg_server.new_database())
    runner = ExchangeWorkflowRunner(store, str(tmp_path / "ck.db"))
    with runner._lifecycle_lock(CASE0_ID) as claimed:
        assert claimed
    with runner._lifecycle_lock(CASE0_ID) as again:
        assert again is True
    assert scalar(store, "SELECT COUNT(*) FROM pg_locks WHERE locktype = 'advisory'") == 0


def test_a_server_defaulting_to_repeatable_read_still_gives_the_last_unit_to_one_approval(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f'ALTER DATABASE "{url.rsplit("/", 1)[1]}" SET default_transaction_isolation = \'repeatable read\'')
    store = ExchangeStore(url)
    seed_case0(store)
    seed_second_case(store)
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    props = {}
    for case_id, customer in ((CASE0_ID, _customer_of(store, CASE0_ID)), (SECOND_CASE, SECOND_CUSTOMER)):
        props[case_id] = store.create_proposal(case_id=case_id, item_pairs=[PAIR], reason="r")
        customer_confirm(store, case_id, customer, props[case_id])
    barrier = threading.Barrier(2)

    def approve(case_id: str) -> str:
        barrier.wait(timeout=30)
        try:
            supervisor_approve(ExchangeStore(url), case_id, props[case_id])
        except DomainGuardError as exc:
            return exc.code
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(f.result() for f in [pool.submit(approve, c) for c in props])

    assert outcomes == ["ok", "variant_unavailable"]
    assert scalar(store, "SELECT COUNT(*) FROM stock_reservations WHERE status = 'active'") == 1


def test_two_commits_racing_for_one_receipt_key_leave_the_loser_a_409_and_the_stock_decremented_once(pg_server: Any) -> None:
    store = ExchangeStore(pg_server.new_database())
    seed_case0(store)
    seed_second_case(store)
    before = scalar(store, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    props = {CASE0_ID: approved(store, CASE0_ID, _customer_of(store, CASE0_ID)),
             SECOND_CASE: approved(store, SECOND_CASE, SECOND_CUSTOMER)}
    barrier = threading.Barrier(2)

    def commit_with_shared_key(case_id: str) -> str:
        prop = props[case_id]
        barrier.wait(timeout=30)
        try:
            result = store.commit_exchange(
                case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="shared")
        except DomainGuardError as exc:
            return f"{exc.code}:{exc.status_code}"
        return "committed" if result.committed else "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(f.result() for f in [pool.submit(commit_with_shared_key, c) for c in props])

    assert outcomes == ["committed", "idempotency_conflict:409"]
    assert scalar(store, "SELECT COUNT(*) FROM receipts") == 1
    assert scalar(store, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT) == before - 1


def test_a_stock_fault_and_a_commit_on_one_case_do_not_deadlock(pg_server: Any) -> None:
    store = ExchangeStore(pg_server.new_database())
    seed_case0(store)
    prop = approved(store, CASE0_ID, _customer_of(store, CASE0_ID))
    barrier = threading.Barrier(2)

    def fault() -> None:
        barrier.wait(timeout=30)
        for _ in range(20):
            DemoFaultAdapter(store).set_variant_availability(
                variant_id=KBD_NO_BACKLIGHT, available=True, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID)

    def do_commit() -> None:
        barrier.wait(timeout=30)
        commit(store, CASE0_ID, prop)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for outcome in [pool.submit(fault), pool.submit(do_commit)]:
            outcome.result(timeout=60)


def test_an_approval_for_a_sold_out_replacement_closes_the_quote_for_a_new_plan(store_target: Path | str) -> None:
    """Source: the captain chose to replan when the replacement is physically gone and to retry when it is only held."""
    store = ExchangeStore(store_target)
    seed_case0(store)
    run(store, "UPDATE catalog_variants SET stock_qty = 0 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR], reason="r")
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)

    with pytest.raises(DomainGuardError) as refused:
        supervisor_approve(store, CASE0_ID, prop)

    assert refused.value.code == "variant_unavailable"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", prop["proposal_id"]) == "expired"
    assert scalar(store, "SELECT status FROM cases WHERE case_id = ?", CASE0_ID) == "needs_new_confirmation"
    assert scalar(store, "SELECT COUNT(*) FROM stock_reservations WHERE status = 'active'") == 0


def test_an_approval_for_units_only_held_by_another_quote_stays_retryable(store_target: Path | str) -> None:
    store = ExchangeStore(store_target)
    seed_case0(store)
    seed_second_case(store)
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    approved(store, SECOND_CASE, SECOND_CUSTOMER)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR], reason="r")
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)

    with pytest.raises(DomainGuardError) as refused:
        supervisor_approve(store, CASE0_ID, prop)

    assert refused.value.code == "variant_unavailable"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", prop["proposal_id"]) != "expired"
