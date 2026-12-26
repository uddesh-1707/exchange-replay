"""EXR-52 postgres-backend, review fixes: races and boundaries the Postgres backend must hold.

Sources: "the commit re-checks ... in one transaction with row locks", "a reservation row holds units from approval
until commit or expiry, so the last unit cannot be promised twice", and "SQLite stays the default and the public demo
sandboxes". The Postgres tests skip with a reason when Docker is absent.
"""

from __future__ import annotations

import threading
import time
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
from exchange_replay.domain.db import ExchangeStore, utc_now
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, DomainGuardError, ItemPair, Role
from exchange_replay.fixtures.case0 import CASE0_ID, KBD_NO_BACKLIGHT, THERM_GOOGLE, THERM_ORIGINAL, seed_case0
from exchange_replay.public_demo import create_public_app

UNREACHABLE_URL = "postgresql://nobody:nothing@127.0.0.1:1/none"


def _wait_until_blocked(url: str, waiters: int = 1) -> None:
    """Wait until Postgres reports sessions waiting on a lock, so a test never assumes a worker got there."""
    import psycopg

    deadline = time.monotonic() + 30
    with psycopg.connect(url, autocommit=True) as probe:
        while time.monotonic() < deadline:
            blocked = probe.execute(
                "SELECT COUNT(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
            ).fetchone()[0]
            if blocked >= waiters:
                return
            time.sleep(0.05)
    raise AssertionError("no session reached a lock wait")


def _approvals(store: ExchangeStore, prop: dict[str, Any]) -> Any:
    return scalar(store, "SELECT COUNT(*) FROM approval_decisions WHERE proposal_id = ? AND decision = 'supervisor_approve'",
                  prop["proposal_id"])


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


def test_a_commit_that_loses_the_receipt_key_to_an_uncommitted_row_is_a_409_with_its_stock_untouched(pg_server: Any) -> None:
    """The key's winner is still uncommitted when the loser passes its precheck, so only the insert can decide."""
    import psycopg

    url = pg_server.new_database()
    store = ExchangeStore(url)
    seed_case0(store)
    seed_second_case(store)
    other = approved(store, SECOND_CASE, SECOND_CUSTOMER)
    prop = approved(store, CASE0_ID, _customer_of(store, CASE0_ID))
    stock_before = scalar(store, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    with psycopg.connect(url) as winner:
        winner.execute(
            "INSERT INTO receipts (receipt_id, case_id, order_id, proposal_id, proposal_version, refund_cents, "
            "payment_masked, idempotency_key, created_at) VALUES ('rcpt_winner', %s, '#W_TWO', %s, %s, 0, 'masked', 'shared', %s)",
            (SECOND_CASE, other["proposal_id"], other["version"], "2026-01-01T00:00:00+00:00"))
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            loser = pool.submit(lambda: _commit_code(store, prop))
            _wait_until_blocked(url)  # the loser passed its precheck and waits on the winner's row in the key's index
            winner.commit()
            code = loser.result(timeout=30)
        finally:
            winner.rollback()
            pool.shutdown(wait=True)

    assert code == "idempotency_conflict:409"
    assert scalar(store, "SELECT COUNT(*) FROM receipts") == 1
    assert scalar(store, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT) == stock_before


def _commit_code(store: ExchangeStore, prop: dict[str, Any]) -> str:
    try:
        store.commit_exchange(case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                              terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="shared")
    except DomainGuardError as exc:
        return f"{exc.code}:{exc.status_code}"
    return "committed"


def test_an_exact_receipt_retry_does_not_wait_for_a_stock_lock_held_elsewhere(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    store = ExchangeStore(url)
    seed_case0(store)
    prop = approved(store, CASE0_ID, _customer_of(store, CASE0_ID))
    assert commit(store, CASE0_ID, prop).committed
    with psycopg.connect(url) as holder:
        holder.execute("SELECT * FROM catalog_variants WHERE variant_id = %s FOR UPDATE", (KBD_NO_BACKLIGHT,))
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            retry = pool.submit(commit, store, CASE0_ID, prop).result(timeout=20)
        finally:
            holder.rollback()  # frees a retry that wrongly waited, so the pool can join it
            pool.shutdown(wait=True)

    assert retry.idempotent_replay


def test_a_quote_that_expires_while_approval_waits_for_stock_is_recorded_as_expired(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    store = ExchangeStore(url)
    seed_case0(store)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR], reason="r", ttl_seconds=6)
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)
    with psycopg.connect(url) as holder:
        holder.execute("SELECT * FROM catalog_variants WHERE variant_id = %s FOR UPDATE", (KBD_NO_BACKLIGHT,))
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            approving = pool.submit(lambda: _refusal_code(store, prop))
            _wait_until_blocked(url)
            while utc_now() < datetime.fromisoformat(prop["expires_at"]):
                time.sleep(0.1)  # the quote's life ends while the approval is blocked on the variant row
            holder.rollback()
            code = approving.result(timeout=30)
        finally:
            holder.rollback()  # a failed wait must free the blocked worker before the pool joins it
            pool.shutdown(wait=True)

    assert code == "proposal_expired"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", prop["proposal_id"]) == "expired"
    assert scalar(store, "SELECT status FROM cases WHERE case_id = ?", CASE0_ID) == "needs_new_confirmation"
    assert _approvals(store, prop) == 0


def _refusal_code(store: ExchangeStore, prop: dict[str, Any]) -> str:
    try:
        supervisor_approve(store, CASE0_ID, prop)
    except DomainGuardError as exc:
        return exc.code
    return "approved"


def test_a_stock_fault_takes_the_case_lock_before_the_variant_lock(pg_server: Any) -> None:
    """Approval and commit lock the case first; a fault that locked the variant first could deadlock with them."""
    import psycopg

    url = pg_server.new_database()
    store = ExchangeStore(url)
    seed_case0(store)
    with psycopg.connect(url) as holder:
        holder.execute("SELECT 1 FROM cases WHERE case_id = %s FOR UPDATE", (CASE0_ID,))
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fault = pool.submit(lambda: DemoFaultAdapter(store).set_variant_availability(
                variant_id=KBD_NO_BACKLIGHT, available=True, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID))
            _wait_until_blocked(url)  # the fault is queued behind the case lock
            try:
                with psycopg.connect(url) as probe:
                    free = probe.execute("SELECT 1 FROM catalog_variants WHERE variant_id = %s FOR UPDATE NOWAIT",
                                         (KBD_NO_BACKLIGHT,)).fetchone()
            except psycopg.errors.LockNotAvailable:
                free = None
            holder.rollback()
            fault.result(timeout=30)
        finally:
            holder.rollback()  # a failed wait or probe must free the queued fault before the pool joins it
            pool.shutdown(wait=True)

    assert free is not None, "the queued fault already held the variant row"


def test_an_approval_for_a_sold_out_replacement_closes_the_quote_for_a_new_plan(store_target: Path | str) -> None:
    """Source: the captain chose to replan when the replacement is physically gone and to retry when it is only held."""
    store = ExchangeStore(store_target)
    seed_case0(store)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR], reason="r")
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)
    run(store, "UPDATE catalog_variants SET stock_qty = 0 WHERE variant_id = ?", KBD_NO_BACKLIGHT)

    with pytest.raises(DomainGuardError) as refused:
        supervisor_approve(store, CASE0_ID, prop)

    assert refused.value.code == "variant_unavailable"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", prop["proposal_id"]) == "expired"
    assert scalar(store, "SELECT status FROM cases WHERE case_id = ?", CASE0_ID) == "needs_new_confirmation"
    assert scalar(store, "SELECT COUNT(*) FROM stock_reservations WHERE status = 'active'") == 0
    assert _approvals(store, prop) == 0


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
    assert _approvals(store, prop) == 0


@pytest.mark.parametrize("held_first", [True, False])
def test_a_quote_with_one_held_line_and_one_sold_out_line_is_closed_for_a_new_plan(
        store_target: Path | str, held_first: bool) -> None:
    """Source: the replacement being physically gone closes the quote, whichever line sorts first."""
    store = ExchangeStore(store_target)
    seed_case0(store)
    seed_second_case(store)
    bundle = store.get_case_bundle(CASE0_ID)
    prices = {i["item_id"]: i["price_cents"] for i in bundle["order_items"]}
    therm = ItemPair(THERM_ORIGINAL, THERM_GOOGLE, "Thermostat", "Thermostat", prices[THERM_ORIGINAL],
                     scalar(store, "SELECT price_cents FROM catalog_variants WHERE variant_id = ?", THERM_GOOGLE))
    held, gone = sorted([KBD_NO_BACKLIGHT, THERM_GOOGLE], reverse=not held_first)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR, therm], reason="r")
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", held)
    holder_pair = PAIR if held == KBD_NO_BACKLIGHT else therm
    holder = store.create_proposal(case_id=SECOND_CASE, item_pairs=[holder_pair], reason="r")
    customer_confirm(store, SECOND_CASE, SECOND_CUSTOMER, holder)
    supervisor_approve(store, SECOND_CASE, holder)
    run(store, "UPDATE catalog_variants SET stock_qty = 0, available = 0 WHERE variant_id = ?", gone)

    with pytest.raises(DomainGuardError) as refused:
        supervisor_approve(store, CASE0_ID, prop)

    assert refused.value.code == "variant_unavailable"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", prop["proposal_id"]) == "expired"
    assert _approvals(store, prop) == 0


def _queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, TestClient, dict[str, Any], dict[str, Any], dict[str, str]]:
    monkeypatch.delenv("EXCHANGE_REPLAY_DATABASE_URL", raising=False)
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ck.db")
    client = TestClient(app, follow_redirects=False)
    origin = {"Origin": "http://testserver"}
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin)
    client.post(f"/ui/cases/{CASE0_ID}/start", headers=origin)
    first = app.state.store.get_case_bundle(CASE0_ID)["proposals"][0]
    customer_confirm(app.state.store, CASE0_ID, _customer_of(app.state.store, CASE0_ID), first)
    form = {"proposal_id": first["proposal_id"], "proposal_version": first["version"], "terms_hash": first["terms_hash"]}
    return app.state.store, client, first, form, origin


def test_a_sold_out_approval_in_the_supervisor_queue_gets_a_fresh_quote_for_the_fallback_item(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, client, first, form, origin = _queue(tmp_path, monkeypatch)
    run(store, "UPDATE catalog_variants SET stock_qty = 0, available = 0 WHERE variant_id = ?", KBD_NO_BACKLIGHT)

    response = client.post(f"/ui/cases/{CASE0_ID}/supervisor-approve", data=form, headers=origin)

    bundle = store.get_case_bundle(CASE0_ID)
    fresh = [p for p in bundle["proposals"] if p["proposal_id"] != first["proposal_id"]]
    assert response.status_code == 303
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", first["proposal_id"]) == "expired"
    assert len(fresh) == 1 and fresh[0]["status"] == "awaiting_customer"
    assert KBD_NO_BACKLIGHT not in [pair["new_item_id"] for pair in fresh[0]["item_pairs"]]
    assert bundle["case"]["active_proposal_id"] == fresh[0]["proposal_id"]


def test_a_held_only_approval_in_the_supervisor_queue_stays_on_its_quote_and_succeeds_after_release(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, client, first, form, origin = _queue(tmp_path, monkeypatch)
    seed_second_case(store)
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    holder = store.create_proposal(case_id=SECOND_CASE, item_pairs=[PAIR], reason="r")
    customer_confirm(store, SECOND_CASE, SECOND_CUSTOMER, holder)
    supervisor_approve(store, SECOND_CASE, holder)

    refused = client.post(f"/ui/cases/{CASE0_ID}/supervisor-approve", data=form, headers=origin)

    assert refused.status_code == 409
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", first["proposal_id"]) == "awaiting_supervisor"
    assert store.get_case_bundle(CASE0_ID)["case"]["active_proposal_id"] == first["proposal_id"]
    store.record_decision(case_id=SECOND_CASE, proposal_id=holder["proposal_id"], proposal_version=holder["version"],
                          terms_hash=holder["terms_hash"], actor_role=Role.SUPERVISOR, actor_id="sup_01",
                          decision=DecisionKind.SUPERVISOR_REJECT)

    retried = client.post(f"/ui/cases/{CASE0_ID}/supervisor-approve", data=form, headers=origin)

    assert retried.status_code == 303
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", first["proposal_id"]) == "approved"


def test_a_proposal_cannot_ask_for_more_physical_units_than_exist_but_may_while_they_are_only_held(
        store_target: Path | str) -> None:
    store = ExchangeStore(store_target)
    seed_case0(store)
    seed_second_case(store)
    two_lines = [PAIR, ItemPair(THERM_ORIGINAL, KBD_NO_BACKLIGHT, "Thermostat", PAIR.new_title,
                                scalar(store, "SELECT price_cents FROM order_items WHERE item_id = ? AND order_id = ?",
                                       THERM_ORIGINAL, store.get_case_bundle(CASE0_ID)["case"]["order_id"]),
                                PAIR.new_price_cents)]
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", KBD_NO_BACKLIGHT)

    with pytest.raises(DomainGuardError) as short:
        store.create_proposal(case_id=CASE0_ID, item_pairs=two_lines, reason="r")
    assert short.value.code == "variant_unavailable"

    run(store, "UPDATE catalog_variants SET stock_qty = 2 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    holder = store.create_proposal(case_id=SECOND_CASE, item_pairs=[PAIR], reason="r")
    customer_confirm(store, SECOND_CASE, SECOND_CUSTOMER, holder)
    supervisor_approve(store, SECOND_CASE, holder)
    assert store.create_proposal(case_id=CASE0_ID, item_pairs=two_lines, reason="r")["status"] == "awaiting_customer"


def test_an_approval_that_waited_for_a_stock_lock_is_stamped_after_the_wait(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    store = ExchangeStore(url)
    seed_case0(store)
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=[PAIR], reason="r")
    customer_confirm(store, CASE0_ID, _customer_of(store, CASE0_ID), prop)
    with psycopg.connect(url) as holder:
        holder.execute("SELECT * FROM catalog_variants WHERE variant_id = %s FOR UPDATE", (KBD_NO_BACKLIGHT,))
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            approving = pool.submit(lambda: _refusal_code(store, prop))
            _wait_until_blocked(url)
            released_at = utc_now()
            holder.rollback()
            assert approving.result(timeout=30) == "approved"
        finally:
            holder.rollback()
            pool.shutdown(wait=True)

    stamped = {
        "approval": scalar(store, "SELECT created_at FROM approval_decisions WHERE proposal_id = ? AND decision = 'supervisor_approve'",
                           prop["proposal_id"]),
        "event": scalar(store, "SELECT created_at FROM audit_events WHERE proposal_id = ? AND event_type = 'supervisor_approved'",
                        prop["proposal_id"]),
        "hold": scalar(store, "SELECT created_at FROM stock_reservations WHERE proposal_id = ?", prop["proposal_id"]),
    }
    assert all(datetime.fromisoformat(v) >= released_at for v in stamped.values()), stamped
