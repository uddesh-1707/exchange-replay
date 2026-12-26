"""Helpers shared by the store tests that run on either backend."""

from __future__ import annotations

from typing import Any

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import DecisionKind, ItemPair, Role
from exchange_replay.fixtures.case0 import CASE0_ID, KBD_NO_BACKLIGHT, KBD_ORIGINAL

PAIR = ItemPair(KBD_ORIGINAL, KBD_NO_BACKLIGHT, "Mechanical Keyboard", "Mechanical Keyboard", 27233, 26916)
SECOND_CASE = "case_last_unit"
SECOND_CUSTOMER = "cust_two"


def scalar(store: ExchangeStore, sql: str, *args: object) -> Any:
    conn = store._connect()
    try:
        row = conn.execute(sql, args).fetchone()
        return None if row is None else list(dict(row).values())[0]
    finally:
        conn.close()


def run(store: ExchangeStore, sql: str, *args: object) -> None:
    with store._tx(immediate=True) as conn:
        conn.execute(sql, args)


def seed_second_case(store: ExchangeStore) -> None:
    """A second customer with the same order lines, so two cases can ask for the same replacement."""
    with store._tx(immediate=True) as conn:
        case0 = conn.execute("SELECT * FROM cases WHERE case_id = ?", (CASE0_ID,)).fetchone()
        customer = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (case0["customer_id"],)).fetchone()
        order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (case0["order_id"],)).fetchone()
        conn.execute("INSERT INTO customers VALUES (?, ?, ?, ?)",
                     (SECOND_CUSTOMER, customer["name"], customer["email_masked"], customer["zip_code"]))
        conn.execute("INSERT INTO orders VALUES ('#W_TWO', ?, ?, 1, ?, ?, ?)",
                     (SECOND_CUSTOMER, order["status"], order["payment_method_id"], order["payment_masked"], order["updated_at"]))
        conn.execute(
            "INSERT INTO order_items SELECT '#W_TWO', item_id, variant_id, title, price_cents "
            "FROM order_items WHERE order_id = ?", (case0["order_id"],))
        conn.execute(
            "INSERT INTO cases VALUES (?, ?, '#W_TWO', ?, NULL, NULL, ?, ?)",
            (SECOND_CASE, SECOND_CUSTOMER, case0["status"], case0["created_at"], case0["updated_at"]))


def customer_confirm(store: ExchangeStore, case_id: str, customer_id: str, prop: dict[str, Any]) -> None:
    store.record_decision(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                          terms_hash=prop["terms_hash"], actor_role=Role.CUSTOMER, actor_id=customer_id,
                          decision=DecisionKind.CUSTOMER_CONFIRM)


def supervisor_approve(store: ExchangeStore, case_id: str, prop: dict[str, Any], **kwargs: Any) -> None:
    store.record_decision(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                          terms_hash=prop["terms_hash"], actor_role=Role.SUPERVISOR, actor_id="sup_01",
                          decision=DecisionKind.SUPERVISOR_APPROVE, **kwargs)


def approved(store: ExchangeStore, case_id: str, customer_id: str) -> dict[str, Any]:
    prop = store.create_proposal(case_id=case_id, item_pairs=[PAIR], reason="Replacement")
    customer_confirm(store, case_id, customer_id, prop)
    supervisor_approve(store, case_id, prop)
    return prop


def commit(store: ExchangeStore, case_id: str, prop: dict[str, Any]):
    return store.commit_exchange(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                                 terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT,
                                 idempotency_key=f"idem_{case_id}")
