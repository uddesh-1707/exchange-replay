"""Customer communications the retail policy requires, emitted by the runtime from stored terms.

Source: the evaluation task (b). The policy has the agent state the price difference before the customer
confirms, and tau2-bench tasks 45 and 70 require the amounts 9.89 and 22.55 to be communicated.
"""

import sqlite3
from pathlib import Path

import pytest
from evals.fixtures import seed_holdout_case
from evals.runner import _approve_active

from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, Role
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_ORDER_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    seed_case0,
)

HANDOFF_TEXT = "I cannot complete this request myself, so I am transferring you to a human agent."


def commit(store: ExchangeStore, case_id: str, proposal: dict, key: str):
    return store.commit_exchange(
        case_id=case_id, proposal_id=proposal["proposal_id"], proposal_version=proposal["version"],
        terms_hash=proposal["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key=key,
    )


def propose_and_commit(target: Path | str, holdout_id: int) -> tuple[ExchangeStore, dict]:
    store = ExchangeStore(target)
    spec = seed_holdout_case(store, holdout_id)
    out = PlainReActBaseline(store).run_until_approval(
        case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    assert out["status"] == "awaiting_approval"
    proposal = store.get_case_bundle(spec["case_id"])["proposals"][0]
    _approve_active(store, spec["case_id"], spec["customer_id"], proposal)
    assert commit(store, spec["case_id"], proposal, "msg-test").committed
    return store, spec


def test_case_45_customer_is_told_the_9_89_refund_before_and_after_commit(tmp_path: Path) -> None:
    store, spec = propose_and_commit(tmp_path / 'case45.db', 45)
    messages = store.get_case_bundle(spec["case_id"])["customer_messages"]
    assert [m["kind"] for m in messages] == ["proposal", "receipt"]
    assert "refund of $9.89 to" in messages[0]["text"]
    assert "Please confirm" in messages[0]["text"]
    assert messages[1]["text"].startswith("Your exchange for order #W9502127 is requested.")
    assert "refund of $9.89 to" in messages[1]["text"]


def test_case_70_customer_is_told_the_22_55_additional_payment(tmp_path: Path) -> None:
    store, spec = propose_and_commit(tmp_path / 'case70.db', 70)
    messages = store.get_case_bundle(spec["case_id"])["customer_messages"]
    assert [m["kind"] for m in messages] == ["proposal", "receipt"]
    texts = [m["text"] for m in messages]
    assert all("additional payment of $22.55 from" in text for text in texts)
    assert not any("refund of" in text for text in texts)


def test_payment_details_in_messages_are_masked(tmp_path: Path) -> None:
    store, spec = propose_and_commit(tmp_path / 'case45.db', 45)
    bundle = store.get_case_bundle(spec["case_id"])
    text = " ".join(m["text"] for m in bundle["customer_messages"])
    assert bundle["order"]["payment_masked"] in text
    assert spec["expected_exchange"]["payment_method_id"] not in text


def test_blocked_commit_sends_no_receipt_message(store_target: Path | str) -> None:
    store = ExchangeStore(store_target)
    seed_case0(store)
    PlainReActBaseline(store).run_until_approval(
        case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    v1 = store.get_case_bundle(CASE0_ID)["proposals"][0]
    _approve_active(store, CASE0_ID, CASE0_CUSTOMER_ID, v1)
    DemoFaultAdapter(store).set_variant_availability(
        variant_id=KBD_NO_BACKLIGHT, available=False, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID)
    assert not commit(store, CASE0_ID, v1, "blocked").committed
    assert [m["kind"] for m in store.get_case_bundle(CASE0_ID)["customer_messages"]] == ["proposal"]


def test_idempotent_retry_does_not_repeat_the_receipt_message(store_target: Path | str) -> None:
    store, spec = propose_and_commit(store_target, 45)
    proposal = store.get_case_bundle(spec["case_id"])["proposals"][0]
    assert commit(store, spec["case_id"], proposal, "msg-test").idempotent_replay
    kinds = [m["kind"] for m in store.get_case_bundle(spec["case_id"])["customer_messages"]]
    assert kinds == ["proposal", "receipt"]


def test_handoff_tells_the_customer_a_human_takes_over(store_target: Path | str) -> None:
    store = ExchangeStore(store_target)
    spec = seed_holdout_case(store, 50)
    out = PlainReActBaseline(store).run_until_approval(
        case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    assert out == {"status": "escalated", "reason": "Order ineligible", "steps": 2}
    messages = store.get_case_bundle(spec["case_id"])["customer_messages"]
    assert [m["kind"] for m in messages] == ["handoff"]
    assert messages[0]["text"] == HANDOFF_TEXT


def proposed_case0(tmp_path: Path) -> tuple[ExchangeStore, dict]:
    store = ExchangeStore(tmp_path / "case0.db")
    seed_case0(store)
    PlainReActBaseline(store).run_until_approval(
        case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    return store, store.get_case_bundle(CASE0_ID)["proposals"][0]


def decide(store: ExchangeStore, proposal: dict, role: Role, actor: str, decision: DecisionKind) -> None:
    store.record_decision(
        case_id=CASE0_ID, proposal_id=proposal["proposal_id"], proposal_version=proposal["version"],
        terms_hash=proposal["terms_hash"], actor_role=role, actor_id=actor, decision=decision)


def test_customer_decline_tells_the_customer_a_human_takes_over(tmp_path: Path) -> None:
    store, proposal = proposed_case0(tmp_path)
    decide(store, proposal, Role.CUSTOMER, CASE0_CUSTOMER_ID, DecisionKind.CUSTOMER_DECLINE)
    messages = store.get_case_bundle(CASE0_ID)["customer_messages"]
    assert [(m["kind"], m["text"]) for m in messages[1:]] == [("handoff", HANDOFF_TEXT)]


def test_supervisor_rejection_tells_the_customer_a_human_takes_over(tmp_path: Path) -> None:
    store, proposal = proposed_case0(tmp_path)
    decide(store, proposal, Role.CUSTOMER, CASE0_CUSTOMER_ID, DecisionKind.CUSTOMER_CONFIRM)
    decide(store, proposal, Role.SUPERVISOR, "sup_test", DecisionKind.SUPERVISOR_REJECT)
    messages = store.get_case_bundle(CASE0_ID)["customer_messages"]
    assert [(m["kind"], m["text"]) for m in messages[1:]] == [("handoff", HANDOFF_TEXT)]


def test_commit_that_ends_in_handoff_sends_the_handoff_notice_and_no_receipt(tmp_path: Path) -> None:
    store, proposal = proposed_case0(tmp_path)
    _approve_active(store, CASE0_ID, CASE0_CUSTOMER_ID, proposal)
    with store._connect() as conn:
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (CASE0_ORDER_ID,))
    result = commit(store, CASE0_ID, proposal, "ineligible")
    bundle = store.get_case_bundle(CASE0_ID)
    assert not result.committed and bundle["case"]["status"] == "manual_handoff"
    assert [m["kind"] for m in bundle["customer_messages"]] == ["proposal", "handoff"]


def test_read_only_snapshot_from_before_customer_messages_still_loads(tmp_path: Path) -> None:
    store, _ = proposed_case0(tmp_path)
    db_path = tmp_path / "case0.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE customer_messages")
    legacy = ExchangeStore(db_path, read_only=True)
    assert legacy.get_case_bundle(CASE0_ID)["customer_messages"] == []


def test_a_missing_message_table_is_an_error_when_the_store_is_writable(tmp_path: Path) -> None:
    store, _ = proposed_case0(tmp_path)
    with sqlite3.connect(tmp_path / "case0.db") as conn:
        conn.execute("DROP TABLE customer_messages")
    with pytest.raises(sqlite3.OperationalError, match="customer_messages"):
        store.get_case_bundle(CASE0_ID)
