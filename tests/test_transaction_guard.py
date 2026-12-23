"""Deterministic write-guard and invariant tests (Milestone 1 gate)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import (
    CaseStatus,
    DecisionKind,
    DomainGuardError,
    ItemPair,
    ProposalStatus,
    ReadOnlyModeError,
    Role,
)
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    KBD_WHITE_BACKLIGHT,
    THERM_GOOGLE,
    THERM_ORIGINAL,
    seed_case0,
)


def _v1_pairs() -> list[ItemPair]:
    return [
        ItemPair(
            old_item_id=KBD_ORIGINAL,
            new_item_id=KBD_NO_BACKLIGHT,
            old_title="Mechanical Keyboard",
            new_title="Mechanical Keyboard",
            old_price_cents=27233,
            new_price_cents=26916,
        ),
        ItemPair(
            old_item_id=THERM_ORIGINAL,
            new_item_id=THERM_GOOGLE,
            old_title="Smart Thermostat",
            new_title="Smart Thermostat",
            old_price_cents=26247,
            new_price_cents=24901,
        ),
    ]


def _v2_pairs() -> list[ItemPair]:
    return [
        ItemPair(
            old_item_id=KBD_ORIGINAL,
            new_item_id=KBD_WHITE_BACKLIGHT,
            old_title="Mechanical Keyboard",
            new_title="Mechanical Keyboard",
            old_price_cents=27233,
            new_price_cents=24491,
        ),
        ItemPair(
            old_item_id=THERM_ORIGINAL,
            new_item_id=THERM_GOOGLE,
            old_title="Smart Thermostat",
            new_title="Smart Thermostat",
            old_price_cents=26247,
            new_price_cents=24901,
        ),
    ]


@pytest.fixture()
def store(tmp_path: Path) -> ExchangeStore:
    s = ExchangeStore(tmp_path / "test.db")
    seed_case0(s)
    return s


def test_direct_approved_path_commits_once_and_recovers_receipt(store: ExchangeStore) -> None:
    """SCR-45: Normal approved path commits once and authorized retry returns original receipt."""
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="Initial V1 quote")
    assert prop["refund_cents"] == 1663

    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=prop["proposal_id"],
        proposal_version=1,
        terms_hash=prop["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=prop["proposal_id"],
        proposal_version=1,
        terms_hash=prop["terms_hash"],
        actor_role=Role.SUPERVISOR,
        actor_id="sup_01",
        decision=DecisionKind.SUPERVISOR_APPROVE,
    )

    res1 = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=prop["proposal_id"],
        proposal_version=1,
        terms_hash=prop["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v1_1",
    )
    assert res1.committed is True
    assert res1.idempotent_replay is False
    assert res1.receipt is not None
    assert res1.receipt.refund_cents == 1663

    bad_ver = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=prop["proposal_id"],
        proposal_version=99,
        terms_hash="wrong",
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v1_1",
    )
    assert bad_ver.committed is False

    res2 = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=prop["proposal_id"],
        proposal_version=1,
        terms_hash=prop["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v1_retry",
    )
    assert res2.committed is True
    assert res2.idempotent_replay is True
    assert res2.receipt is not None
    assert res2.receipt.receipt_id == res1.receipt.receipt_id

    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["order"]["status"] == "exchange requested"
    assert bundle["order"]["version"] == 2
    assert len([e for e in bundle["audit_events"] if e["event_type"] == "committed"]) == 1


def test_stock_change_after_approval_blocks_v1_and_requires_fresh_v2(store: ExchangeStore) -> None:
    """SCR-45 centerpiece: stock change after V1 approval blocks V1 (0 writes, blocked audit) and V2 $40.88 requires fresh approvals."""
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1 fallback")
    assert v1["refund_cents"] == 1663

    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.SUPERVISOR,
        actor_id="sup_01",
        decision=DecisionKind.SUPERVISOR_APPROVE,
    )

    DemoFaultAdapter(store).set_variant_availability(
        variant_id=KBD_NO_BACKLIGHT,
        available=False,
        actor_role=Role.DEMO_FAULT,
        case_id=CASE0_ID,
    )

    blocked = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v1_after_stock_drop",
    )
    assert blocked.committed is False
    assert blocked.details["reason_code"] == "variant_unavailable"

    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["order"]["status"] == "delivered"
    assert bundle["order"]["version"] == 1
    assert bundle["case"]["status"] == CaseStatus.NEEDS_NEW_CONFIRMATION
    assert any(
        e["event_type"] == "blocked" and "unavailable" in e["reason"].lower()
        for e in bundle["audit_events"]
    )

    v2 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="V2 white-backlight", expected_active_proposal_id=v1["proposal_id"])
    assert v2["version"] == 2
    assert v2["refund_cents"] == 4088
    assert store.get_case_bundle(CASE0_ID)["case"]["status"] == CaseStatus.NEEDS_NEW_CONFIRMATION

    stale_res = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v2_stale",
    )
    assert stale_res.committed is False
    assert store.get_case_bundle(CASE0_ID)["order"]["status"] == "delivered"

    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.SUPERVISOR,
        actor_id="sup_01",
        decision=DecisionKind.SUPERVISOR_APPROVE,
    )
    v2_res = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_v2_valid",
    )
    assert v2_res.committed is True
    assert v2_res.receipt is not None
    assert v2_res.receipt.refund_cents == 4088
    assert store.get_case_bundle(CASE0_ID)["order"]["status"] == "exchange requested"


def test_role_boundaries_customer_only_and_duplicate_line_rejection(store: ExchangeStore) -> None:
    """SCR-45: Wrong role, customer-only confirmation, duplicate order lines, and agent writer are rejected."""
    dup_pair = _v1_pairs()[0]
    with pytest.raises(DomainGuardError) as exc_dup:
        store.create_proposal(case_id=CASE0_ID, item_pairs=[dup_pair, dup_pair], reason="Dup")
    assert exc_dup.value.code == "duplicate_order_item"

    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1")

    with pytest.raises(DomainGuardError) as exc_sup_early:
        store.record_decision(
            case_id=CASE0_ID,
            proposal_id=v1["proposal_id"],
            proposal_version=1,
            terms_hash=v1["terms_hash"],
            actor_role=Role.SUPERVISOR,
            actor_id="sup_01",
            decision=DecisionKind.SUPERVISOR_APPROVE,
        )
    assert exc_sup_early.value.code == "missing_customer_confirmation"

    with pytest.raises(DomainGuardError) as exc_role:
        store.record_decision(
            case_id=CASE0_ID,
            proposal_id=v1["proposal_id"],
            proposal_version=1,
            terms_hash=v1["terms_hash"],
            actor_role=Role.AGENT,
            actor_id="agent_1",
            decision=DecisionKind.SUPERVISOR_APPROVE,
        )
    assert exc_role.value.code == "forbidden_role"

    # Customer-only confirmation cannot commit.
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    cust_only = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_cust_only",
    )
    assert cust_only.committed is False
    assert store.get_case_bundle(CASE0_ID)["order"]["status"] == "delivered"

    with pytest.raises(DomainGuardError) as exc_writer:
        store.commit_exchange(
            case_id=CASE0_ID,
            proposal_id=v1["proposal_id"],
            proposal_version=1,
            terms_hash=v1["terms_hash"],
            actor_role=Role.AGENT,
            idempotency_key="idem_agent",
        )
    assert exc_writer.value.code == "forbidden_writer"


def test_cross_case_rejection_expiry_persisted_and_terminal_preserved(store: ExchangeStore) -> None:
    """SCR-45: Expiry persists EXPIRED status & needs_new_confirmation, and stale commits preserve terminal manual_handoff."""
    t0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", ttl_seconds=60, now=t0)

    with pytest.raises(DomainGuardError) as exc_case:
        store.record_decision(
            case_id="case_other",
            proposal_id=v1["proposal_id"],
            proposal_version=1,
            terms_hash=v1["terms_hash"],
            actor_role=Role.CUSTOMER,
            actor_id=CASE0_CUSTOMER_ID,
            decision=DecisionKind.CUSTOMER_CONFIRM,
            now=t0,
        )
    assert exc_case.value.code == "cross_case_mismatch"

    with pytest.raises(DomainGuardError) as exc_exp:
        store.record_decision(
            case_id=CASE0_ID,
            proposal_id=v1["proposal_id"],
            proposal_version=1,
            terms_hash=v1["terms_hash"],
            actor_role=Role.CUSTOMER,
            actor_id=CASE0_CUSTOMER_ID,
            decision=DecisionKind.CUSTOMER_CONFIRM,
            now=t0 + timedelta(seconds=120),
        )
    assert exc_exp.value.code == "proposal_expired"
    b_exp = store.get_case_bundle(CASE0_ID)
    assert b_exp["proposals"][0]["status"] == ProposalStatus.EXPIRED
    assert b_exp["case"]["status"] == CaseStatus.NEEDS_NEW_CONFIRMATION
    assert any(e["event_type"] == "proposal_expired" for e in b_exp["audit_events"])

    v2 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="V2", now=t0, expected_active_proposal_id=v1["proposal_id"])
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_DECLINE,
        reason="Customer declined",
        now=t0,
    )
    stale_commit = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_after_decline",
        now=t0,
    )
    assert stale_commit.committed is False
    b_final = store.get_case_bundle(CASE0_ID)
    assert b_final["case"]["status"] == CaseStatus.MANUAL_HANDOFF
    assert b_final["order"]["status"] == "delivered"

    # Terminal case cannot be overwritten by transition_to_handoff or claim_case_start.
    assert store.transition_to_handoff(case_id=CASE0_ID, reason="Attempt overwrite") is False
    assert store.claim_case_start(case_id=CASE0_ID)["action"] == "manual_handoff"

    store.read_only = True
    with pytest.raises(ReadOnlyModeError):
        store.create_proposal(case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="Blocked RO", now=t0)


def _approved_v1(store: ExchangeStore) -> dict:
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1")
    for role, actor, decision in (
        (Role.CUSTOMER, CASE0_CUSTOMER_ID, DecisionKind.CUSTOMER_CONFIRM),
        (Role.SUPERVISOR, "sup_01", DecisionKind.SUPERVISOR_APPROVE),
    ):
        store.record_decision(
            case_id=CASE0_ID, proposal_id=v1["proposal_id"], proposal_version=1, terms_hash=v1["terms_hash"],
            actor_role=role, actor_id=actor, decision=decision,
        )
    return v1


@pytest.mark.parametrize(
    ("case_update", "reason_code"),
    [
        ("status = 'manual_handoff'", "case_terminal"),
        ("active_proposal_id = NULL", "not_active_proposal"),
    ],
)
def test_commit_refuses_an_approved_proposal_the_case_no_longer_holds(
    store: ExchangeStore, case_update: str, reason_code: str
) -> None:
    """EXR-3 review: the writer re-reads case state, so a fully approved quote still cannot commit after the case moved on."""
    v1 = _approved_v1(store)
    with store._tx(immediate=True) as conn:
        conn.execute(f"UPDATE cases SET {case_update} WHERE case_id = ?", (CASE0_ID,))
    result = store.commit_exchange(
        case_id=CASE0_ID, proposal_id=v1["proposal_id"], proposal_version=1, terms_hash=v1["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT, idempotency_key="idem_moved_on",
    )
    bundle = store.get_case_bundle(CASE0_ID)
    assert result.committed is False
    assert result.receipt is None
    assert bundle["order"]["status"] == "delivered"
    assert bundle["order"]["version"] == 1
    assert bundle["receipt"] is None
    assert [e["details"]["reason_code"] for e in bundle["audit_events"] if e["event_type"] == "blocked"] == [reason_code]
