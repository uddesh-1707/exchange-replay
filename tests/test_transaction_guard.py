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
    Role,
)
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, seed_case0


def _v1_pairs() -> list[ItemPair]:
    return [
        ItemPair(
            old_item_id="item_kbd_1",
            new_item_id="var_kbd_no_backlight",
            old_title="Mechanical Keyboard (Original)",
            new_title="Clicky Full-Size Keyboard (No Backlight)",
            old_price_cents=27233,
            new_price_cents=26916,
        ),
        ItemPair(
            old_item_id="item_therm_1",
            new_item_id="var_therm_google",
            old_title="Smart Thermostat (Original)",
            new_title="Smart Thermostat (Google Home Compatible)",
            old_price_cents=26247,
            new_price_cents=24901,
        ),
    ]


def _v2_pairs() -> list[ItemPair]:
    return [
        ItemPair(
            old_item_id="item_kbd_1",
            new_item_id="var_kbd_white_backlight",
            old_title="Mechanical Keyboard (Original)",
            new_title="Clicky Full-Size Keyboard (White Backlight)",
            old_price_cents=27233,
            new_price_cents=24491,
        ),
        ItemPair(
            old_item_id="item_therm_1",
            new_item_id="var_therm_google",
            old_title="Smart Thermostat (Original)",
            new_title="Smart Thermostat (Google Home Compatible)",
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

    # Post-commit retry / duplicate receipt recovery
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
    committed_audits = [e for e in bundle["audit_events"] if e["event_type"] == "committed"]
    assert len(committed_audits) == 1


def test_stock_change_after_approval_blocks_v1_and_requires_fresh_v2(store: ExchangeStore) -> None:
    """SCR-45 centerpiece: stock change after V1 approval blocks V1 (0 writes) and V2 $40.88 requires fresh approvals."""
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

    # Demo-only stock change makes no-backlight keyboard unavailable after approval.
    faults = DemoFaultAdapter(store)
    faults.set_variant_availability(
        variant_id="var_kbd_no_backlight",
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

    # Propose V2 with white-backlight keyboard ($40.88 refund).
    v2 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="V2 white-backlight")
    assert v2["version"] == 2
    assert v2["refund_cents"] == 4088

    # V1 approval / stale terms cannot commit V2.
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

    # Fresh customer and supervisor approvals allow V2 to commit once.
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


def test_role_boundaries_and_customer_only_block(store: ExchangeStore) -> None:
    """SCR-45: Wrong role, agent writer call, and customer-only confirmation are rejected."""
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1")

    # Supervisor cannot approve before customer confirms.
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

    # Customer cannot approve as supervisor, agent cannot confirm or approve.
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

    # Customer confirms only; commit must be blocked.
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    res = store.commit_exchange(
        case_id=CASE0_ID,
        proposal_id=v1["proposal_id"],
        proposal_version=1,
        terms_hash=v1["terms_hash"],
        actor_role=Role.SYSTEM_COMMIT,
        idempotency_key="idem_cust_only",
    )
    assert res.committed is False
    assert store.get_case_bundle(CASE0_ID)["order"]["status"] == "delivered"

    # Agent cannot invoke writer directly.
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


def test_cross_case_rejection_and_expiry(store: ExchangeStore) -> None:
    """SCR-45: Cross-case approval, rejection -> manual handoff, and expiry leave order delivered."""
    t0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", ttl_seconds=60, now=t0)

    # Cross-case mismatch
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

    # Expiry check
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
    assert store.get_case_bundle(CASE0_ID)["order"]["status"] == "delivered"

    # New proposal declined by customer -> manual handoff
    v2 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="V2", now=t0)
    store.record_decision(
        case_id=CASE0_ID,
        proposal_id=v2["proposal_id"],
        proposal_version=2,
        terms_hash=v2["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=CASE0_CUSTOMER_ID,
        decision=DecisionKind.CUSTOMER_DECLINE,
        reason="Customer prefers manual review",
        now=t0,
    )
    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["case"]["status"] == CaseStatus.MANUAL_HANDOFF
    assert bundle["proposals"][-1]["status"] == ProposalStatus.REJECTED
    assert bundle["order"]["status"] == "delivered"
