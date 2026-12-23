"""Concurrent lifecycle attempts must not replace a current quote."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from threading import Barrier, Event

import pytest

from exchange_replay.agent.graph import ExchangeWorkflowRunner, ScriptedNoKeyDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import DecisionKind, DomainGuardError, ItemPair, Role
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_ORDER_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    THERM_GOOGLE,
    THERM_ORIGINAL,
    seed_case0,
)


def test_competing_starts_preserve_one_active_quote(tmp_path: Path) -> None:
    """SCR-45: overlapping starts and stale handoff cannot supersede a pending quote."""
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)
    pairs = [
        ItemPair(KBD_ORIGINAL, KBD_NO_BACKLIGHT, "Mechanical Keyboard", "Mechanical Keyboard", 27233, 26916),
        ItemPair(THERM_ORIGINAL, THERM_GOOGLE, "Smart Thermostat", "Smart Thermostat", 26247, 24901),
    ]
    barrier = Barrier(2)

    def attempt():
        assert store.claim_case_start(case_id=CASE0_ID)["action"] == "start"
        barrier.wait()
        try:
            return store.create_proposal(case_id=CASE0_ID, item_pairs=pairs, reason="V1")
        except DomainGuardError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert "active_proposal_changed" in results
    proposal = next(result for result in results if isinstance(result, dict))
    assert not store.transition_to_handoff(case_id=CASE0_ID, reason="stale start")
    assert not store.transition_to_handoff(case_id=CASE0_ID, reason="pending quote", expected_active_proposal_id=proposal["proposal_id"])
    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["case"]["active_proposal_id"] == proposal["proposal_id"]
    assert bundle["proposals"][0]["status"] == "awaiting_customer"
    assert bundle["order"]["status"] == "delivered"


def test_overlapping_workflow_starts_keep_resumable_checkpoint(tmp_path: Path) -> None:
    """SCR-45: competing starts leave the winning proposal and approval checkpoint usable."""
    db, ckpt = tmp_path / "ex.db", tmp_path / "checkpoint.db"
    store = ExchangeStore(db)
    seed_case0(store)
    entered, attempted = Event(), Event()

    class CoordinatedDriver(ScriptedNoKeyDriver):
        def next_action(self, context, observations):
            if not observations:
                entered.set()
                assert attempted.wait(timeout=10)
            return super().next_action(context, observations)

    runners = [ExchangeWorkflowRunner(ExchangeStore(db), str(ckpt), driver=CoordinatedDriver()),
               ExchangeWorkflowRunner(ExchangeStore(db), str(ckpt))]
    try:
        lock_path = str(db.resolve()) + ".lifecycle-lock"
        with runners[0]._lifecycle_lock():
            with sqlite3.connect(lock_path, timeout=0, isolation_level=None) as contender:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    contender.execute("BEGIN IMMEDIATE")

        def first_start():
            return runners[0].start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)

        def second_start():
            assert entered.wait(timeout=10)
            attempted.set()
            return runners[1].start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(first_start), pool.submit(second_start)
            results = [first.result(), second.result()]
        assert any(result.get("outcome") == "already_active" for result in results)
        bundle = store.get_case_bundle(CASE0_ID)
        assert len(bundle["proposals"]) == 1
        prop = bundle["proposals"][0]
        assert bundle["case"]["active_proposal_id"] == prop["proposal_id"]
        for role, actor, decision in ((Role.CUSTOMER, CASE0_CUSTOMER_ID, DecisionKind.CUSTOMER_CONFIRM),
                                      (Role.SUPERVISOR, "sup_local", DecisionKind.SUPERVISOR_APPROVE)):
            store.record_decision(case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                                  terms_hash=prop["terms_hash"], actor_role=role, actor_id=actor, decision=decision)
        result = runners[0].resume_case(case_id=CASE0_ID)
        assert result["outcome"] == "committed"
        assert store.get_case_bundle(CASE0_ID)["order"]["version"] == 2
    finally:
        for runner in runners:
            runner.close()
