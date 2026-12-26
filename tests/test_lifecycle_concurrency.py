"""Concurrent lifecycle attempts must not replace a current quote."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
import time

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
        def first_start():
            return runners[0].start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)

        def second_start():
            assert entered.wait(timeout=10)
            attempted.set()
            return runners[1].start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(first_start), pool.submit(second_start)
            results = [first.result(), second.result()]
        assert any(result.get("outcome") in ("already_active", "in_progress") for result in results)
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


def test_a_case_lock_never_waits_and_never_touches_other_cases(tmp_path: Path) -> None:
    """EXR-44 review: lock per case, and no caller queues behind a run that is inside a model call."""
    db = tmp_path / "ex.db"
    store = ExchangeStore(db)
    seed_case0(store)
    runner = ExchangeWorkflowRunner(store, str(tmp_path / "checkpoint.db"))
    try:
        with runner._lifecycle_lock("case_a") as first:
            assert first is True
            with runner._lifecycle_lock("case_b") as other:
                assert other is True
            started = time.monotonic()
            with runner._lifecycle_lock("case_a") as second:
                assert second is False
            assert time.monotonic() - started < 1.0
            result = runner.start_case(case_id="case_a", customer_id="c", order_id="o")
            assert result == {"outcome": "in_progress"}
            assert runner.resume_case(case_id="case_a") == {"outcome": "in_progress"}
        with runner._lifecycle_lock("case_a") as released:
            assert released is True
    finally:
        runner.close()


def test_a_start_that_is_inside_a_model_call_does_not_block_another_start(tmp_path: Path) -> None:
    """EXR-44 review: a second start on the same case returns while the first waits on its model."""
    db, ckpt = tmp_path / "ex.db", tmp_path / "checkpoint.db"
    store = ExchangeStore(db)
    seed_case0(store)
    in_model, release = Event(), Event()

    class SlowDriver(ScriptedNoKeyDriver):
        def next_action(self, context, observations):
            if not observations:
                in_model.set()
                assert release.wait(timeout=10)
            return super().next_action(context, observations)

    slow = ExchangeWorkflowRunner(ExchangeStore(db), str(ckpt), driver=SlowDriver())
    other = ExchangeWorkflowRunner(ExchangeStore(db), str(ckpt))
    kwargs = dict(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(lambda: slow.start_case(**kwargs))
            assert in_model.wait(timeout=10)
            started = time.monotonic()
            assert other.start_case(**kwargs) == {"outcome": "in_progress"}
            assert time.monotonic() - started < 1.0
            release.set()
            assert running.result(timeout=20)["__interrupt__"]
        assert len(store.get_case_bundle(CASE0_ID)["proposals"]) == 1
    finally:
        release.set()
        slow.close()
        other.close()
