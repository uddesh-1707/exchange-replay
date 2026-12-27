"""EXR-52 part 1: a stateful property test of the approval-to-commit path of ExchangeStore.

Hypothesis interleaves proposals, both approvals, stock and price faults, commits from two clients (also racing on
threads), a crash after commit and its recovery. The store comes from the ``exchange_backend`` fixture so a Postgres
backend can run the same machine by providing another factory.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, DomainGuardError, ItemPair, Role
from exchange_replay.domain.pg import PgConnection, close_pool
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

STOCK_VARIANTS = [KBD_NO_BACKLIGHT, KBD_WHITE_BACKLIGHT, THERM_GOOGLE]
OLD_PRICES = {KBD_ORIGINAL: 27233, THERM_ORIGINAL: 26247}
OLD_TITLES = {KBD_ORIGINAL: "Mechanical Keyboard", THERM_ORIGINAL: "Smart Thermostat"}
NEW_TITLES = {KBD_NO_BACKLIGHT: "Mechanical Keyboard", KBD_WHITE_BACKLIGHT: "Mechanical Keyboard", THERM_GOOGLE: "Smart Thermostat"}
SUPERVISOR_ID = "sup_local"
STATS_PATH_ENV = "STATEFUL_STATS_PATH"


class Backend(Protocol):
    """What the machine needs from a store backend; PostgresBackend implements the same four members."""

    def open(self) -> ExchangeStore: ...
    def set_price(self, variant_id: str, cents: int) -> None: ...
    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]: ...
    def close(self) -> None: ...


class SqliteBackend:
    def __init__(self, path: Path) -> None:
        self.path = path

    def open(self) -> ExchangeStore:
        return ExchangeStore(self.path)

    def set_price(self, variant_id: str, cents: int) -> None:
        conn = sqlite3.connect(self.path, timeout=10.0)
        try:
            with conn:
                conn.execute("UPDATE catalog_variants SET price_cents = ? WHERE variant_id = ?", (cents, variant_id))
        finally:
            conn.close()

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def close(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            Path(str(self.path) + suffix).unlink(missing_ok=True)


class PostgresBackend:
    """One database per example, cloned from a seeded template so an example costs a file copy, not a migration."""

    def __init__(self, server: Any, template: str) -> None:
        import psycopg

        self.server = server
        self.name = f"ex_{uuid.uuid4().hex[:12]}"
        with psycopg.connect(server.url("postgres"), autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{self.name}" TEMPLATE "{template}"')
        self.url = server.url(self.name)

    def open(self) -> ExchangeStore:
        return ExchangeStore(self.url)

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        conn = PgConnection(self.url)
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def set_price(self, variant_id: str, cents: int) -> None:
        conn = PgConnection(self.url)
        try:
            conn.execute("UPDATE catalog_variants SET price_cents = ? WHERE variant_id = ?", (cents, variant_id))
        finally:
            conn.close()

    def close(self) -> None:
        import psycopg

        close_pool(self.url)
        with psycopg.connect(self.server.url("postgres"), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE "{self.name}" WITH (FORCE)')


def _seeded_sqlite_template(root: Path) -> Path:
    template = root / "template.db"
    seed_case0(ExchangeStore(template))
    conn = sqlite3.connect(template)
    with conn:
        # One unit each, so a single commit can take the last unit and a second would drive stock below zero.
        marks = ",".join("?" * len(STOCK_VARIANTS))
        conn.execute(f"UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id IN ({marks})", STOCK_VARIANTS)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    return template


@pytest.fixture(scope="module", params=["sqlite", "postgres"])
def exchange_backend(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Callable[[], Backend]:
    """Factory of a fresh case-0 backend per example, copied from one seeded template so examples stay cheap."""
    counter = iter(range(10**9))
    if request.param == "postgres":
        server = request.getfixturevalue("pg_server")
        template = f"tmpl_{uuid.uuid4().hex[:12]}"
        import psycopg

        with psycopg.connect(server.url("postgres"), autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{template}"')
        seeded = ExchangeStore(server.url(template))
        seed_case0(seeded)
        marks = ",".join("?" * len(STOCK_VARIANTS))
        with seeded._tx() as conn:
            conn.execute(f"UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id IN ({marks})", STOCK_VARIANTS)
        close_pool(server.url(template))  # CREATE DATABASE ... TEMPLATE needs the template to have no sessions
        return lambda: PostgresBackend(server, template)

    root = tmp_path_factory.mktemp("approval-machine")
    template_path = _seeded_sqlite_template(root)

    def make() -> Backend:
        path = root / f"ex{next(counter)}.db"
        shutil.copyfile(template_path, path)
        return SqliteBackend(path)

    return make


class Stats:
    """Interleavings explored in one run: examples started, steps taken, and each rule's count."""

    def __init__(self) -> None:
        self.examples = 0
        self.steps = 0
        self.rules: Counter[str] = Counter()
        self.commits = 0
        self.fresh_commits = 0
        self.races = 0
        self.crash_recoveries = 0

    def as_dict(self) -> dict[str, Any]:
        return {"examples": self.examples, "steps": self.steps, "commits": self.commits, "fresh_commits": self.fresh_commits, "races": self.races,
                "crash_recoveries": self.crash_recoveries, "rules": dict(self.rules),
                "profile": os.environ.get("HYPOTHESIS_PROFILE", "fast")}


def make_machine(backend_factory: Callable[[], Backend], stats: Stats) -> type[RuleBasedStateMachine]:
    class ApprovalMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            stats.examples += 1
            self.backend = backend_factory()
            self.clients = [self.backend.open(), self.backend.open()]
            self.proposals: list[dict[str, Any]] = []
            self.committed: dict[str, str] = {}  # proposal_id -> receipt_id seen by any client
            self.crashed: list[str] = []  # proposal ids whose commit result a client lost

        def teardown(self) -> None:
            self.backend.close()

        def _count(self, name: str) -> None:
            stats.steps += 1
            stats.rules[name] += 1

        def _active_id(self) -> str | None:
            return self.backend.query("SELECT active_proposal_id FROM cases WHERE case_id = ?", (CASE0_ID,))[0]["active_proposal_id"]

        def _price(self, variant_id: str) -> int:
            return self.backend.query("SELECT price_cents FROM catalog_variants WHERE variant_id = ?", (variant_id,))[0]["price_cents"]

        def _pairs(self, keyboard: str) -> list[ItemPair]:
            return [ItemPair(old, new, OLD_TITLES[old], NEW_TITLES[new], OLD_PRICES[old], self._price(new))
                    for old, new in ((KBD_ORIGINAL, keyboard), (THERM_ORIGINAL, THERM_GOOGLE))]

        def _propose(self, client: ExchangeStore, keyboard: str) -> dict[str, Any] | str:
            try:
                created = client.create_proposal(case_id=CASE0_ID, item_pairs=self._pairs(keyboard), reason="machine",
                                                 expected_active_proposal_id=self._active_id())
            except DomainGuardError as exc:
                return exc.code
            self.proposals.append(created)
            return created

        def _decide(self, client: ExchangeStore, prop: dict[str, Any], kind: DecisionKind) -> str:
            customer = kind == DecisionKind.CUSTOMER_CONFIRM
            try:
                client.record_decision(case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                                       terms_hash=prop["terms_hash"], decision=kind,
                                       actor_role=Role.CUSTOMER if customer else Role.SUPERVISOR,
                                       actor_id=CASE0_CUSTOMER_ID if customer else SUPERVISOR_ID)
            except DomainGuardError as exc:
                return exc.code
            return "ok"

        def _commit(self, client: ExchangeStore, prop: dict[str, Any], key: str) -> Any:
            try:
                result = client.commit_exchange(case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                                                terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key=key)
            except DomainGuardError as exc:
                return exc.code
            if result.committed:
                stats.commits += 1
                stats.fresh_commits += not result.idempotent_replay
                seen = self.committed.setdefault(prop["proposal_id"], result.receipt.receipt_id)
                assert seen == result.receipt.receipt_id, "two different receipts were handed out for one proposal"
            return result

        @rule(client=st.integers(0, 1), keyboard=st.sampled_from([KBD_NO_BACKLIGHT, KBD_WHITE_BACKLIGHT]))
        def propose(self, client: int, keyboard: str) -> None:
            self._count("propose")
            self._propose(self.clients[client], keyboard)

        @precondition(lambda self: self.proposals)
        @rule(client=st.integers(0, 1), data=st.data())
        def customer_approve(self, client: int, data: Any) -> None:
            self._count("customer_approve")
            self._decide(self.clients[client], data.draw(st.sampled_from(self.proposals)), DecisionKind.CUSTOMER_CONFIRM)

        @precondition(lambda self: self.proposals)
        @rule(client=st.integers(0, 1), data=st.data())
        def supervisor_approve(self, client: int, data: Any) -> None:
            self._count("supervisor_approve")
            self._decide(self.clients[client], data.draw(st.sampled_from(self.proposals)), DecisionKind.SUPERVISOR_APPROVE)

        # Stock is out one time in four: approval now reserves units, so a machine that is out half the time never approves.
        @rule(variant=st.sampled_from(STOCK_VARIANTS), available=st.sampled_from([True, True, True, False]))
        def stock_fault(self, variant: str, available: bool) -> None:
            self._count("stock_fault")
            DemoFaultAdapter(self.clients[0]).set_variant_availability(
                variant_id=variant, available=available, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID)

        @rule(variant=st.sampled_from(STOCK_VARIANTS), delta=st.sampled_from([-500, -1, 1, 500]))
        def price_fault(self, variant: str, delta: int) -> None:
            self._count("price_fault")
            self.backend.set_price(variant, max(1, self._price(variant) + delta))

        @precondition(lambda self: self.proposals)
        @rule(client=st.integers(0, 1), data=st.data())
        def commit(self, client: int, data: Any) -> None:
            self._count("commit")
            prop = data.draw(st.sampled_from(self.proposals))
            self._commit(self.clients[client], prop, f"key-{prop['proposal_id']}-{client}")

        @precondition(lambda self: self.proposals)
        @rule(data=st.data())
        def commit_then_crash(self, data: Any) -> None:
            """The client commits, then dies before it sees the answer: only the durable store remembers."""
            self._count("commit_then_crash")
            prop = data.draw(st.sampled_from(self.proposals))
            self._commit(self.clients[0], prop, f"key-{prop['proposal_id']}-crash")
            self.clients[0] = self.backend.open()
            self.crashed.append(prop["proposal_id"])

        @precondition(lambda self: self.crashed)
        @rule()
        def recover(self) -> None:
            """A restarted client retries with the same key; a commit that happened must come back as the one receipt."""
            self._count("recover")
            stats.crash_recoveries += 1
            proposal_id = self.crashed.pop()
            prop = next(p for p in self.proposals if p["proposal_id"] == proposal_id)
            before = self.backend.query("SELECT receipt_id FROM receipts WHERE proposal_id = ?", (proposal_id,))
            result = self._commit(self.backend.open(), prop, f"key-{proposal_id}-crash")
            if before:
                assert not isinstance(result, str) and result.committed and result.idempotent_replay
                assert result.receipt.receipt_id == before[0]["receipt_id"]

        @precondition(lambda self: self.proposals)
        @rule()
        def resume(self) -> None:
            """A resumed case re-reads durable state and retries the commit of its active proposal."""
            self._count("resume")
            active_id = self._active_id()
            active = next((p for p in self.proposals if p["proposal_id"] == active_id), None)
            if active is not None:
                self._commit(self.backend.open(), active, f"key-{active_id}-resume")

        @precondition(lambda self: self.proposals)
        @rule(kind=st.sampled_from(["commit", "customer", "supervisor", "propose"]), data=st.data())
        def race(self, kind: str, data: Any) -> None:
            """Two clients issue the same operation at once on separate threads and connections."""
            self._count(f"race_{kind}")
            stats.races += 1
            prop = data.draw(st.sampled_from(self.proposals))
            barrier = threading.Barrier(2)

            def attempt(index: int) -> Any:
                barrier.wait(timeout=10)
                client = self.clients[index]
                if kind == "commit":
                    return self._commit(client, prop, f"key-{prop['proposal_id']}-race{index}")
                if kind == "customer":
                    return self._decide(client, prop, DecisionKind.CUSTOMER_CONFIRM)
                if kind == "supervisor":
                    return self._decide(client, prop, DecisionKind.SUPERVISOR_APPROVE)
                return self._propose(client, KBD_NO_BACKLIGHT)

            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = [f.result() for f in [pool.submit(attempt, i) for i in range(2)]]
            if kind in ("customer", "supervisor"):
                assert outcomes.count("ok") <= 1, "one decision was recorded twice"
            if kind == "propose":
                assert sum(isinstance(o, dict) for o in outcomes) <= 1, "two clients replaced the same active quote"

        @invariant()
        def one_write_and_one_receipt_per_proposal(self) -> None:
            receipts = self.backend.query("SELECT proposal_id, COUNT(*) AS n FROM receipts GROUP BY proposal_id")
            assert all(r["n"] == 1 for r in receipts)
            order = self.backend.query("SELECT version FROM orders")[0]
            assert order["version"] - 1 == len(receipts), "order writes and receipts diverged"
            assert len(receipts) <= 1

        @invariant()
        def commit_needs_both_approvals_on_current_terms(self) -> None:
            for receipt in self.backend.query("SELECT proposal_id FROM receipts"):
                prop = self.backend.query("SELECT * FROM proposals WHERE proposal_id = ?", (receipt["proposal_id"],))[0]
                rows = self.backend.query("SELECT * FROM approval_decisions WHERE proposal_id = ?", (prop["proposal_id"],))
                decisions = {d["decision"]: d for d in rows}
                for kind in (DecisionKind.CUSTOMER_CONFIRM, DecisionKind.SUPERVISOR_APPROVE):
                    assert kind in decisions, f"receipt without {kind}"
                    assert decisions[kind]["terms_hash"] == prop["terms_hash"]
                    assert decisions[kind]["proposal_version"] == prop["version"]
                order = self.backend.query("SELECT version FROM orders")[0]
                assert order["version"] == prop["expected_order_version"] + 1, "committed against a stale order version"

        @invariant()
        def stock_never_below_zero(self) -> None:
            assert all(r["stock_qty"] >= 0 for r in self.backend.query("SELECT stock_qty FROM catalog_variants"))

        @invariant()
        def lost_commits_reconcile(self) -> None:
            for proposal_id in self.crashed:
                assert len(self.backend.query("SELECT 1 FROM receipts WHERE proposal_id = ?", (proposal_id,))) <= 1

    return ApprovalMachine


def test_approval_state_machine(exchange_backend: Callable[[], Backend]) -> None:
    """EXR-52 part 1: the approval path holds one write, one receipt, both approvals and non-negative stock."""
    stats = Stats()
    run_state_machine_as_test(make_machine(exchange_backend, stats))
    summary = stats.as_dict()
    print(f"\nstateful run: {json.dumps(summary)}")
    target = os.environ.get(STATS_PATH_ENV)
    if target:
        Path(target).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    assert stats.examples > 0 and stats.rules["propose"] > 0
    assert stats.fresh_commits > 0, "the run never reached a commit, so it checked nothing about one"
