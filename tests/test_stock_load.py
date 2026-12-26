"""EXR-52 postgres-backend load test: many concurrent clients race for the last unit, and none may oversell.

Each round gives every client its own case, order and customer, all asking for one replacement variant that has a
single unit left. A client runs the whole path (propose, confirm, approve, commit) on its own thread and
connection. Approval reserves the unit, so one client wins and the rest are refused; the unit is never sold twice.
LOAD_CLIENTS and LOAD_ROUNDS size the run (defaults are small enough for the gate); LOAD_REPORT_PATH writes the
measured figures as JSON.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from exchange_replay.domain.db import ExchangeStore, iso_now
from exchange_replay.domain.models import DecisionKind, DomainGuardError, ItemPair, Role

CLIENTS = int(os.environ.get("LOAD_CLIENTS", "16"))
ROUNDS = int(os.environ.get("LOAD_ROUNDS", "5"))
NEW_VARIANT, OLD_VARIANT = "v_last", "v_old"
OLD_CENTS, NEW_CENTS = 20000, 18000
PAIR = ItemPair("line_1", NEW_VARIANT, "Old keyboard", "New keyboard", OLD_CENTS, NEW_CENTS)


def _seed(store: ExchangeStore, rounds: int, clients: int, stock: int) -> None:
    """One catalog and rounds x clients independent cases; the replacement starts each round with one unit."""
    now = iso_now()
    with store._tx(immediate=True) as conn:
        conn.execute("INSERT INTO catalog_variants VALUES (?, 'p', 'keyboards', 'Old keyboard', '{}', ?, 0, 0)",
                     (OLD_VARIANT, OLD_CENTS))
        conn.execute("INSERT INTO catalog_variants VALUES (?, 'p', 'keyboards', 'New keyboard', '{}', ?, 1, ?)",
                     (NEW_VARIANT, NEW_CENTS, stock))
        for r in range(rounds):
            for c in range(clients):
                tag = f"r{r}c{c}"
                conn.execute("INSERT INTO customers VALUES (?, 'Load Client', 'masked', '00000')", (f"cust_{tag}",))
                conn.execute("INSERT INTO orders VALUES (?, ?, 'delivered', 1, 'pm_1', 'Visa 4242', ?)",
                             (f"ord_{tag}", f"cust_{tag}", now))
                conn.execute("INSERT INTO order_items VALUES (?, 'line_1', ?, 'Old keyboard', ?)",
                             (f"ord_{tag}", OLD_VARIANT, OLD_CENTS))
                conn.execute("INSERT INTO cases VALUES (?, ?, ?, 'open', NULL, NULL, ?, ?)",
                             (f"case_{tag}", f"cust_{tag}", f"ord_{tag}", now, now))


def _client(store: ExchangeStore, tag: str, gate: threading.Barrier) -> str:
    """One customer's attempt; returns what happened to it."""
    case_id, customer = f"case_{tag}", f"cust_{tag}"
    gate.wait(timeout=60)
    try:
        prop = store.create_proposal(case_id=case_id, item_pairs=[PAIR], reason="load")
        base: dict[str, Any] = dict(case_id=case_id, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
                                    terms_hash=prop["terms_hash"])
        store.record_decision(**base, actor_role=Role.CUSTOMER, actor_id=customer, decision=DecisionKind.CUSTOMER_CONFIRM)
        store.record_decision(**base, actor_role=Role.SUPERVISOR, actor_id="sup", decision=DecisionKind.SUPERVISOR_APPROVE)
        result = store.commit_exchange(**{k: base[k] for k in ("case_id", "proposal_id", "proposal_version", "terms_hash")},
                                       actor_role=Role.SYSTEM_COMMIT, idempotency_key=f"idem_{tag}")
    except DomainGuardError as exc:
        return exc.code
    return "committed" if result.committed else str(result.details.get("reason_code"))


def _race(url_or_path: str | Path, stock: int) -> dict[str, Any]:
    store = ExchangeStore(url_or_path)
    _seed(store, ROUNDS, CLIENTS, stock)
    outcomes: dict[str, int] = {}
    oversells = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        for r in range(ROUNDS):
            gate = threading.Barrier(CLIENTS)
            for outcome in pool.map(_client, [store] * CLIENTS, [f"r{r}c{c}" for c in range(CLIENTS)], [gate] * CLIENTS):
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
            conn = store._connect()
            try:
                sold = conn.execute("SELECT COUNT(*) AS n FROM receipts WHERE case_id LIKE ?", (f"case_r{r}c%",)).fetchone()["n"]
                left = conn.execute("SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", (NEW_VARIANT,)).fetchone()["stock_qty"]
            finally:
                conn.close()
            # Checked before the restock below, from what was persisted: every unit sold exactly once, none left over or below zero.
            oversells += max(0, sold - stock)
            assert sold == min(stock, CLIENTS), f"round {r}: {sold} receipts for {stock} units"
            assert left == stock - sold, f"round {r}: {left} units left after {sold} sales of {stock}"
            with store._tx(immediate=True) as conn:
                conn.execute("UPDATE catalog_variants SET stock_qty = ?, available = 1 WHERE variant_id = ?", (stock, NEW_VARIANT))
    elapsed = time.perf_counter() - started
    committed = outcomes.get("committed", 0)
    return {"backend": "postgres" if store.postgres else "sqlite", "stock_per_round": stock, "clients": CLIENTS, "rounds": ROUNDS,
            "elapsed_s": round(elapsed, 3), "commits": committed, "commits_per_second": round(committed / elapsed, 2),
            "attempts_per_second": round(CLIENTS * ROUNDS / elapsed, 2), "oversells": oversells, "outcomes": outcomes}


def _report(report: dict[str, Any]) -> None:
    print(f"\nload run: {json.dumps(report)}")
    target = os.environ.get("LOAD_REPORT_PATH")
    if target:
        path = Path(target)
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        path.write_text(json.dumps([*known, report], indent=2), encoding="utf-8")


@pytest.mark.load
def test_clients_racing_for_the_last_unit_never_oversell(store_target: Path | str) -> None:
    report = _race(store_target, stock=1)
    _report(report)

    assert report["oversells"] == 0
    assert report["commits"] == ROUNDS, "each round sells its one unit exactly once"
    assert set(report["outcomes"]) <= {"committed", "variant_unavailable", "active_proposal_changed"}


@pytest.mark.load
def test_every_client_commits_when_stock_covers_them(store_target: Path | str) -> None:
    """The throughput figure: no contention for the last unit, so every attempt is a commit."""
    report = _race(store_target, stock=CLIENTS)
    _report(report)

    assert report["oversells"] == 0
    assert report["outcomes"] == {"committed": CLIENTS * ROUNDS}
