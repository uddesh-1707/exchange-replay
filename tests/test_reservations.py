"""EXR-52 postgres-backend: a reservation holds units from supervisor approval until commit or expiry.

Source: "a reservation row holds units from approval until commit or expiry, so the last unit cannot be promised
twice". Every test runs on SQLite and on Postgres through the ``store_target`` fixture.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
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

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import DomainGuardError
from exchange_replay.fixtures.case0 import CASE0_ID, KBD_NO_BACKLIGHT, seed_case0


@pytest.fixture()
def two_cases_one_unit(store_target: Path | str) -> tuple[ExchangeStore, str]:
    store = ExchangeStore(store_target)
    seed_case0(store)
    seed_second_case(store)
    run(store, "UPDATE catalog_variants SET stock_qty = 1 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    return store, store.get_case_bundle(CASE0_ID)["case"]["customer_id"]


def _confirmed_second(store: ExchangeStore) -> dict:
    prop = store.create_proposal(case_id=SECOND_CASE, item_pairs=[PAIR], reason="Replacement")
    customer_confirm(store, SECOND_CASE, SECOND_CUSTOMER, prop)
    return prop


def _reservations(store: ExchangeStore) -> list[str]:
    conn = store._connect()
    try:
        rows = conn.execute("SELECT proposal_id, status FROM stock_reservations ORDER BY proposal_id").fetchall()
    finally:
        conn.close()
    return [f"{r['proposal_id']}:{r['status']}" for r in rows]


def test_the_last_unit_is_promised_to_one_approval_only(two_cases_one_unit: tuple[ExchangeStore, str]) -> None:
    store, customer = two_cases_one_unit
    first = approved(store, CASE0_ID, customer)
    second = _confirmed_second(store)

    with pytest.raises(DomainGuardError) as refused:
        supervisor_approve(store, SECOND_CASE, second)

    assert refused.value.code == "variant_unavailable"
    assert scalar(store, "SELECT status FROM proposals WHERE proposal_id = ?", second["proposal_id"]) == "awaiting_supervisor"
    assert scalar(store, "SELECT COUNT(*) FROM approval_decisions WHERE proposal_id = ? AND decision = 'supervisor_approve'",
                  second["proposal_id"]) == 0
    assert _reservations(store) == [f"{first['proposal_id']}:active"]


def test_commit_turns_the_reservation_into_the_stock_decrement(two_cases_one_unit: tuple[ExchangeStore, str]) -> None:
    store, customer = two_cases_one_unit
    first = approved(store, CASE0_ID, customer)

    assert commit(store, CASE0_ID, first).committed

    assert _reservations(store) == [f"{first['proposal_id']}:committed"]
    assert scalar(store, "SELECT stock_qty FROM catalog_variants WHERE variant_id = ?", KBD_NO_BACKLIGHT) == 0


def test_an_expired_approval_gives_its_unit_back(two_cases_one_unit: tuple[ExchangeStore, str]) -> None:
    store, customer = two_cases_one_unit
    first = approved(store, CASE0_ID, customer)
    second = _confirmed_second(store)
    after_expiry = datetime.now(UTC) + timedelta(hours=2)
    # The second proposal outlives the first, so only the first has expired when the supervisor decides.
    run(store, "UPDATE proposals SET expires_at = ? WHERE proposal_id = ?",
        (after_expiry + timedelta(hours=1)).isoformat(), second["proposal_id"])

    supervisor_approve(store, SECOND_CASE, second, now=after_expiry)

    assert _reservations(store) == [f"{first['proposal_id']}:expired", f"{second['proposal_id']}:active"]


def test_a_blocked_approval_gives_its_unit_back(two_cases_one_unit: tuple[ExchangeStore, str]) -> None:
    store, customer = two_cases_one_unit
    first = approved(store, CASE0_ID, customer)
    second = _confirmed_second(store)
    run(store, "UPDATE catalog_variants SET price_cents = price_cents + 100 WHERE variant_id = ?", KBD_NO_BACKLIGHT)
    blocked = commit(store, CASE0_ID, first)
    assert not blocked.committed and blocked.details["reason_code"] == "variant_price_changed"

    supervisor_approve(store, SECOND_CASE, second)

    assert _reservations(store) == [f"{first['proposal_id']}:released", f"{second['proposal_id']}:active"]
