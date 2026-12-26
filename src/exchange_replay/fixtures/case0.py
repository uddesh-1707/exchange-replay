"""Pinned tau2-bench retail train case 0, read from rows kept beside this module.

Provenance (revision, source file digests, task digest) is recorded in case0_pinned.json.
Customer, order and item IDs are the upstream ones; only the two exchanged products are kept.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.pinned import seed_pinned_case

PINNED_PATH = Path(__file__).with_name("case0_pinned.json")

CASE0_ID = "case_0"


def load_case0() -> dict[str, Any]:
    return json.loads(PINNED_PATH.read_text(encoding="utf-8"))


_SOURCE = load_case0()
TAU2_BENCH_REVISION = _SOURCE["source"]["revision"]
CASE0_CUSTOMER_ID = _SOURCE["customer"]["user_id"]
CASE0_ORDER_ID = _SOURCE["expected_exchange"]["order_id"]
# The catalog categories case 0 can look up: the two exchanged products, whichever read comes first.
CASE0_CATEGORIES = frozenset(product["product_id"] for product in _SOURCE["products"])

# Line IDs equal upstream item IDs. Originals: keyboard 1151293680 ($272.33), thermostat 4983901480 ($262.47).
KBD_ORIGINAL, THERM_ORIGINAL = _SOURCE["expected_exchange"]["item_ids"]
# V1 target: clicky full-size no-backlight keyboard ($269.16) and Google Assistant thermostat ($249.01) -> $16.63 refund.
KBD_NO_BACKLIGHT, THERM_GOOGLE = _SOURCE["expected_exchange"]["new_item_ids"]
# V2 after the stock change: clicky full-size white-backlight keyboard ($244.91) -> $40.88 refund.
KBD_WHITE_BACKLIGHT = "6342039236"
# The customer's preferred clicky full-size RGB keyboard, unavailable upstream at $231.58.
KBD_RGB = "9025753381"

# Stated preferences from the task instructions: clicky full-size keyboard, RGB first then no backlight,
# thermostat compatible with Google instead of Apple HomeKit. White backlight is the replan fallback that
# needs fresh confirmation once the no-backlight keyboard is out of stock.
CASE0_PREFERENCES: dict[str, Any] = {
    "requested_item_ids": [KBD_ORIGINAL, THERM_ORIGINAL],
    KBD_ORIGINAL: {"switch type": "clicky", "size": "full size", "backlight": ["RGB", "none", "white"]},
    THERM_ORIGINAL: {"compatibility": "Google Assistant"},
}


def seed_case0(store: ExchangeStore) -> None:
    """Idempotently seed pinned retail train case 0 into the store (SQLite or Postgres)."""
    seed_pinned_case(store, _SOURCE, case_id=CASE0_ID, order_id=CASE0_ORDER_ID)
