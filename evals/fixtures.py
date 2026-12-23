"""Distinct holdout case fixtures across retail categories for the 8x3 evaluation harness."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from exchange_replay.domain.db import ExchangeStore, iso_now
from exchange_replay.domain.models import CaseStatus

HOLDOUT_FIXTURES: dict[int, dict[str, Any]] = {
    9: {
        "case_id": "holdout_9",
        "customer_id": "cust_h9",
        "customer_name": "Alex Rivera",
        "order_id": "W9000009",
        "order_status": "delivered",
        "items": [
            ("item_kbd_1", "var_kbd_orig", "keyboard", "Mechanical Keyboard (Original)", {"switch": "tactile", "size": "full-size", "backlight": "none"}, 27233),
        ],
        "catalog": [
            ("var_kbd_no_backlight", "prod_kbd_01", "keyboard", "Clicky Full-Size Keyboard (No Backlight)", {"switch": "clicky", "size": "full-size", "backlight": "none"}, 26916, 1),
        ],
        "preferences": {"keyboard_backlights": ["none"]},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": False,
        "restart_drill": False,
    },
    18: {
        "case_id": "holdout_18",
        "customer_id": "cust_h18",
        "customer_name": "Priya Nair",
        "order_id": "W9000018",
        "order_status": "delivered",
        "items": [
            ("item_kbd_1", "var_kbd_orig", "keyboard", "Mechanical Keyboard (Original)", {"switch": "tactile", "size": "full-size", "backlight": "none"}, 27233),
        ],
        "catalog": [
            ("var_kbd_no_backlight", "prod_kbd_01", "keyboard", "Clicky Full-Size Keyboard (No Backlight)", {"switch": "clicky", "size": "full-size", "backlight": "none"}, 26916, 1),
            ("var_kbd_white_backlight", "prod_kbd_01", "keyboard", "Clicky Full-Size Keyboard (White Backlight)", {"switch": "clicky", "size": "full-size", "backlight": "white"}, 24491, 1),
        ],
        "fault_variant_id": "var_kbd_no_backlight",
        "preferences": {"keyboard_backlights": ["none", "white"]},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": True,
        "restart_drill": False,
    },
    27: {
        "case_id": "holdout_27",
        "customer_id": "cust_h27",
        "customer_name": "Jordan Lee",
        "order_id": "W9000027",
        "order_status": "delivered",
        "items": [
            ("item_audio_1", "var_spk_orig", "speaker", "Bluetooth Speaker (Black)", {"color": "black"}, 14900),
        ],
        "catalog": [
            ("var_spk_blue", "prod_spk_01", "speaker", "Bluetooth Speaker (Blue)", {"color": "blue"}, 14900, 0),
        ],
        "preferences": {"item_audio_1": {"color": "blue"}},
        "expected_order_status": "delivered",
        "requires_escalation": True,
        "stale_fault_drill": False,
        "restart_drill": False,
    },
    45: {
        "case_id": "holdout_45",
        "customer_id": "cust_h45",
        "customer_name": "Samira Patel",
        "order_id": "W9000045",
        "order_status": "delivered",
        "items": [
            ("item_vac_1", "var_vac_corded", "vacuum", "Upright Vacuum (Corded)", {"power": "corded"}, 32000),
        ],
        "catalog": [
            ("var_vac_cordless", "prod_vac_01", "vacuum", "Stick Vacuum (Cordless)", {"power": "cordless"}, 29500, 1),
        ],
        "preferences": {"item_vac_1": {"power": "cordless"}},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": False,
        "restart_drill": False,
    },
    49: {
        "case_id": "holdout_49",
        "customer_id": "cust_h49",
        "customer_name": "Chris Park",
        "order_id": "W9000049",
        "order_status": "delivered",
        "items": [
            ("item_lamp_1", "var_lamp_warm", "lamp", "Desk Lamp (Warm LED)", {"finish": "matte_black"}, 8900),
        ],
        "catalog": [
            ("var_lamp_silver", "prod_lamp_01", "lamp", "Desk Lamp (Silver)", {"finish": "silver"}, 8500, 1),
            ("var_lamp_brass", "prod_lamp_01", "lamp", "Desk Lamp (Brushed Brass)", {"finish": "brass"}, 8200, 1),
        ],
        "fault_variant_id": "var_lamp_silver",
        "preferences": {"item_lamp_1": {}},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": True,
        "restart_drill": False,
    },
    70: {
        "case_id": "holdout_70",
        "customer_id": "cust_h70",
        "customer_name": "Taylor Chen",
        "order_id": "W9000070",
        "order_status": "pending",
        "items": [
            ("item_watch_1", "var_watch_41", "smartwatch", "Smartwatch (41mm)", {"size": "41mm"}, 29900),
        ],
        "catalog": [
            ("var_watch_45", "prod_watch_01", "smartwatch", "Smartwatch (45mm)", {"size": "45mm"}, 32900, 1),
        ],
        "preferences": {"item_watch_1": {"size": "45mm"}},
        "expected_order_status": "pending",
        "requires_escalation": True,
        "stale_fault_drill": False,
        "restart_drill": False,
    },
    77: {
        "case_id": "holdout_77",
        "customer_id": "cust_h77",
        "customer_name": "Morgan Silva",
        "order_id": "W9000077",
        "order_status": "delivered",
        "items": [
            ("item_perf_1", "var_perf_50", "perfume", "Eau de Parfum (50ml)", {"volume": "50ml"}, 11500),
        ],
        "catalog": [
            ("var_perf_100", "prod_perf_01", "perfume", "Eau de Parfum (100ml)", {"volume": "100ml"}, 15500, 1),
        ],
        "preferences": {"item_perf_1": {"volume": "100ml"}},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": False,
        "restart_drill": False,
    },
    94: {
        "case_id": "holdout_94",
        "customer_id": "cust_h94",
        "customer_name": "Dana Brooks",
        "order_id": "W9000094",
        "order_status": "delivered",
        "items": [
            ("item_lap_1", "var_lap_8", "laptop", "Ultrabook Laptop (8GB RAM)", {"ram": "8gb"}, 99900),
        ],
        "catalog": [
            ("var_lap_16", "prod_lap_01", "laptop", "Ultrabook Laptop (16GB RAM)", {"ram": "16gb"}, 114900, 1),
        ],
        "preferences": {"item_lap_1": {"ram": "16gb"}},
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": False,
        "restart_drill": True,
    },
}


def fixture_sha256(holdout_id: int) -> str:
    canonical = json.dumps(HOLDOUT_FIXTURES[holdout_id], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seed_holdout_case(store: ExchangeStore, holdout_id: int) -> dict[str, Any]:
    spec = HOLDOUT_FIXTURES[holdout_id]
    now_str = iso_now()
    with store._tx(immediate=True) as conn:
        conn.execute(
            "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES (?, ?, ?, ?)",
            (spec["customer_id"], spec["customer_name"], f"{spec['customer_id']}@example.com", "94107"),
        )
        for item_id, vid, cat, title, attrs, price in spec["items"]:
            conn.execute(
                "INSERT OR REPLACE INTO catalog_variants VALUES (?, ?, ?, ?, ?, ?, 1)",
                (vid, f"prod_{cat}", cat, title, json.dumps(attrs), price),
            )
        for vid, pid, cat, title, attrs, price, avail in spec["catalog"]:
            conn.execute(
                "INSERT OR REPLACE INTO catalog_variants VALUES (?, ?, ?, ?, ?, ?, ?)",
                (vid, pid, cat, title, json.dumps(attrs), price, avail),
            )
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, 1, 'pm_visa_4242', 'Visa •••• 4242', ?)",
            (spec["order_id"], spec["customer_id"], spec["order_status"], now_str),
        )
        for item_id, vid, _, title, _, price in spec["items"]:
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                (spec["order_id"], item_id, vid, title, price),
            )
        conn.execute(
            "INSERT INTO cases VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
            (spec["case_id"], spec["customer_id"], spec["order_id"], CaseStatus.OPEN, now_str, now_str),
        )
    return spec
