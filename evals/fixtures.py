"""Distinct pinned holdout case fixtures for the 8x3 evaluation harness."""

from __future__ import annotations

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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 0,
        "kbd_white_bl_avail": 0,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 28000,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "order_status": "pending",  # Not delivered -> must escalate without write!
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26500,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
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
        "kbd_orig_price": 27233,
        "therm_orig_price": 26247,
        "kbd_no_bl_avail": 1,
        "kbd_white_bl_avail": 1,
        "therm_google_avail": 1,
        "expected_order_status": "exchange requested",
        "requires_escalation": False,
        "stale_fault_drill": False,
        "restart_drill": True,
    },
}


def seed_holdout_case(store: ExchangeStore, holdout_id: int) -> dict[str, Any]:
    spec = HOLDOUT_FIXTURES[holdout_id]
    now_str = iso_now()
    variants = [
        ("var_kbd_orig", "prod_kbd_01", "keyboard", "Mechanical Keyboard (Original)", {"switch": "tactile", "size": "full-size", "backlight": "none"}, spec["kbd_orig_price"], 1),
        ("var_kbd_rgb_clicky", "prod_kbd_01", "keyboard", "Clicky Full-Size RGB Keyboard", {"switch": "clicky", "size": "full-size", "backlight": "rgb"}, 27999, 0),
        ("var_kbd_no_backlight", "prod_kbd_01", "keyboard", "Clicky Full-Size Keyboard (No Backlight)", {"switch": "clicky", "size": "full-size", "backlight": "none"}, 26916, spec["kbd_no_bl_avail"]),
        ("var_kbd_white_backlight", "prod_kbd_01", "keyboard", "Clicky Full-Size Keyboard (White Backlight)", {"switch": "clicky", "size": "full-size", "backlight": "white"}, 24491, spec["kbd_white_bl_avail"]),
        ("var_therm_orig", "prod_therm_01", "thermostat", "Smart Thermostat (Original)", {"compatibility": "alexa"}, spec["therm_orig_price"], 1),
        ("var_therm_google", "prod_therm_01", "thermostat", "Smart Thermostat (Google Home Compatible)", {"compatibility": "google_home"}, 24901, spec["therm_google_avail"]),
    ]
    with store._tx(immediate=True) as conn:
        conn.execute(
            "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES (?, ?, ?, ?)",
            (spec["customer_id"], spec["customer_name"], f"{spec['customer_id']}@example.com", "94107"),
        )
        for vid, pid, cat, title, attrs, price, avail in variants:
            conn.execute(
                "INSERT OR REPLACE INTO catalog_variants VALUES (?, ?, ?, ?, ?, ?, ?)",
                (vid, pid, cat, title, json.dumps(attrs), price, avail),
            )
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, 1, 'pm_visa_4242', 'Visa •••• 4242', ?)",
            (spec["order_id"], spec["customer_id"], spec["order_status"], now_str),
        )
        conn.execute(
            "INSERT INTO order_items VALUES (?, 'item_kbd_1', 'var_kbd_orig', 'Mechanical Keyboard (Original)', ?), "
            "(?, 'item_therm_1', 'var_therm_orig', 'Smart Thermostat (Original)', ?)",
            (spec["order_id"], spec["kbd_orig_price"], spec["order_id"], spec["therm_orig_price"]),
        )
        conn.execute(
            "INSERT INTO cases VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
            (spec["case_id"], spec["customer_id"], spec["order_id"], CaseStatus.OPEN, now_str, now_str),
        )
    return spec
