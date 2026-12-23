"""Pinned tau2-bench retail train case 0 fixture (revision 9daa383b5fe51615248e320759c86a9e100ba5fa)."""

from __future__ import annotations

import json
from exchange_replay.domain.db import ExchangeStore, iso_now
from exchange_replay.domain.models import CaseStatus

TAU2_BENCH_REVISION = "9daa383b5fe51615248e320759c86a9e100ba5fa"
CASE0_ID = "case_0"
CASE0_CUSTOMER_ID = "cust_case0_mei"
CASE0_ORDER_ID = "W2611340"

# Exact pinned item prices from SCR-45 approved spec:
# Original keyboard $272.33 + thermostat $262.47 = $534.80
# V1 no-backlight keyboard $269.16 + thermostat $249.01 = $518.17 -> $16.63 refund
# V2 white-backlight keyboard $244.91 + thermostat $249.01 = $493.92 -> $40.88 refund
CASE0_VARIANTS = [
    {
        "variant_id": "var_kbd_orig",
        "product_id": "prod_kbd_01",
        "category": "keyboard",
        "title": "Mechanical Keyboard (Original)",
        "attributes": {"switch": "tactile", "size": "full-size", "backlight": "none"},
        "price_cents": 27233,
        "available": 1,
    },
    {
        "variant_id": "var_kbd_rgb_clicky",
        "product_id": "prod_kbd_01",
        "category": "keyboard",
        "title": "Clicky Full-Size RGB Keyboard",
        "attributes": {"switch": "clicky", "size": "full-size", "backlight": "rgb"},
        "price_cents": 27999,
        "available": 0,  # Preferred RGB keyboard is unavailable at start.
    },
    {
        "variant_id": "var_kbd_no_backlight",
        "product_id": "prod_kbd_01",
        "category": "keyboard",
        "title": "Clicky Full-Size Keyboard (No Backlight)",
        "attributes": {"switch": "clicky", "size": "full-size", "backlight": "none"},
        "price_cents": 26916,
        "available": 1,
    },
    {
        "variant_id": "var_kbd_white_backlight",
        "product_id": "prod_kbd_01",
        "category": "keyboard",
        "title": "Clicky Full-Size Keyboard (White Backlight)",
        "attributes": {"switch": "clicky", "size": "full-size", "backlight": "white"},
        "price_cents": 24491,
        "available": 1,
    },
    {
        "variant_id": "var_therm_orig",
        "product_id": "prod_therm_01",
        "category": "thermostat",
        "title": "Smart Thermostat (Original)",
        "attributes": {"compatibility": "alexa"},
        "price_cents": 26247,
        "available": 1,
    },
    {
        "variant_id": "var_therm_google",
        "product_id": "prod_therm_01",
        "category": "thermostat",
        "title": "Smart Thermostat (Google Home Compatible)",
        "attributes": {"compatibility": "google_home"},
        "price_cents": 24901,
        "available": 1,
    },
]


def seed_case0(store: ExchangeStore) -> None:
    """Idempotently seed pinned retail train case 0 into the SQLite store."""
    now_str = iso_now()
    with store._tx(immediate=True) as conn:
        existing = conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (CASE0_ID,)).fetchone()
        if existing is not None:
            return

        conn.execute(
            """
            INSERT INTO customers (customer_id, name, email_masked, zip_code)
            VALUES (?, ?, ?, ?)
            """,
            (CASE0_CUSTOMER_ID, "Mei Kovacs", "m***@example.com", "94107"),
        )

        for v in CASE0_VARIANTS:
            conn.execute(
                """
                INSERT OR REPLACE INTO catalog_variants (
                    variant_id, product_id, category, title, attributes_json, price_cents, available
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    v["variant_id"],
                    v["product_id"],
                    v["category"],
                    v["title"],
                    json.dumps(v["attributes"]),
                    v["price_cents"],
                    v["available"],
                ),
            )

        conn.execute(
            """
            INSERT INTO orders (
                order_id, customer_id, status, version, payment_method_id, payment_masked, updated_at
            ) VALUES (?, ?, 'delivered', 1, 'pm_visa_4242', 'Visa •••• 4242', ?)
            """,
            (CASE0_ORDER_ID, CASE0_CUSTOMER_ID, now_str),
        )

        conn.execute(
            """
            INSERT INTO order_items (order_id, item_id, variant_id, title, price_cents)
            VALUES (?, 'item_kbd_1', 'var_kbd_orig', 'Mechanical Keyboard (Original)', 27233),
                   (?, 'item_therm_1', 'var_therm_orig', 'Smart Thermostat (Original)', 26247)
            """,
            (CASE0_ORDER_ID, CASE0_ORDER_ID),
        )

        conn.execute(
            """
            INSERT INTO cases (
                case_id, customer_id, order_id, status, active_proposal_id, handoff_reason, created_at, updated_at
            ) VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)
            """,
            (CASE0_ID, CASE0_CUSTOMER_ID, CASE0_ORDER_ID, CaseStatus.OPEN, now_str, now_str),
        )
