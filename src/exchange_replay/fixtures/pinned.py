"""Seed a pinned tau2-bench retail task into the store (SQLite or Postgres)."""

from __future__ import annotations

import json
from typing import Any

from exchange_replay.domain.db import DEFAULT_STOCK_QTY, ExchangeStore, iso_now
from exchange_replay.domain.models import CaseStatus

SEED_LOCK_KEY = 5_201_704_402


def _titled(name: str, options: dict[str, Any]) -> str:
    """Name plus option values so the queue can tell variants of one product apart."""
    return f"{name} ({', '.join(str(v) for v in options.values())})"


def _masked_payment(source: dict[str, Any], payment_method_id: str) -> str:
    method = source["customer"].get("payment_methods", {}).get(payment_method_id)
    return f"{method['brand'].title()} \u2022\u2022\u2022\u2022 {method['last_four']}" if method else "Simulated payment"


def seed_pinned_case(store: ExchangeStore, source: dict[str, Any], *, case_id: str, order_id: str) -> None:
    customer = source["customer"]
    now = iso_now()
    with store._tx(immediate=True) as conn:
        if store.postgres:
            # Two apps booting together would both find no case and then collide on the customer row.
            conn.execute("SELECT pg_advisory_xact_lock(?)", (SEED_LOCK_KEY,))
        if conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone() is not None:
            return
        conn.execute(
            "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES (?, ?, ?, ?)",
            (customer["user_id"], f"{customer['name']['first_name']} {customer['name']['last_name']}", "masked", customer["zip"]),
        )
        # Ordered lines must join to a catalog row for the category lookup, even when no longer sold.
        for order in source["orders"]:
            for item in order["items"]:
                conn.execute(
                    "INSERT INTO catalog_variants (variant_id, product_id, category, title, attributes_json, price_cents, available, stock_qty) VALUES (?, ?, ?, ?, ?, ?, ?, 0) ON CONFLICT (variant_id) DO NOTHING",
                    (item["item_id"], item["product_id"], item["product_id"], _titled(item["name"], item["options"]), json.dumps(item["options"]), item["price_cents"], 0),
                )
        for product in source["products"]:
            for variant in product["variants"]:
                conn.execute(
                    "INSERT INTO catalog_variants (variant_id, product_id, category, title, attributes_json, price_cents, available, stock_qty) VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (variant_id) DO UPDATE SET product_id = excluded.product_id, category = excluded.category, title = excluded.title, attributes_json = excluded.attributes_json, price_cents = excluded.price_cents, available = excluded.available, stock_qty = excluded.stock_qty",
                    (variant["item_id"], product["product_id"], product["product_id"], _titled(product["name"], variant["options"]), json.dumps(variant["options"]), variant["price_cents"], int(variant["available"]), DEFAULT_STOCK_QTY if variant["available"] else 0),
                )
        for order in source["orders"]:
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, 1, ?, ?, ?)",
                (order["order_id"], customer["user_id"], order["status"], order["payment_method_id"],
                 _masked_payment(source, order["payment_method_id"]), now),
            )
            counts: dict[str, int] = {}
            for item in order["items"]:
                variant_id = item["item_id"]
                counts[variant_id] = counts.get(variant_id, 0) + 1
                line_id = variant_id if counts[variant_id] == 1 else f"{variant_id}:{counts[variant_id]}"
                conn.execute(
                    "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                    (order["order_id"], line_id, variant_id, _titled(item["name"], item["options"]), item["price_cents"]),
                )
        conn.execute(
            "INSERT INTO cases VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
            (case_id, customer["user_id"], order_id, CaseStatus.OPEN, now, now),
        )
