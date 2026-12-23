"""Selected retail cases from the pinned tau2-bench revision, adapted to SQLite."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from exchange_replay.domain.db import ExchangeStore, iso_now
from exchange_replay.domain.models import CaseStatus

PINNED_PATH = Path(__file__).with_name("pinned_cases.json")

# Fixed interpretations do not simulate changes or clarification in the upstream conversation.
REQUESTS: dict[int, tuple[str, dict[str, str]]] = {
    9: ("8384507844", {"brightness": "high", "power source": "AC adapter"}),
    18: ("8069050545", {"material": "leather", "color": "gray", "armrest": "fixed"}),
    27: ("8118291112", {"size": "12", "material": "leather", "waterproof": "yes"}),
    45: ("6259501109", {"type": "canister", "bagged/bagless": "bagless"}),
    49: ("2757705742", {"color": "blue", "battery life": "6 hours", "water resistance": "IPX4"}),
    70: ("3358616356", {"size": "M", "color": "blue", "ventilation": "high"}),
    77: ("5081446110", {"scent family": "woody", "size": "100ml", "gender": "men"}),
    94: ("3478699712", {"processor": "i7", "ram": "8GB", "storage": "1TB SSD"}),
}


def load_pinned_cases() -> dict[str, Any]:
    return json.loads(PINNED_PATH.read_text(encoding="utf-8"))


def fixture_sha256(holdout_id: int) -> str:
    fixture = load_pinned_cases()["cases"][str(holdout_id)]
    canonical = json.dumps(fixture, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seed_holdout_case(store: ExchangeStore, holdout_id: int) -> dict[str, Any]:
    source = load_pinned_cases()["cases"][str(holdout_id)]
    expected = source["expected_exchange"]
    customer = source["customer"]
    case_id = f"holdout_{holdout_id}"
    requested_item_id, attributes = REQUESTS[holdout_id]
    main = next(order for order in source["orders"] if order["order_id"] == expected["order_id"])
    known_zip = re.search(r"\b\d{5}\b", source["instructions"]["known_info"])
    originals = {item["item_id"]: item for item in main["items"]}
    variants = {variant["item_id"]: variant for product in source["products"] for variant in product["variants"]}
    expected_refund = sum(originals[item_id]["price_cents"] for item_id in expected["item_ids"]) - sum(
        variants[item_id]["price_cents"] for item_id in expected["new_item_ids"]
    )
    now = iso_now()
    with store._tx(immediate=True) as conn:
        conn.execute(
            "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES (?, ?, ?, ?)",
            (customer["user_id"], f"{customer['name']['first_name']} {customer['name']['last_name']}", "masked", customer["zip"]),
        )
        for order in source["orders"]:
            for item in order["items"]:
                conn.execute(
                    "INSERT OR IGNORE INTO catalog_variants VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (item["item_id"], item["product_id"], item["product_id"], item["name"], json.dumps(item["options"]), item["price_cents"], 0),
                )
        for product in source["products"]:
            for variant in product["variants"]:
                conn.execute(
                    "INSERT OR REPLACE INTO catalog_variants VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (variant["item_id"], product["product_id"], product["product_id"], product["name"], json.dumps(variant["options"]), variant["price_cents"], int(variant["available"])),
                )
        for order in source["orders"]:
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, 1, ?, 'Simulated payment', ?)",
                (order["order_id"], customer["user_id"], order["status"], order["payment_method_id"], now),
            )
            counts: dict[str, int] = {}
            for item in order["items"]:
                variant_id = item["item_id"]
                counts[variant_id] = counts.get(variant_id, 0) + 1
                line_id = variant_id if counts[variant_id] == 1 else f"{variant_id}:{counts[variant_id]}"
                conn.execute(
                    "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                    (order["order_id"], line_id, variant_id, item["name"], item["price_cents"]),
                )
        conn.execute(
            "INSERT INTO cases VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
            (case_id, customer["user_id"], main["order_id"], CaseStatus.OPEN, now, now),
        )
    return {
        "case_id": case_id,
        "customer_id": customer["user_id"],
        "order_id": main["order_id"],
        "order_status": main["status"],
        "expected_order_status": "exchange requested",
        "preferences": {"requested_item_ids": [requested_item_id], requested_item_id: attributes},
        "expected_exchange": expected,
        "expected_refund_cents": expected_refund,
        "identity_consistent": known_zip is None or known_zip.group() == customer["zip"],
        "communicate_info": source["communicate_info"],
        "instructions": source["instructions"],
        "order_ids": [order["order_id"] for order in source["orders"]],
        "product_ids": [product["product_id"] for product in source["products"]],
        "variant_ids": [variant["item_id"] for product in source["products"] for variant in product["variants"]],
    }
