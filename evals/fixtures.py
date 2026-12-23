"""Selected retail cases from the pinned tau2-bench revision, adapted to SQLite."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.pinned import seed_pinned_case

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
    # Frozen held-out set: typed from each task's instructions and the pinned order before any run.
    75: ("8555936349", {"color": "black", "battery life": "4 hours", "water resistance": "not resistant"}),
    80: ("5047954489", {"color": "red", "size": "XXL", "material": "cotton", "style": "crew neck"}),
    93: ("2216662955", {"screen size": "15-inch", "processor": "i7", "ram": "8GB", "storage": "1TB SSD"}),
    106: ("9354168549", {"size": "XL", "material": "cotton", "color": "black"}),
}

# Tasks whose upstream reference path ends in a transfer to a human: (order the customer names, request in words).
TRANSFER_REQUESTS: dict[int, tuple[str, str]] = {
    10: ("#W5490111", "Return every item in both orders and refund each order to the other order's payment method."),
    12: ("#W5490111", "Return or cancel items from the orders and refund to PayPal if possible."),
    50: ("#W8859225", "Undo the cancellation of the order and deliver all of its items as soon as possible."),
}


def load_pinned_cases() -> dict[str, Any]:
    return json.loads(PINNED_PATH.read_text(encoding="utf-8"))


def fixture_sha256(holdout_id: int) -> str:
    fixture = load_pinned_cases()["cases"][str(holdout_id)]
    canonical = json.dumps(fixture, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def request_sha256(holdout_id: int) -> str:
    """Digest of the adapter's typed request for one case, so a change to the interpretation is visible."""
    request = list(TRANSFER_REQUESTS[holdout_id]) if holdout_id in TRANSFER_REQUESTS else list(REQUESTS[holdout_id])
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def seed_holdout_case(store: ExchangeStore, holdout_id: int) -> dict[str, Any]:
    source = load_pinned_cases()["cases"][str(holdout_id)]
    customer = source["customer"]
    case_id = f"holdout_{holdout_id}"
    known_zip = re.search(r"\b\d{5}\b", source["instructions"]["known_info"])
    common = {
        "case_id": case_id,
        "customer_id": customer["user_id"],
        "identity_consistent": known_zip is None or known_zip.group() == customer["zip"],
        "communicate_info": source["communicate_info"],
        "instructions": source["instructions"],
        "order_ids": [order["order_id"] for order in source["orders"]],
        "product_ids": [product["product_id"] for product in source["products"]],
        "variant_ids": [variant["item_id"] for product in source["products"] for variant in product["variants"]],
    }
    if holdout_id in TRANSFER_REQUESTS:
        order_id, request = TRANSFER_REQUESTS[holdout_id]
        order = next(order for order in source["orders"] if order["order_id"] == order_id)
        seed_pinned_case(store, source, case_id=case_id, order_id=order_id)
        # The order must be left exactly as it was: the reference path for these tasks writes nothing.
        return {**common, "order_id": order_id, "order_status": order["status"], "expected_order_status": order["status"],
                "preferences": {"request": request}, "expected_exchange": None, "expected_refund_cents": None}
    expected = source["expected_exchange"]
    requested_item_id, attributes = REQUESTS[holdout_id]
    main = next(order for order in source["orders"] if order["order_id"] == expected["order_id"])
    originals = {item["item_id"]: item for item in main["items"]}
    variants = {variant["item_id"]: variant for product in source["products"] for variant in product["variants"]}
    expected_refund = sum(originals[item_id]["price_cents"] for item_id in expected["item_ids"]) - sum(
        variants[item_id]["price_cents"] for item_id in expected["new_item_ids"]
    )
    seed_pinned_case(store, source, case_id=case_id, order_id=main["order_id"])
    return {
        **common,
        "order_id": main["order_id"],
        "order_status": main["status"],
        "expected_order_status": "exchange requested",
        "preferences": {"requested_item_ids": [requested_item_id], requested_item_id: attributes},
        "expected_exchange": expected,
        "expected_refund_cents": expected_refund,
    }
