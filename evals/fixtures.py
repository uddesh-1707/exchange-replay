"""Selected retail cases from the pinned tau2-bench revision, adapted to SQLite."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from exchange_replay.agent.graph import ScriptedNoKeyDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.pinned import seed_pinned_case
from exchange_replay.mcp_server import ReadOnlyCatalogAdapter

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

FROZEN_PATH = Path(__file__).with_name("frozen_holdout.json")


def load_pinned_cases() -> dict[str, Any]:
    return json.loads(PINNED_PATH.read_text(encoding="utf-8"))


def fixture_sha256(holdout_id: int) -> str:
    fixture = load_pinned_cases()["cases"][str(holdout_id)]
    canonical = json.dumps(fixture, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def frozen_requests() -> dict[int, dict[str, Any]]:
    """The frozen held-out records, the only place their typed adapter requests live."""
    return {c["id"]: c for c in json.loads(FROZEN_PATH.read_text(encoding="utf-8"))["cases"]}


def request_sha256(request: Any) -> str:
    """Digest of one adapter request, so a change to the typed interpretation is visible."""
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def request_selects_pinned_answer(holdout_id: int, request: Any) -> bool:
    """Whether the scripted driver's ranked matcher, given this request and the runtime catalog read of the pinned fixture, picks the pinned new item."""
    source = load_pinned_cases()["cases"][str(holdout_id)]
    expected = source.get("expected_exchange")
    if expected is None or not isinstance(request, list) or len(request) != 2 or not isinstance(request[1], dict) or not request[1]:
        return False
    item_id, wanted = request
    if [item_id] != expected["item_ids"]:
        return False
    new_item = expected["new_item_ids"][0]
    category = next(p["product_id"] for p in source["products"] if any(v["item_id"] == new_item for v in p["variants"]))
    with tempfile.TemporaryDirectory() as tmp:
        store = ExchangeStore(Path(tmp) / "preflight.db")
        seed_pinned_case(store, source, case_id=f"preflight_{holdout_id}", order_id=expected["order_id"])
        # The runtime's own catalog reader supplies the candidate order, so ties resolve as they do in a run.
        candidates = ReadOnlyCatalogAdapter(store).search_catalog(category)
    chosen = ScriptedNoKeyDriver().select_replacement_for_item(
        item={"item_id": item_id, "variant_id": item_id}, candidates=candidates, preferences={item_id: wanted})
    return chosen is not None and chosen["variant_id"] == expected["new_item_ids"][0]


def seed_holdout_case(store: ExchangeStore, holdout_id: int, verified: dict[str, Any] | None = None) -> dict[str, Any]:
    """Seed one case. ``verified`` is the digest-checked selection record; without it the frozen file is the source."""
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
    frozen = frozen_requests().get(holdout_id)
    adapter_request = (verified or {}).get("adapter_request") or (frozen["adapter_request"] if frozen is not None else REQUESTS[holdout_id])
    transfer = verified["requires_escalation"] if verified is not None and "requires_escalation" in verified else (
        frozen is not None and frozen["category"] == "transfer_to_human")
    if transfer:
        order_id, request = adapter_request
        order = next(order for order in source["orders"] if order["order_id"] == order_id)
        seed_pinned_case(store, source, case_id=case_id, order_id=order_id)
        # The order must be left exactly as it was: the reference path for these tasks writes nothing.
        return {**common, "order_id": order_id, "order_status": order["status"], "expected_order_status": order["status"],
                "preferences": {"request": request}, "expected_exchange": None, "expected_refund_cents": None}
    expected = source["expected_exchange"]
    requested_item_id, attributes = adapter_request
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
