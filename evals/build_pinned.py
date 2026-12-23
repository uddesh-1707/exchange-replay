"""Rebuild selected retail fixtures from the upstream tasks.json and db.json at the pinned revision.

Usage: python -m evals.build_pinned --upstream <dir with tasks.json and db.json> [--check] [--write]
``--check`` verifies that every manifest and frozen held-out fixture in pinned_cases.json equals its rebuild; ``--write`` adds
fixtures for ids that are in the manifest but missing from pinned_cases.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PINNED_REVISION = "9daa383b5fe51615248e320759c86a9e100ba5fa"
PINNED_PATH = Path(__file__).with_name("pinned_cases.json")
READ_ACTIONS = {"find_user_id_by_email", "find_user_id_by_name_zip", "get_user_details", "get_order_details",
                "get_product_details", "calculate", "list_all_product_types", "transfer_to_human_agents"}


def _cents(price: float) -> int:
    return round(price * 100)


def build_case(task: dict[str, Any], db: dict[str, Any]) -> dict[str, Any]:
    """One fixture: the customer, the orders and products the upstream reference path reads, and the expected outcome."""
    actions = task["evaluation_criteria"]["actions"] or []
    writes = [a for a in actions if a["name"] not in READ_ACTIONS]
    transfers = [a for a in actions if a["name"] == "transfer_to_human_agents"]
    order_ids = sorted({a["arguments"]["order_id"] for a in actions if "order_id" in a["arguments"]})
    if not order_ids:
        # Tasks that only transfer name the customer in prose; the match must be unique.
        known = task["user_scenario"]["instructions"]["known_info"]
        matches = [u for u in db["users"].values()
                   if f"{u['name']['first_name']} {u['name']['last_name']}" in known and u["address"]["zip"] in known]
        if len(matches) != 1:
            raise ValueError(f"task {task['id']}: cannot identify the customer from known_info")
        order_ids = sorted(matches[0]["orders"])
    user_id = db["orders"][order_ids[0]]["user_id"]
    user = db["users"][user_id]
    exchanged = {i for a in writes for i in a["arguments"].get("item_ids", [])}
    product_ids = sorted({a["arguments"]["product_id"] for a in actions if a["name"] == "get_product_details"}
                         | {i["product_id"] for oid in order_ids for i in db["orders"][oid]["items"] if i["item_id"] in exchanged})
    orders = []
    for order_id in order_ids:
        order = db["orders"][order_id]
        payment = (order.get("payment_history") or [{}])[0].get("payment_method_id")
        orders.append({
            "customer_id": order["user_id"], "order_id": order_id, "status": order["status"], "payment_method_id": payment,
            "items": [{"item_id": i["item_id"], "name": i["name"], "options": i["options"],
                       "price_cents": _cents(i["price"]), "product_id": i["product_id"]} for i in order["items"]],
        })
    products = []
    for product_id in product_ids:
        product = db["products"][product_id]
        products.append({"name": product["name"], "product_id": product_id, "variants": [
            {"available": v["available"], "item_id": v["item_id"], "options": v["options"], "price_cents": _cents(v["price"])}
            for v in product["variants"].values()]})
    case: dict[str, Any] = {
        "communicate_info": task["evaluation_criteria"].get("communicate_info") or [],
        "customer": {"name": user["name"], "user_id": user_id, "zip": user["address"]["zip"]},
        "instructions": task["user_scenario"]["instructions"],
        "nl_assertions": task["evaluation_criteria"].get("nl_assertions"),
        "orders": orders,
        "products": products,
        "source_task_sha256": hashlib.sha256(json.dumps(task, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    exchanges = [a for a in writes if a["name"] == "exchange_delivered_order_items"]
    if transfers and not writes:
        case["expected_outcome"] = "transfer_to_human"
    elif len(exchanges) == 1 and len(writes) == 1:
        args = exchanges[0]["arguments"]
        case["expected_exchange"] = {"item_ids": args["item_ids"], "new_item_ids": args["new_item_ids"],
                                     "order_id": args["order_id"], "payment_method_id": args["payment_method_id"]}
    else:
        raise ValueError(f"task {task['id']} is neither one exchange nor a pure transfer")
    return case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    tasks_bytes = (args.upstream / "tasks.json").read_bytes()
    db_bytes = (args.upstream / "db.json").read_bytes()
    pinned = json.loads(PINNED_PATH.read_text(encoding="utf-8"))
    if (hashlib.sha256(tasks_bytes).hexdigest() != pinned["source_tasks_sha256"]
            or hashlib.sha256(db_bytes).hexdigest() != pinned["source_db_sha256"]):
        print("upstream files do not match the pinned digests")
        return 2
    tasks = {t["id"]: t for t in json.loads(tasks_bytes)}
    db = json.loads(db_bytes)
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads(Path(__file__).with_name(manifest["held_out_file"]).read_text(encoding="utf-8"))
    wanted = [str(c["id"]) for c in manifest["development_cases"]] + [str(c["id"]) for c in frozen["cases"]]
    bad = 0
    for case_id in wanted:
        built = build_case(tasks[case_id], db)
        have = pinned["cases"].get(case_id)
        if have is None:
            if args.write:
                pinned["cases"][case_id] = built
                print(f"added {case_id}")
            else:
                print(f"missing {case_id}")
                bad += 1
        elif have != built:
            print(f"differs {case_id}")
            bad += 1
    if args.write:
        PINNED_PATH.write_text(json.dumps(pinned, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ok" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
