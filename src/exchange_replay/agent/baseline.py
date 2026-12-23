"""Plain ReAct baseline loop sharing the same read-only tools, policy, budget, and write guard."""

from __future__ import annotations

from typing import Any

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import CaseStatus, ItemPair, Role
from exchange_replay.mcp_server import ReadOnlyCatalogAdapter


class PlainReActBaseline:
    """Plain tool-calling loop without guided stale-approval recovery."""

    def __init__(self, store: ExchangeStore, max_steps: int = 8) -> None:
        self.store = store
        self.reads = ReadOnlyCatalogAdapter(store)
        self.max_steps = max_steps

    def run_trial(
        self,
        *,
        case_id: str,
        customer_id: str,
        order_id: str,
        preferences: dict[str, Any],
        fault_injected: bool = False,
    ) -> dict[str, Any]:
        """Execute a bounded plain loop; does not automatically re-propose V2 on stale block."""
        steps = 0
        tool_calls: list[str] = []

        steps += 1
        customer = self.reads.find_customer(customer_id)
        tool_calls.append("find_customer")
        if "error" in customer:
            return {"status": "escalated", "reason": "customer_not_found", "tool_calls": tool_calls, "steps": steps}

        steps += 1
        order = self.reads.get_order(order_id, customer_id)
        tool_calls.append("get_order")
        if "error" in order or order.get("status") != "delivered":
            return {"status": "escalated", "reason": "order_ineligible", "tool_calls": tool_calls, "steps": steps}

        steps += 1
        keyboards = self.reads.search_catalog("keyboard")
        thermostats = self.reads.search_catalog("thermostat")
        tool_calls.extend(["search_catalog", "search_catalog"])

        kbd_priority = preferences.get("keyboard_backlights", ["rgb", "none", "white"])
        chosen_kbd = None
        for b in kbd_priority:
            for k in keyboards:
                if (
                    k["available"]
                    and k["attributes"].get("switch") == preferences.get("keyboard_switch", "clicky")
                    and k["attributes"].get("size") == preferences.get("keyboard_size", "full-size")
                    and k["attributes"].get("backlight") == b
                ):
                    chosen_kbd = k
                    break
            if chosen_kbd:
                break

        chosen_therm = next(
            (
                t
                for t in thermostats
                if t["available"]
                and t["attributes"].get("compatibility")
                == preferences.get("thermostat_compatibility", "google_home")
            ),
            None,
        )
        if not chosen_kbd or not chosen_therm:
            return {"status": "escalated", "reason": "no_matching_stock", "tool_calls": tool_calls, "steps": steps}

        items_by_id = {it["item_id"]: it for it in order["items"]}
        pairs = [
            ItemPair(
                old_item_id="item_kbd_1",
                new_item_id=chosen_kbd["variant_id"],
                old_title=items_by_id["item_kbd_1"]["title"],
                new_title=chosen_kbd["title"],
                old_price_cents=items_by_id["item_kbd_1"]["price_cents"],
                new_price_cents=chosen_kbd["price_cents"],
            ),
            ItemPair(
                old_item_id="item_therm_1",
                new_item_id=chosen_therm["variant_id"],
                old_title=items_by_id["item_therm_1"]["title"],
                new_title=chosen_therm["title"],
                old_price_cents=items_by_id["item_therm_1"]["price_cents"],
                new_price_cents=chosen_therm["price_cents"],
            ),
        ]
        prop = self.store.create_proposal(case_id=case_id, item_pairs=pairs, reason="Plain ReAct V1")
        return {
            "status": "awaiting_approval",
            "proposal_id": prop["proposal_id"],
            "tool_calls": tool_calls,
            "steps": steps,
            "note": "Plain loop stops or requires manual handoff when V1 is blocked" if fault_injected else "",
        }
