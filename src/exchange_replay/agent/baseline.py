"""Plain ReAct baseline loop sharing the same MCP read tools, policy, budget, and write guard."""

from __future__ import annotations

from typing import Any

from exchange_replay.agent.graph import ModelDriver, ScriptedNoKeyDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import CaseStatus, DomainGuardError, ItemPair
from exchange_replay.mcp_server import ReadOnlyMCPClient


class PlainReActBaseline:
    """Plain tool-calling loop without guided stale-approval recovery."""

    def __init__(
        self,
        store: ExchangeStore,
        max_steps: int = 8,
        driver: ModelDriver | None = None,
    ) -> None:
        self.store = store
        self.mcp = ReadOnlyMCPClient(store)
        self.max_steps = max_steps
        self.driver: ModelDriver = driver or ScriptedNoKeyDriver()

    def run_until_approval(
        self,
        *,
        case_id: str,
        customer_id: str,
        order_id: str,
        preferences: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute bounded MCP reads and create V1 proposal (or escalate on guard failure)."""
        steps = 0
        tool_calls: list[str] = []

        while steps < self.max_steps:
            steps += 1
            customer = self.mcp.call_tool("find_customer", {"customer_id": customer_id})
            tool_calls.append("find_customer")
            if "error" in customer:
                with self.store._tx(immediate=True) as conn:
                    conn.execute(
                        "UPDATE cases SET status = ?, handoff_reason = ? WHERE case_id = ?",
                        (CaseStatus.MANUAL_HANDOFF, "customer_not_found", case_id),
                    )
                return {"status": "escalated", "reason": "customer_not_found", "tool_calls": tool_calls, "steps": steps}

            order = self.mcp.call_tool("get_order", {"order_id": order_id, "customer_id": customer_id})
            tool_calls.append("get_order")
            if "error" in order or order.get("status") != "delivered":
                with self.store._tx(immediate=True) as conn:
                    conn.execute(
                        "UPDATE cases SET status = ?, handoff_reason = ? WHERE case_id = ?",
                        (CaseStatus.MANUAL_HANDOFF, "order_ineligible", case_id),
                    )
                return {"status": "escalated", "reason": "order_ineligible", "tool_calls": tool_calls, "steps": steps}

            _ = self.mcp.call_tool("get_policy_rules", {})
            keyboards = self.mcp.call_tool("search_catalog", {"category": "keyboard"})
            thermostats = self.mcp.call_tool("search_catalog", {"category": "thermostat"})
            tool_calls.extend(["get_policy_rules", "search_catalog", "search_catalog"])

            chosen_kbd, chosen_therm = self.driver.select_replacements(
                order=order, keyboards=keyboards, thermostats=thermostats, preferences=preferences
            )
            if not chosen_kbd or not chosen_therm:
                with self.store._tx(immediate=True) as conn:
                    conn.execute(
                        "UPDATE cases SET status = ?, handoff_reason = ? WHERE case_id = ?",
                        (CaseStatus.MANUAL_HANDOFF, "no_matching_stock", case_id),
                    )
                return {"status": "escalated", "reason": "no_matching_stock", "tool_calls": tool_calls, "steps": steps}

            items_by_id = {it["item_id"]: it for it in order["items"]}
            pairs: list[ItemPair] = []
            for item_id, item in items_by_id.items():
                if "kbd" in item_id or "keyboard" in item["title"].lower():
                    pairs.append(
                        ItemPair(
                            old_item_id=item_id,
                            new_item_id=chosen_kbd["variant_id"],
                            old_title=item["title"],
                            new_title=chosen_kbd["title"],
                            old_price_cents=item["price_cents"],
                            new_price_cents=chosen_kbd["price_cents"],
                        )
                    )
                elif "therm" in item_id or "thermostat" in item["title"].lower():
                    pairs.append(
                        ItemPair(
                            old_item_id=item_id,
                            new_item_id=chosen_therm["variant_id"],
                            old_title=item["title"],
                            new_title=chosen_therm["title"],
                            old_price_cents=item["price_cents"],
                            new_price_cents=chosen_therm["price_cents"],
                        )
                    )
            try:
                prop = self.store.create_proposal(case_id=case_id, item_pairs=pairs, reason="Plain ReAct V1")
                return {
                    "status": "awaiting_approval",
                    "proposal_id": prop["proposal_id"],
                    "proposal_version": prop["version"],
                    "terms_hash": prop["terms_hash"],
                    "tool_calls": tool_calls,
                    "steps": steps,
                }
            except DomainGuardError:
                continue

        with self.store._tx(immediate=True) as conn:
            conn.execute(
                "UPDATE cases SET status = ?, handoff_reason = ? WHERE case_id = ?",
                (CaseStatus.MANUAL_HANDOFF, "budget_exhausted", case_id),
            )
        return {"status": "escalated", "reason": "budget_exhausted", "tool_calls": tool_calls, "steps": steps}
