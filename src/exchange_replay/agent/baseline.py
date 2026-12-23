"""Plain ReAct baseline loop sharing the same MCP read tools, model driver, budget, and write guard."""

from __future__ import annotations

from typing import Any

from exchange_replay.agent.graph import ModelDriver, ScriptedNoKeyDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import DomainGuardError, ItemPair
from exchange_replay.mcp_server import ReadOnlyMCPClient


class PlainReActBaseline:
    """Plain tool-calling loop without guided stale-approval recovery."""

    def __init__(
        self,
        store: ExchangeStore,
        max_steps: int = 12,
        driver: ModelDriver | None = None,
    ) -> None:
        self.store = store
        self.mcp = ReadOnlyMCPClient(store)
        self.max_steps = max_steps
        self.driver: ModelDriver = driver or ScriptedNoKeyDriver()

    def _infer_category(self, item: dict[str, Any]) -> str:
        conn = self.store._connect()
        try:
            row = conn.execute(
                "SELECT category FROM catalog_variants WHERE variant_id = ?", (item["variant_id"],)
            ).fetchone()
            return str(row["category"]) if row else "general"
        finally:
            conn.close()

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
                self.store.transition_to_handoff(case_id=case_id, reason="customer_not_found")
                return {"status": "escalated", "reason": "customer_not_found", "tool_calls": tool_calls, "steps": steps}

            steps += 1
            order = self.mcp.call_tool("get_order", {"order_id": order_id, "customer_id": customer_id})
            tool_calls.append("get_order")
            if "error" in order or order.get("status") != "delivered":
                self.store.transition_to_handoff(case_id=case_id, reason="order_ineligible")
                return {"status": "escalated", "reason": "order_ineligible", "tool_calls": tool_calls, "steps": steps}

            steps += 1
            _ = self.mcp.call_tool("get_policy_rules", {})
            tool_calls.append("get_policy_rules")

            catalog_by_cat: dict[str, list[dict[str, Any]]] = {}
            pairs: list[ItemPair] = []
            for item in order["items"]:
                steps += 1
                if steps > self.max_steps:
                    self.store.transition_to_handoff(case_id=case_id, reason="budget_exhausted")
                    return {"status": "escalated", "reason": "budget_exhausted", "tool_calls": tool_calls, "steps": steps}
                cat = self._infer_category(item)
                if cat not in catalog_by_cat:
                    catalog_by_cat[cat] = self.mcp.call_tool("search_catalog", {"category": cat})
                    tool_calls.append("search_catalog")
                chosen = self.driver.select_replacement_for_item(
                    item=item, candidates=catalog_by_cat[cat], preferences=preferences
                )
                if not chosen:
                    self.store.transition_to_handoff(case_id=case_id, reason="no_matching_stock")
                    return {"status": "escalated", "reason": "no_matching_stock", "tool_calls": tool_calls, "steps": steps}
                pairs.append(
                    ItemPair(
                        old_item_id=item["item_id"],
                        new_item_id=chosen["variant_id"],
                        old_title=item["title"],
                        new_title=chosen["title"],
                        old_price_cents=item["price_cents"],
                        new_price_cents=chosen["price_cents"],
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

        self.store.transition_to_handoff(case_id=case_id, reason="budget_exhausted")
        return {"status": "escalated", "reason": "budget_exhausted", "tool_calls": tool_calls, "steps": steps}
