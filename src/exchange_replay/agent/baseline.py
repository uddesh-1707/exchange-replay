"""Plain ReAct baseline without guided stale-approval recovery."""

from __future__ import annotations

from typing import Any

from exchange_replay.agent.graph import ModelDriver, ScriptedNoKeyDriver, run_read_loop
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import DomainGuardError, ItemPair
from exchange_replay.mcp_server import McpReader, ReadOnlyMCPClient


class PlainReActBaseline:
    """Plain tool-calling loop sharing the guided workflow's read and write guards."""

    def __init__(self, store: ExchangeStore, max_steps: int = 12, driver: ModelDriver | None = None,
                 mcp: McpReader | None = None) -> None:
        self.store = store
        self.mcp: McpReader = mcp or ReadOnlyMCPClient(store)
        self.max_steps = max_steps
        self.driver = driver or ScriptedNoKeyDriver()

    def run_until_approval(
        self, *, case_id: str, customer_id: str, order_id: str, preferences: dict[str, Any],
    ) -> dict[str, Any]:
        context = {"case_id": case_id, "customer_id": customer_id, "order_id": order_id, "preferences": preferences}
        steps = 0
        while True:
            result = run_read_loop(mcp=self.mcp.for_run(customer_id, case_id), driver=self.driver, context=context,
                                   steps=steps, max_steps=self.max_steps)
            steps = result["step_count"]
            if not result["selected_pairs"]:
                reason = result["handoff_reason"]
                self.store.transition_to_handoff(case_id=case_id, reason=reason)
                return {"status": "escalated", "reason": reason, "steps": steps}
            try:
                prop = self.store.create_proposal(
                    case_id=case_id, item_pairs=[ItemPair(**pair) for pair in result["selected_pairs"]],
                    reason="Plain ReAct V1",
                )
                return {"status": "awaiting_approval", "proposal_id": prop["proposal_id"],
                        "proposal_version": prop["version"], "terms_hash": prop["terms_hash"], "steps": steps}
            except DomainGuardError as exc:
                if exc.code in ("active_proposal_changed", "active_proposal_exists", "case_terminal"):
                    return {"status": "state_changed", "reason": exc.code, "steps": steps}
                if steps >= self.max_steps:
                    self.store.transition_to_handoff(case_id=case_id, reason="Step budget exhausted")
                    return {"status": "escalated", "reason": "Step budget exhausted", "steps": steps}
