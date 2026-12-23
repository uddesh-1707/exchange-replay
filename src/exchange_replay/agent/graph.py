"""Bounded LangGraph exchange workflow with durable SQLite checkpoints and interrupt/resume."""

from __future__ import annotations

import sqlite3
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import CaseStatus, ItemPair, ProposalStatus, Role
from exchange_replay.mcp_server import ReadOnlyCatalogAdapter
from exchange_replay.tracing import TraceManager


class ExchangeGraphState(TypedDict, total=False):
    case_id: str
    customer_id: str
    order_id: str
    preferences: dict[str, Any]
    step_count: int
    max_steps: int
    order_snapshot: dict[str, Any]
    selected_pairs: list[dict[str, Any]]
    active_proposal_id: str | None
    active_proposal_version: int | None
    active_terms_hash: str | None
    proposal_reason: str
    last_blocked_reason: str | None
    outcome: str
    receipt_id: str | None
    handoff_reason: str | None
    simulate_post_commit_crash: bool


class ExchangeWorkflowRunner:
    """Runs the bounded read-only agent and durable approval/commit graph."""

    def __init__(
        self,
        store: ExchangeStore,
        checkpoint_db_path: str,
        tracer: TraceManager | None = None,
    ) -> None:
        self.store = store
        self.reads = ReadOnlyCatalogAdapter(store)
        self.checkpoint_db_path = checkpoint_db_path
        self.tracer = tracer or TraceManager()
        self._conn = sqlite3.connect(checkpoint_db_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = self._build_graph()

    def close(self) -> None:
        self._conn.close()

    def _build_graph(self) -> Any:
        builder = StateGraph(ExchangeGraphState)
        builder.add_node("gather_facts", self._gather_facts)
        builder.add_node("prepare_proposal", self._prepare_proposal)
        builder.add_node("await_approvals", self._await_approvals)
        builder.add_node("commit_exchange", self._commit_exchange)
        builder.add_node("manual_handoff", self._manual_handoff)

        builder.add_edge(START, "gather_facts")
        builder.add_conditional_edges(
            "gather_facts",
            self._route_after_gather,
            {
                "prepare_proposal": "prepare_proposal",
                "manual_handoff": "manual_handoff",
            },
        )
        builder.add_edge("prepare_proposal", "await_approvals")
        builder.add_conditional_edges(
            "await_approvals",
            self._route_after_approval,
            {
                "commit_exchange": "commit_exchange",
                "manual_handoff": "manual_handoff",
                "await_approvals": "await_approvals",
            },
        )
        builder.add_conditional_edges(
            "commit_exchange",
            self._route_after_commit,
            {
                "done": END,
                "gather_facts": "gather_facts",
                "manual_handoff": "manual_handoff",
            },
        )
        builder.add_edge("manual_handoff", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _gather_facts(self, state: ExchangeGraphState) -> dict[str, Any]:
        case_id = state["case_id"]
        step = state.get("step_count", 0) + 1
        max_steps = state.get("max_steps", 8)

        with self.tracer.tracer.start_as_current_span("agent.gather_facts") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("step_count", step)
            if step > max_steps:
                span.set_attribute("guard.outcome", "budget_exhausted")
                return {
                    "step_count": step,
                    "handoff_reason": "Step budget exhausted before finding valid replacement",
                    "selected_pairs": [],
                }

            customer = self.reads.find_customer(state["customer_id"])
            if "error" in customer:
                return {"step_count": step, "handoff_reason": "Customer not found", "selected_pairs": []}

            order = self.reads.get_order(state["order_id"], state["customer_id"])
            if "error" in order or order.get("status") != "delivered":
                return {
                    "step_count": step,
                    "handoff_reason": f"Order ineligible: {order.get('status', order.get('error'))}",
                    "selected_pairs": [],
                }

            policy = self.reads.get_policy_rules()
            span.set_attribute("policy.version", policy["policy_version"])

            keyboards = self.reads.search_catalog("keyboard")
            thermostats = self.reads.search_catalog("thermostat")

            # Match preferences deterministically from read-only catalog results.
            prefs = state.get("preferences", {})
            kbd_priority = prefs.get(
                "keyboard_backlights", ["rgb", "none", "white"]
            )
            chosen_kbd = None
            for backlight in kbd_priority:
                for k in keyboards:
                    if (
                        k["available"]
                        and k["attributes"].get("switch") == prefs.get("keyboard_switch", "clicky")
                        and k["attributes"].get("size") == prefs.get("keyboard_size", "full-size")
                        and k["attributes"].get("backlight") == backlight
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
                    == prefs.get("thermostat_compatibility", "google_home")
                ),
                None,
            )

            if not chosen_kbd or not chosen_therm:
                span.set_attribute("guard.outcome", "no_available_variant")
                return {
                    "step_count": step,
                    "order_snapshot": order,
                    "selected_pairs": [],
                    "handoff_reason": "No in-stock replacement variants match confirmed preferences",
                }

            items_by_id = {it["item_id"]: it for it in order["items"]}
            kbd_orig = items_by_id.get("item_kbd_1")
            therm_orig = items_by_id.get("item_therm_1")
            if not kbd_orig or not therm_orig:
                return {
                    "step_count": step,
                    "selected_pairs": [],
                    "handoff_reason": "Expected order items missing",
                }

            pairs = [
                ItemPair(
                    old_item_id=kbd_orig["item_id"],
                    new_item_id=chosen_kbd["variant_id"],
                    old_title=kbd_orig["title"],
                    new_title=chosen_kbd["title"],
                    old_price_cents=kbd_orig["price_cents"],
                    new_price_cents=chosen_kbd["price_cents"],
                ).to_dict(),
                ItemPair(
                    old_item_id=therm_orig["item_id"],
                    new_item_id=chosen_therm["variant_id"],
                    old_title=therm_orig["title"],
                    new_title=chosen_therm["title"],
                    old_price_cents=therm_orig["price_cents"],
                    new_price_cents=chosen_therm["price_cents"],
                ).to_dict(),
            ]
            reason = (
                f"Prepared exchange with {chosen_kbd['title']} and {chosen_therm['title']}"
                if not state.get("last_blocked_reason")
                else f"Re-proposed after block ({state['last_blocked_reason']}): {chosen_kbd['title']}"
            )
            span.set_attribute("proposal.keyboard_variant", chosen_kbd["variant_id"])
            return {
                "step_count": step,
                "order_snapshot": order,
                "selected_pairs": pairs,
                "proposal_reason": reason,
            }

    @staticmethod
    def _route_after_gather(state: ExchangeGraphState) -> Literal["prepare_proposal", "manual_handoff"]:
        if state.get("selected_pairs"):
            return "prepare_proposal"
        return "manual_handoff"

    def _prepare_proposal(self, state: ExchangeGraphState) -> dict[str, Any]:
        case_id = state["case_id"]
        pairs = [ItemPair(**p) for p in state["selected_pairs"]]
        with self.tracer.tracer.start_as_current_span("agent.prepare_proposal") as span:
            span.set_attribute("case_id", case_id)
            prop = self.store.create_proposal(
                case_id=case_id,
                item_pairs=pairs,
                reason=state.get("proposal_reason", "Exchange proposal"),
            )
            span.set_attribute("proposal_id", prop["proposal_id"])
            span.set_attribute("proposal_version", prop["version"])
            span.set_attribute("refund_cents", prop["refund_cents"])
            return {
                "active_proposal_id": prop["proposal_id"],
                "active_proposal_version": prop["version"],
                "active_terms_hash": prop["terms_hash"],
            }

    def _await_approvals(self, state: ExchangeGraphState) -> dict[str, Any]:
        """Interrupt without side effects; on resume, inspect authoritative store state."""
        _ = interrupt(
            {
                "case_id": state["case_id"],
                "proposal_id": state["active_proposal_id"],
                "proposal_version": state["active_proposal_version"],
                "terms_hash": state["active_terms_hash"],
            }
        )
        return {}

    def _route_after_approval(
        self, state: ExchangeGraphState
    ) -> Literal["commit_exchange", "manual_handoff", "await_approvals"]:
        bundle = self.store.get_case_bundle(state["case_id"])
        prop = next(
            (p for p in bundle["proposals"] if p["proposal_id"] == state["active_proposal_id"]),
            None,
        )
        if prop is None:
            return "manual_handoff"
        if prop["status"] in (ProposalStatus.REJECTED, ProposalStatus.EXPIRED):
            return "manual_handoff"
        if prop["status"] == ProposalStatus.APPROVED or prop["status"] == ProposalStatus.COMMITTED:
            return "commit_exchange"
        return "await_approvals"

    def _commit_exchange(self, state: ExchangeGraphState) -> dict[str, Any]:
        case_id = state["case_id"]
        prop_id = state["active_proposal_id"]
        prop_ver = state["active_proposal_version"]
        terms_hash = state["active_terms_hash"]
        assert prop_id is not None and prop_ver is not None and terms_hash is not None

        idempotency_key = f"commit:{case_id}:{prop_id}:v{prop_ver}"
        with self.tracer.tracer.start_as_current_span("server.commit_exchange") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("proposal_id", prop_id)
            span.set_attribute("proposal_version", prop_ver)
            res = self.store.commit_exchange(
                case_id=case_id,
                proposal_id=prop_id,
                proposal_version=prop_ver,
                terms_hash=terms_hash,
                actor_role=Role.SYSTEM_COMMIT,
                idempotency_key=idempotency_key,
            )
            span.set_attribute("commit.committed", res.committed)
            span.set_attribute("commit.idempotent_replay", res.idempotent_replay)
            if not res.committed:
                span.set_attribute("commit.blocked_reason", res.blocked_reason or "blocked")
                return {
                    "last_blocked_reason": res.blocked_reason,
                    "outcome": "blocked",
                }

            assert res.receipt is not None
            span.set_attribute("receipt_id", res.receipt.receipt_id)
            if state.get("simulate_post_commit_crash"):
                raise RuntimeError("Simulated crash after DB commit before checkpoint completion")

            return {
                "outcome": "committed",
                "receipt_id": res.receipt.receipt_id,
                "last_blocked_reason": None,
            }

    @staticmethod
    def _route_after_commit(state: ExchangeGraphState) -> Literal["done", "gather_facts", "manual_handoff"]:
        if state.get("outcome") == "committed":
            return "done"
        if state.get("step_count", 0) >= state.get("max_steps", 8):
            return "manual_handoff"
        return "gather_facts"

    def _manual_handoff(self, state: ExchangeGraphState) -> dict[str, Any]:
        case_id = state["case_id"]
        reason = state.get("handoff_reason") or "Declined or unresolved; routed to manual review"
        with self.tracer.tracer.start_as_current_span("agent.manual_handoff") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("handoff_reason", reason)
            with self.store._tx(immediate=True) as conn:
                conn.execute(
                    "UPDATE cases SET status = ?, handoff_reason = ? WHERE case_id = ?",
                    (CaseStatus.MANUAL_HANDOFF, reason, case_id),
                )
            return {"outcome": "manual_handoff", "handoff_reason": reason}

    def start_case(
        self,
        *,
        case_id: str,
        customer_id: str,
        order_id: str,
        preferences: dict[str, Any] | None = None,
        max_steps: int = 8,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": case_id}}
        initial: ExchangeGraphState = {
            "case_id": case_id,
            "customer_id": customer_id,
            "order_id": order_id,
            "preferences": preferences or {},
            "step_count": 0,
            "max_steps": max_steps,
            "simulate_post_commit_crash": False,
        }
        return self.graph.invoke(initial, config=config)

    def resume_case(
        self,
        *,
        case_id: str,
        simulate_post_commit_crash: bool = False,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": case_id}}
        self.graph.update_state(config, {"simulate_post_commit_crash": simulate_post_commit_crash})
        return self.graph.invoke(Command(resume={"resumed": True}), config=config)
