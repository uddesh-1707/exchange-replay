"""Bounded LangGraph exchange workflow with generalized MCP read loop and durable checkpoints."""

from __future__ import annotations

import sqlite3
from typing import Any, Literal, Protocol, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import CaseStatus, DomainGuardError, ItemPair, ProposalStatus, Role
from exchange_replay.mcp_server import ReadOnlyMCPClient
from exchange_replay.tracing import TraceManager


class ModelDriver(Protocol):
    """Pluggable decision interface for selecting replacement items from MCP observations."""

    name: str

    def select_replacement_for_item(
        self,
        *,
        item: dict[str, Any],
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
    ) -> dict[str, Any] | None: ...


class ScriptedNoKeyDriver:
    """Deterministic no-key driver for offline replay and evaluation across product categories."""

    name = "scripted-no-key"

    def select_replacement_for_item(
        self,
        *,
        item: dict[str, Any],
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
    ) -> dict[str, Any] | None:
        item_prefs = preferences.get(item["item_id"], {})
        # Support case-0 keyboard/thermostat preferences as well as generic category preferences.
        if "kbd" in item["item_id"] or "keyboard" in item["title"].lower():
            priority = preferences.get("keyboard_backlights", item_prefs.get("backlights", ["rgb", "none", "white"]))
            req_switch = preferences.get("keyboard_switch", item_prefs.get("switch", "clicky"))
            req_size = preferences.get("keyboard_size", item_prefs.get("size", "full-size"))
            for backlight in priority:
                for c in candidates:
                    if (
                        c["available"]
                        and c["variant_id"] != item["variant_id"]
                        and c["attributes"].get("switch") == req_switch
                        and c["attributes"].get("size") == req_size
                        and c["attributes"].get("backlight") == backlight
                    ):
                        return c
            return None

        if "therm" in item["item_id"] or "thermostat" in item["title"].lower():
            compat = preferences.get("thermostat_compatibility", item_prefs.get("compatibility", "google_home"))
            return next(
                (
                    c
                    for c in candidates
                    if c["available"]
                    and c["variant_id"] != item["variant_id"]
                    and c["attributes"].get("compatibility") == compat
                ),
                None,
            )

        # Generic category fallback: match any requested attributes or first available different variant.
        return next(
            (
                c
                for c in candidates
                if c["available"]
                and c["variant_id"] != item["variant_id"]
                and all(c["attributes"].get(k) == v for k, v in item_prefs.items())
            ),
            None,
        )


class ConfigurableModelDriver:
    """Placeholder for live LLM driver; refuses execution unless live usage is explicitly authorized."""

    def __init__(self, model_name: str, authorized: bool = False) -> None:
        self.name = model_name
        self.authorized = authorized

    def select_replacement_for_item(
        self,
        *,
        item: dict[str, Any],
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not self.authorized:
            raise RuntimeError(f"Live model execution ({self.name}) is NOT RUN (unauthorized)")
        raise NotImplementedError("Live model execution requires configured provider credentials")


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
    proposal_drift_error: bool
    outcome: str
    receipt_id: str | None
    handoff_reason: str | None
    simulate_post_commit_crash: bool


class ExchangeWorkflowRunner:
    """Runs the bounded read-only MCP agent and durable approval/commit graph."""

    def __init__(
        self,
        store: ExchangeStore,
        checkpoint_db_path: str,
        tracer: TraceManager | None = None,
        driver: ModelDriver | None = None,
    ) -> None:
        self.store = store
        self.mcp = ReadOnlyMCPClient(store)
        self.checkpoint_db_path = checkpoint_db_path
        self.tracer = tracer or TraceManager(store=store)
        self.driver: ModelDriver = driver or ScriptedNoKeyDriver()
        self._conn: sqlite3.Connection | None = None
        self.checkpointer: SqliteSaver | None = None
        self.graph: Any = None
        if not store.read_only:
            self._conn = sqlite3.connect(checkpoint_db_path, check_same_thread=False)
            self.checkpointer = SqliteSaver(self._conn)
            self.graph = self._build_graph()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _traced_mcp_call(self, case_id: str, tool_name: str, args: dict[str, Any]) -> Any:
        with self.tracer.tracer.start_as_current_span(f"mcp.{tool_name}") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("mcp.tool", tool_name)
            result = self.mcp.call_tool(tool_name, args)
            if isinstance(result, dict) and "error" in result:
                span.set_attribute("mcp.outcome", str(result["error"]))
            else:
                span.set_attribute("mcp.outcome", "ok")
            return result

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
        builder.add_conditional_edges(
            "prepare_proposal",
            self._route_after_prepare,
            {
                "await_approvals": "await_approvals",
                "gather_facts": "gather_facts",
                "manual_handoff": "manual_handoff",
            },
        )
        builder.add_conditional_edges(
            "await_approvals",
            self._route_after_approval,
            {
                "commit_exchange": "commit_exchange",
                "gather_facts": "gather_facts",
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
        steps = state.get("step_count", 0)
        max_steps = state.get("max_steps", 12)

        def next_step() -> int:
            nonlocal steps
            steps += 1
            return steps

        with self.tracer.tracer.start_as_current_span("agent.gather_facts") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("driver", self.driver.name)

            if next_step() > max_steps:
                span.set_attribute("guard.outcome", "budget_exhausted")
                return {"step_count": steps, "handoff_reason": "Step budget exhausted", "selected_pairs": []}

            customer = self._traced_mcp_call(case_id, "find_customer", {"customer_id": state["customer_id"]})
            if "error" in customer:
                return {"step_count": steps, "handoff_reason": "Customer not found", "selected_pairs": []}

            if next_step() > max_steps:
                return {"step_count": steps, "handoff_reason": "Step budget exhausted", "selected_pairs": []}

            order = self._traced_mcp_call(
                case_id, "get_order", {"order_id": state["order_id"], "customer_id": state["customer_id"]}
            )
            if "error" in order or order.get("status") != "delivered":
                return {
                    "step_count": steps,
                    "handoff_reason": f"Order ineligible: {order.get('status', order.get('error'))}",
                    "selected_pairs": [],
                }

            if next_step() > max_steps:
                return {"step_count": steps, "handoff_reason": "Step budget exhausted", "selected_pairs": []}
            policy = self._traced_mcp_call(case_id, "get_policy_rules", {})
            span.set_attribute("policy.version", policy["policy_version"])

            # Look up only the catalog categories present in this order.
            catalog_by_cat: dict[str, list[dict[str, Any]]] = {}
            pairs: list[dict[str, Any]] = []
            for item in order["items"]:
                if next_step() > max_steps:
                    return {"step_count": steps, "handoff_reason": "Step budget exhausted", "selected_pairs": []}
                # Infer category from item variant lookup via read-only MCP.
                cat = self._infer_category(item)
                if cat not in catalog_by_cat:
                    catalog_by_cat[cat] = self._traced_mcp_call(case_id, "search_catalog", {"category": cat})
                chosen = self.driver.select_replacement_for_item(
                    item=item,
                    candidates=catalog_by_cat[cat],
                    preferences=state.get("preferences", {}),
                )
                if chosen is None:
                    span.set_attribute("guard.outcome", "no_available_variant")
                    return {
                        "step_count": steps,
                        "order_snapshot": order,
                        "selected_pairs": [],
                        "handoff_reason": f"No in-stock replacement variant for {item['title']}",
                    }
                pairs.append(
                    ItemPair(
                        old_item_id=item["item_id"],
                        new_item_id=chosen["variant_id"],
                        old_title=item["title"],
                        new_title=chosen["title"],
                        old_price_cents=item["price_cents"],
                        new_price_cents=chosen["price_cents"],
                    ).to_dict()
                )

            span.set_attribute("step_count", steps)
            reason = (
                f"Prepared exchange for {len(pairs)} item(s)"
                if not state.get("last_blocked_reason")
                else f"Re-proposed after block ({state['last_blocked_reason']})"
            )
            return {
                "step_count": steps,
                "order_snapshot": order,
                "selected_pairs": pairs,
                "proposal_reason": reason,
                "proposal_drift_error": False,
            }

    def _infer_category(self, item: dict[str, Any]) -> str:
        conn = self.store._connect()
        try:
            row = conn.execute(
                "SELECT category FROM catalog_variants WHERE variant_id = ?", (item["variant_id"],)
            ).fetchone()
            return str(row["category"]) if row else "general"
        finally:
            conn.close()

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
            try:
                prop = self.store.create_proposal(
                    case_id=case_id,
                    item_pairs=pairs,
                    reason=state.get("proposal_reason", "Exchange proposal"),
                )
            except DomainGuardError as exc:
                span.set_attribute("guard.outcome", exc.code)
                return {
                    "proposal_drift_error": True,
                    "last_blocked_reason": exc.message,
                    "handoff_reason": f"Quote drift before proposal: {exc.message}",
                }
            span.set_attribute("proposal_id", prop["proposal_id"])
            span.set_attribute("proposal_version", prop["version"])
            return {
                "active_proposal_id": prop["proposal_id"],
                "active_proposal_version": prop["version"],
                "active_terms_hash": prop["terms_hash"],
                "proposal_drift_error": False,
            }

    @staticmethod
    def _route_after_prepare(
        state: ExchangeGraphState,
    ) -> Literal["await_approvals", "gather_facts", "manual_handoff"]:
        if not state.get("proposal_drift_error"):
            return "await_approvals"
        if state.get("step_count", 0) >= state.get("max_steps", 12):
            return "manual_handoff"
        return "gather_facts"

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
    ) -> Literal["commit_exchange", "gather_facts", "manual_handoff", "await_approvals"]:
        bundle = self.store.get_case_bundle(state["case_id"])
        if bundle["case"]["status"] == CaseStatus.MANUAL_HANDOFF:
            return "manual_handoff"
        if bundle["case"]["status"] == CaseStatus.COMPLETED:
            return "commit_exchange"
        prop = next(
            (p for p in bundle["proposals"] if p["proposal_id"] == state["active_proposal_id"]),
            None,
        )
        if prop is None or prop["status"] == ProposalStatus.REJECTED:
            return "manual_handoff"
        if prop["status"] in (ProposalStatus.BLOCKED, ProposalStatus.EXPIRED):
            return "gather_facts"
        if prop["status"] in (ProposalStatus.APPROVED, ProposalStatus.COMMITTED):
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
        if state.get("step_count", 0) >= state.get("max_steps", 12):
            return "manual_handoff"
        return "gather_facts"

    def _manual_handoff(self, state: ExchangeGraphState) -> dict[str, Any]:
        case_id = state["case_id"]
        reason = state.get("handoff_reason") or "Declined or unresolved; routed to manual review"
        with self.tracer.tracer.start_as_current_span("agent.manual_handoff") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("handoff_reason", reason)
            self.store.transition_to_handoff(case_id=case_id, reason=reason)
            return {"outcome": "manual_handoff", "handoff_reason": reason}

    def start_case(
        self,
        *,
        case_id: str,
        customer_id: str,
        order_id: str,
        preferences: dict[str, Any] | None = None,
        max_steps: int = 12,
    ) -> dict[str, Any]:
        """Atomically start a case or reconcile/return durable state if already active/terminal."""
        self.store._require_writable()
        claim = self.store.claim_case_start(case_id=case_id)
        if claim["action"] == "completed":
            self._reconcile_terminal_checkpoint(case_id)
            return {"outcome": "committed", "receipt_id": claim["receipt_id"]}
        if claim["action"] == "manual_handoff":
            self._reconcile_terminal_checkpoint(case_id)
            return {"outcome": "manual_handoff", "handoff_reason": claim["handoff_reason"]}
        if claim["action"] == "already_active":
            return {
                "outcome": "already_active",
                "active_proposal_id": claim["active_proposal_id"],
                "active_proposal_version": claim["active_proposal_version"],
            }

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

    def _reconcile_terminal_checkpoint(self, case_id: str) -> None:
        """Advance any pending LangGraph checkpoint to END when SQLite is already terminal."""
        config = {"configurable": {"thread_id": case_id}}
        snapshot = self.graph.get_state(config)
        if snapshot.next:
            self.graph.update_state(config, {"simulate_post_commit_crash": False})
            self.graph.invoke(Command(resume={"reconciled": True}), config=config)

    def resume_case(
        self,
        *,
        case_id: str,
        simulate_post_commit_crash: bool = False,
    ) -> dict[str, Any]:
        """Reconcile with durable store state and resume the paused workflow to completion."""
        self.store._require_writable()
        bundle = self.store.get_case_bundle(case_id)
        status = bundle["case"]["status"]
        if status == CaseStatus.COMPLETED and bundle["receipt"]:
            self._reconcile_terminal_checkpoint(case_id)
            return {"outcome": "committed", "receipt_id": bundle["receipt"]["receipt_id"]}
        if status == CaseStatus.MANUAL_HANDOFF:
            self._reconcile_terminal_checkpoint(case_id)
            return {"outcome": "manual_handoff", "handoff_reason": bundle["case"]["handoff_reason"]}

        config = {"configurable": {"thread_id": case_id}}
        self.graph.update_state(config, {"simulate_post_commit_crash": simulate_post_commit_crash})
        return self.graph.invoke(Command(resume={"resumed": True}), config=config)
