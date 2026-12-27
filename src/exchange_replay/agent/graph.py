"""Bounded LangGraph exchange workflow with shared MCP budget, model driver, and durable checkpoints."""

from __future__ import annotations

import copy
import hashlib
import itertools
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import (
    CaseStatus,
    DomainGuardError,
    ItemPair,
    ProposalStatus,
    ReadSourceUnavailable,
    Role,
)
from exchange_replay.domain.pg import PgConnection
from exchange_replay.mcp_server import TOOL_ARGUMENTS, ReadOnlyMCPClient, ToolCaller
from exchange_replay.tracing import TraceManager


class BudgetExhaustedError(RuntimeError):
    """Raised when the bounded MCP tool-call budget is reached."""


def budgeted_mcp_call(
    *,
    mcp: ToolCaller,
    case_id: str,
    tool_name: str,
    args: dict[str, Any],
    steps: int,
    max_steps: int,
    tracer: TraceManager | None = None,
) -> tuple[Any, int]:
    """Enforce pre-call step budget and invoke a typed read-only MCP tool."""
    next_steps = steps + 1
    if next_steps > max_steps:
        raise BudgetExhaustedError("Step budget exhausted before MCP call")
    if tracer is not None:
        with tracer.tracer.start_as_current_span(f"mcp.{tool_name}") as span:
            span.set_attribute("case_id", case_id)
            span.set_attribute("mcp.tool", tool_name)
            result = mcp.call_tool(tool_name, args)
            span.set_attribute("mcp.outcome", str(result["error"]) if isinstance(result, dict) and "error" in result else "ok")
            return result, next_steps
    return mcp.call_tool(tool_name, args), next_steps


class ModelDriver(Protocol):
    """Select the next read, proposal or handoff from observed results."""

    name: str

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]: ...


class ScriptedNoKeyDriver:
    """Deterministic no-key driver for offline replay and evaluation across product categories."""

    name = "scripted-no-key"

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        results = {item["name"]: item["result"] for item in observations if item["name"] != "search_catalog"}
        if "find_customer" not in results:
            return {"type": "tool", "name": "find_customer", "arguments": {"customer_id": context["customer_id"]}}
        if "error" in results["find_customer"]:
            return {"type": "handoff", "reason": "Customer not found"}
        if "get_order" not in results:
            return {"type": "tool", "name": "get_order", "arguments": {"customer_id": context["customer_id"], "order_id": context["order_id"]}}
        order = results["get_order"]
        if "error" in order or order.get("status") != "delivered":
            return {"type": "handoff", "reason": "Order ineligible"}
        if "get_policy_rules" not in results:
            return {"type": "tool", "name": "get_policy_rules", "arguments": {}}
        preferences = context.get("preferences", {})
        if "request" in preferences:
            # The scripted driver cannot read prose; free text means a request other than the structured exchange it handles.
            return {"type": "handoff", "reason": "Policy requires manual review"}
        requested = preferences.get("requested_item_ids")
        items = [item for item in order["items"] if requested is None or item["item_id"] in requested]
        if not items or (requested is not None and {item["item_id"] for item in items} != set(requested)):
            return {"type": "handoff", "reason": "Requested items not found"}
        catalogs = {item["arguments"]["category"]: item["result"] for item in observations if item["name"] == "search_catalog"}
        pairs = []
        for item in items:
            if item["category"] not in catalogs:
                return {"type": "tool", "name": "search_catalog", "arguments": {"category": item["category"]}}
            chosen = self.select_replacement_for_item(item=item, candidates=catalogs[item["category"]], preferences=preferences)
            if chosen is None:
                return {"type": "handoff", "reason": "No in-stock replacement"}
            pairs.append({"old_item_id": item["item_id"], "new_item_id": chosen["variant_id"]})
        return {"type": "propose", "pairs": pairs}

    def select_replacement_for_item(
        self,
        *,
        item: dict[str, Any],
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Pick the first in-stock variant matching the stated options.

        A list value ranks acceptable alternatives for that option, earlier first; without
        stated options for the line there is nothing to match, so no replacement is chosen.
        """
        item_prefs = preferences.get(item["item_id"])
        if not item_prefs:
            return None
        ranked = itertools.product(*[v if isinstance(v, list) else [v] for v in item_prefs.values()])
        for combo in ranked:
            wanted = dict(zip(item_prefs, combo))
            for c in candidates:
                if (c["available"] and c["variant_id"] != item["variant_id"]
                        and all(c["attributes"].get(k) == v for k, v in wanted.items())):
                    return c
        return None


class ConfigurableModelDriver:
    """Configurable model driver; invokes injected model_fn only when explicitly authorized."""

    def __init__(
        self,
        model_name: str,
        *,
        authorized: bool = False,
        model_fn: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        self.name = model_name
        self.authorized = authorized
        self.model_fn = model_fn

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.authorized:
            raise RuntimeError(f"Live model execution ({self.name}) is NOT RUN (unauthorized)")
        if self.model_fn is None:
            raise RuntimeError(f"ConfigurableModelDriver ({self.name}) requires a model_fn when authorized")
        return self.model_fn(context, observations)


# Driver handoff text is model-controlled, so only these labels are stored; anything else is generic.
HANDOFF_REASON_LABELS = frozenset({
    "Customer not found",
    "Order ineligible",
    "Requested items not found",
    "No in-stock replacement",
    "Customer requested manual review",
    "Policy requires manual review",
})
GENERIC_HANDOFF_REASON = "Driver requested handoff"


def is_listed_handoff_reason(reason: Any) -> bool:
    """Whether model-controlled reason text is one of the stored labels; non-strings are never hashed."""
    return isinstance(reason, str) and reason in HANDOFF_REASON_LABELS


_PAIR_FIELD_TYPES = {
    "old_item_id": str, "new_item_id": str, "old_title": str, "new_title": str,
    "old_price_cents": int, "new_price_cents": int,
}
MAX_VERDICT_PAIRS = 50


def read_verdict(result: Any, *, steps: int, max_steps: int) -> dict[str, Any]:
    """Copy only the read verdict out of another process's reply: a bounded step count, exact item pairs or a handoff reason.

    The reply is data from a process that holds no write authority, so it never becomes graph state as sent. Case,
    proposal and approval fields stay owned by this process, and every pair is still checked against the stored order
    and the live catalog before a proposal is written.
    """
    if not isinstance(result, dict):
        raise ReadSourceUnavailable("worker_bad_payload")
    count, pairs = result.get("step_count"), result.get("selected_pairs")
    if type(count) is not int or not steps <= count <= max_steps:
        raise ReadSourceUnavailable("worker_bad_payload")
    if not isinstance(pairs, list) or len(pairs) > MAX_VERDICT_PAIRS:
        raise ReadSourceUnavailable("worker_bad_payload")
    clean = []
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != set(_PAIR_FIELD_TYPES) \
                or any(type(pair[key]) is not kind for key, kind in _PAIR_FIELD_TYPES.items()):
            raise ReadSourceUnavailable("worker_bad_payload")
        clean.append({key: pair[key] for key in _PAIR_FIELD_TYPES})
    if clean:
        return {"step_count": count, "selected_pairs": clean}
    reason = result.get("handoff_reason")
    return {"step_count": count, "selected_pairs": [],
            "handoff_reason": reason if is_listed_handoff_reason(reason) else GENERIC_HANDOFF_REASON}


def is_valid_read_request(name: Any, args: Any, context: dict[str, Any]) -> bool:
    """Whether a driver's tool request names a read tool with exactly its string arguments for this customer."""
    return (isinstance(name, str) and name in TOOL_ARGUMENTS and isinstance(args, dict)
            and set(args) == TOOL_ARGUMENTS[name] and all(isinstance(v, str) for v in args.values())
            and ("customer_id" not in args or args["customer_id"] == context["customer_id"]))


def check_proposal(context: dict[str, Any], observations: list[dict[str, Any]], selected: list[Any]) -> dict[str, Any]:
    """The read loop's verdict on a proposed exchange: its pairs and order, or the handoff reason that refuses it.

    The evaluation scorer calls this too, so a refused proposal is never scored as a correct one.
    """
    customers = [o["result"] for o in observations if o["name"] == "find_customer"]
    orders = [o["result"] for o in observations if o["name"] == "get_order" and o["arguments"]["order_id"] == context["order_id"]]
    policies = [o["result"] for o in observations if o["name"] == "get_policy_rules"]
    if not customers or not orders or not policies or customers[-1].get("customer_id") != context["customer_id"] or orders[-1].get("status") != "delivered" or "error" in policies[-1]:
        return {"selected_pairs": [], "handoff_reason": "Required facts not observed"}
    order = orders[-1]
    items = {item["item_id"]: item for item in order["items"]}
    requested = context.get("preferences", {}).get("requested_item_ids")
    expected_ids = set(items) if requested is None else set(requested)
    if (not expected_ids or not expected_ids <= items.keys() or len(selected) != len(expected_ids)
            or any(not isinstance(pair, dict) or set(pair) != {"old_item_id", "new_item_id"}
                   or any(not isinstance(value, str) for value in pair.values()) for pair in selected)
            or {pair["old_item_id"] for pair in selected} != expected_ids):
        return {"selected_pairs": [], "handoff_reason": "Proposal does not match requested items"}
    catalogs = {o["arguments"]["category"]: o["result"] for o in observations if o["name"] == "search_catalog"}
    pairs = []
    for pair in selected:
        item = items[pair["old_item_id"]]
        candidates = catalogs.get(item["category"], [])
        chosen = next((c for c in candidates if c["variant_id"] == pair["new_item_id"] and c["available"] and c["variant_id"] != item["variant_id"]), None)
        if chosen is None:
            return {"selected_pairs": [], "handoff_reason": "Replacement was not observed in stock"}
        pairs.append(ItemPair(item["item_id"], chosen["variant_id"], item["title"], chosen["title"], item["price_cents"], chosen["price_cents"]).to_dict())
    return {"selected_pairs": pairs, "order_snapshot": order}


def run_read_loop(
    *, mcp: ToolCaller, driver: ModelDriver, context: dict[str, Any],
    steps: int, max_steps: int, tracer: TraceManager | None = None,
) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    while True:
        action = driver.next_action(copy.deepcopy(context), copy.deepcopy(observations))
        if not isinstance(action, dict):
            return {"step_count": steps, "selected_pairs": [], "handoff_reason": "Invalid driver action"}
        kind = action.get("type")
        if kind == "handoff":
            reason = action.get("reason")
            label = reason if is_listed_handoff_reason(reason) else GENERIC_HANDOFF_REASON
            return {"step_count": steps, "selected_pairs": [], "handoff_reason": label}
        if kind == "tool":
            name, args = action.get("name"), action.get("arguments")
            if not is_valid_read_request(name, args, context):
                return {"step_count": steps, "selected_pairs": [], "handoff_reason": "Invalid read tool request"}
            try:
                result, steps = budgeted_mcp_call(mcp=mcp, case_id=context["case_id"], tool_name=cast(str, name),
                                                  args=cast(dict[str, Any], args), steps=steps, max_steps=max_steps, tracer=tracer)
            except BudgetExhaustedError:
                return {"step_count": steps, "selected_pairs": [], "handoff_reason": "Step budget exhausted"}
            observations.append({"name": name, "arguments": args, "result": result})
            continue
        if kind != "propose" or not isinstance(action.get("pairs"), list):
            return {"step_count": steps, "selected_pairs": [], "handoff_reason": "Invalid driver action"}
        return {"step_count": steps, **check_proposal(context, observations, action["pairs"])}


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


class ReadWorker(Protocol):
    def run_read_loop(self, *, context: dict[str, Any], steps: int, max_steps: int, tracer: TraceManager, span: Any) -> dict[str, Any]: ...


class ExchangeWorkflowRunner:
    """Runs the bounded read-only MCP agent and durable approval/commit graph."""

    def __init__(
        self,
        store: ExchangeStore,
        checkpoint_db_path: str,
        tracer: TraceManager | None = None,
        driver: ModelDriver | None = None,
        read_worker: ReadWorker | None = None,
    ) -> None:
        self.store = store
        # When set, the driver and read loop run in a credential-free worker process; this process only mints its token.
        self.read_worker = read_worker
        self.mcp = ReadOnlyMCPClient(store)
        self.checkpoint_db_path = checkpoint_db_path
        self._owns_tracer = tracer is None
        self.tracer = tracer or TraceManager(store=store)
        self.driver: ModelDriver = driver or ScriptedNoKeyDriver()
        attach = getattr(self.driver, "attach_tracer", None)
        if attach is not None:
            attach(self.tracer)
        self._conn: sqlite3.Connection | None = None
        self.checkpointer: SqliteSaver | None = None
        self.graph: Any = None
        if not store.read_only:
            self._conn = sqlite3.connect(checkpoint_db_path, check_same_thread=False)
            self.checkpointer = SqliteSaver(self._conn)
            self.graph = self._build_graph()

    def close(self) -> None:
        if self._owns_tracer:
            self.tracer.close()
        if self._conn is not None:
            self._conn.close()
            self._conn = None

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
            {"prepare_proposal": "prepare_proposal", "manual_handoff": "manual_handoff"},
        )
        builder.add_conditional_edges(
            "prepare_proposal",
            self._route_after_prepare,
            {"await_approvals": "await_approvals", "gather_facts": "gather_facts", "manual_handoff": "manual_handoff"},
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
            {"done": END, "gather_facts": "gather_facts", "manual_handoff": "manual_handoff"},
        )
        builder.add_edge("manual_handoff", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _gather_facts(self, state: ExchangeGraphState) -> dict[str, Any]:
        context = {
            "case_id": state["case_id"], "customer_id": state["customer_id"],
            "order_id": state["order_id"], "preferences": state.get("preferences", {}),
        }
        with self.tracer.tracer.start_as_current_span("agent.gather_facts") as span:
            span.set_attribute("case_id", state["case_id"])
            span.set_attribute("driver", self.driver.name)
            steps, max_steps = state.get("step_count", 0), state.get("max_steps", 12)
            if self.read_worker is not None:
                result = self.read_worker.run_read_loop(context=context, steps=steps, max_steps=max_steps,
                                                        tracer=self.tracer, span=span)
                result = read_verdict(result, steps=steps, max_steps=max_steps)
                if result["selected_pairs"]:
                    result = {**result, **self._recheck_pairs(context, result["selected_pairs"])}
            else:
                result = run_read_loop(mcp=self.mcp, driver=self.driver, context=context, steps=steps,
                                       max_steps=max_steps, tracer=self.tracer)
            span.set_attribute("step_count", result["step_count"])
            if result["selected_pairs"]:
                result["proposal_reason"] = (
                    f"Re-proposed after block ({state['last_blocked_reason']})"
                    if state.get("last_blocked_reason") else f"Prepared exchange for {len(result['selected_pairs'])} item(s)"
                )
                result["proposal_drift_error"] = False
            return result

    def _recheck_pairs(self, context: dict[str, Any], pairs: list[dict[str, Any]]) -> dict[str, Any]:
        """Judge a worker's pairs again from this process's own store, with the same rules the in-process loop applies.

        The worker only read through a scoped token; the store ownership, stock and price checks at proposal time do not
        know the requested items or which replacements are eligible, so those are decided here and never taken on trust.
        """
        def read(name: str, **args: str) -> dict[str, Any]:
            return {"name": name, "arguments": args, "result": self.mcp.call_tool(name, args)}

        observations = [read("find_customer", customer_id=context["customer_id"]),
                        read("get_order", customer_id=context["customer_id"], order_id=context["order_id"]),
                        read("get_policy_rules")]
        order = observations[1]["result"]
        for category in sorted({item["category"] for item in order.get("items", [])}):
            observations.append(read("search_catalog", category=category))
        checked = check_proposal(context, observations, [{"old_item_id": p["old_item_id"], "new_item_id": p["new_item_id"]} for p in pairs])
        ids = [(p["old_item_id"], p["new_item_id"]) for p in pairs]
        if [(p["old_item_id"], p["new_item_id"]) for p in checked["selected_pairs"]] != ids:
            return {"selected_pairs": [], "handoff_reason": checked.get("handoff_reason", "Proposal does not match requested items")}
        # Same items and eligible replacements. A price that moved since the worker read is not an invalid selection: the
        # worker's terms go on to the proposal write, whose price guard rejects stale terms and sends the run back to read.
        return {"selected_pairs": pairs}

    @staticmethod
    def _route_after_gather(state: ExchangeGraphState) -> Literal["prepare_proposal", "manual_handoff"]:
        return "prepare_proposal" if state.get("selected_pairs") else "manual_handoff"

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
                    expected_active_proposal_id=state.get("active_proposal_id"),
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
                return {"last_blocked_reason": res.blocked_reason, "outcome": "blocked"}

            assert res.receipt is not None
            span.set_attribute("receipt_id", res.receipt.receipt_id)
            if state.get("simulate_post_commit_crash"):
                raise RuntimeError("Simulated crash after DB commit before checkpoint completion")

            return {"outcome": "committed", "receipt_id": res.receipt.receipt_id, "last_blocked_reason": None}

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
            changed = self.store.transition_to_handoff(
                case_id=case_id, reason=reason, expected_active_proposal_id=state.get("active_proposal_id")
            )
            return {"outcome": "manual_handoff" if changed else "state_changed", "handoff_reason": reason}

    @contextmanager
    def _lifecycle_lock(self, case_id: str):
        """Claim one case's workflow run, or yield False when another run already holds it.

        The claim is a per-case SQLite lock file (a Postgres advisory lock on Postgres) that never waits: a second caller returns at once instead of
        queueing behind a run that is inside a model call, and runs on other cases are never affected.
        """
        safe = hashlib.sha256(case_id.encode()).hexdigest()[:16]
        if self.store.postgres:
            # A session advisory lock on a connection outside the pool: closing it ends the session and with it the
            # lock, so a failed unlock can never leave a held lock on a connection another caller borrows.
            key = int(safe, 16) & 0x7FFFFFFFFFFFFFFF
            lock_conn = PgConnection(self.store.db_path, dedicated=True)
            try:
                claimed = lock_conn.execute("SELECT pg_try_advisory_lock(?) AS ok", (key,)).fetchone()["ok"]
                yield bool(claimed)
            finally:
                lock_conn.close()
            return
        path = str(Path(self.store.db_path).resolve()) + f".lifecycle-{safe}.lock"
        conn = sqlite3.connect(path, timeout=0, isolation_level=None)
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc):
                    raise
                yield False
                return
            yield True
            conn.commit()
        finally:
            conn.close()

    def start_case(
        self,
        *,
        case_id: str,
        customer_id: str,
        order_id: str,
        preferences: dict[str, Any] | None = None,
        max_steps: int = 12,
    ) -> dict[str, Any]:
        self.store._require_writable()
        with self._lifecycle_lock(case_id) as claimed:
            if not claimed:
                return {"outcome": "in_progress"}
            return self._start_case_locked(case_id=case_id, customer_id=customer_id, order_id=order_id,
                                           preferences=preferences, max_steps=max_steps)

    def _start_case_locked(self, *, case_id: str, customer_id: str, order_id: str,
                           preferences: dict[str, Any] | None, max_steps: int) -> dict[str, Any]:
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
        with self._lifecycle_lock(case_id) as claimed:
            if not claimed:
                return {"outcome": "in_progress"}
            return self._resume_case_locked(case_id=case_id, simulate_post_commit_crash=simulate_post_commit_crash)

    def _resume_case_locked(self, *, case_id: str, simulate_post_commit_crash: bool) -> dict[str, Any]:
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
