"""One conversation's path from a proposed tau2 write to a revalidated single commit."""

from __future__ import annotations

import json
import threading
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any

from exchange_replay.tau2_gate.actions import RetailAdapter, args_key, is_write, target_of
from exchange_replay.tau2_gate.policy import PENDING_ONLY_KINDS, AutoPolicySupervisor, read_customer_reply
from exchange_replay.tau2_gate.store import CommitDecision, GateStore, canonical_hash

AUTH_TOOLS = ("find_user_id_by_email", "find_user_id_by_name_zip")
ADDRESS_OR_PAYMENT_KINDS = ("modify_pending_order_address", "modify_pending_order_payment")
# tau2's agent builder hands a factory the tools but not the environment, so the bridge is found from the toolkit.
# Keyed by toolkit id with weak values: a bridge holds its toolkit, so the id cannot be reused while the entry lives,
# and a finished session's database and store are freed instead of kept by this table.
_BRIDGES: weakref.WeakValueDictionary[int, GateBridge] = weakref.WeakValueDictionary()


def bridge_for_tools(tools: list[Any]) -> GateBridge | None:
    """The bridge of the toolkit that these tau2 tool objects are bound to."""
    for tool in tools:
        toolkit = getattr(getattr(tool, "_func", None), "__self__", None)
        bridge = _BRIDGES.get(id(toolkit)) if toolkit is not None else None
        if bridge is not None:
            return bridge
    return None


@dataclass
class ProposeResult:
    proposal: dict[str, Any] | None
    error: str | None = None
    tool_refused: bool = False


@dataclass
class GateStats:
    proposals: int = 0
    customer_confirms: int = 0
    supervisor_rejects: int = 0
    commits: int = 0
    blocks: int = 0
    refused_unapproved: int = 0
    # Writes the shop executed for a proposal this bridge never saw the customer confirm; the gate's invariant is 0.
    commits_without_confirm: int = 0
    invalid_proposals: int = 0
    invalid_actions: list[str] = field(default_factory=list)
    commits_by_kind: dict[str, int] = field(default_factory=dict)
    blocks_by_kind: dict[str, int] = field(default_factory=dict)


class GateBridge:
    """Holds the gate state of one tau2 conversation next to its live `RetailTools` toolkit."""

    def __init__(self, tools: Any, store: GateStore, conversation_id: str, supervisor: AutoPolicySupervisor | None = None) -> None:
        self.adapter = RetailAdapter(tools)
        self.store = store
        self.conversation_id = conversation_id
        self.supervisor = supervisor or AutoPolicySupervisor()
        self.authenticated_user: str | None = None
        self.stats = GateStats()
        # Revalidation and the write must not interleave with another commit on the same toolkit.
        self.lock = threading.RLock()
        self._last_shown: list[str] = []
        self._last_shown_text = ""
        # call id -> proposal id for the calls this engine issued; a commit also needs its proposal to still be approved, which one commit consumes.
        self._commit_calls: dict[str, str] = {}
        _BRIDGES[id(tools)] = self
        self._committed: list[tuple[str, str]] = []
        self._confirmed: set[str] = set()
        # One entry per customer reply the gate read against shown terms: the reply, the verdict it got and the notes.
        self.reply_log: list[dict[str, Any]] = []
        store.open_conversation(conversation_id)

    def observe_result(self, call_name: str, content: str, error: bool) -> None:
        """Remember who the customer was verified as, from the real lookup result. A conversation has one customer:
        a later lookup that finds another account does not replace the first."""
        if call_name in AUTH_TOOLS and not error and self.authenticated_user is None:
            try:
                value = json.loads(content)
            except json.JSONDecodeError:
                value = content
            if isinstance(value, str) and value and not value.startswith("Error"):
                self.authenticated_user = value

    def propose(self, kind: str, args: dict[str, Any], *, refresh: bool = False) -> ProposeResult:
        """Record a proposal for a model's write call. `refresh` re-proposes a waiting proposal from new state; it is the
        gate's own step, so it is left out of the counts of model proposals."""
        result = self._propose(kind, args)
        if not refresh:
            if result.proposal is None:
                self.stats.invalid_proposals += 1
                if result.tool_refused:
                    self.stats.invalid_actions.append(f"{kind} {target_of(kind, args)}")
            else:
                self.stats.proposals += 1
        return result

    def _propose(self, kind: str, args: dict[str, Any]) -> ProposeResult:
        if not is_write(kind):
            raise ValueError(f"{kind} is not a gated write tool")
        with self.lock:
            refusal = self._unverified_target(kind, args)
            if refusal:
                return ProposeResult(None, f"Error: {refusal}")
            try:
                snapshot = self.adapter.snapshot(kind, args)
            except Exception as exc:  # malformed model arguments, e.g. a missing key
                return ProposeResult(None, f"Error: invalid arguments for {kind}: {exc}")
            outcome = snapshot["outcome"]
            if not outcome["ok"]:
                return ProposeResult(None, f"Error: {outcome['error']}", tool_refused=True)
            locked = self._locked_order(kind, args)
            if locked:
                return ProposeResult(None, f"Error: {locked}")
            terms = self.adapter.terms_text(kind, args, outcome["result"])
            proposal = self.store.create_proposal(conversation_id=self.conversation_id, action_kind=kind,
                                                  target=target_of(kind, args), arguments=args, terms_text=terms,
                                                  snapshot=snapshot)
            return ProposeResult(proposal)

    def _locked_order(self, kind: str, args: dict[str, Any]) -> str | None:
        """The pinned tools accept 'pending (item modified)', but the policy check would reject the write after the
        customer's yes; refusing it here keeps the customer from being asked to approve a change that cannot happen."""
        if kind not in PENDING_ONLY_KINDS:
            return None
        order = self.adapter.db.orders.get(args["order_id"])
        if order is None or order.status == "pending":
            return None
        return (f"Order {order.order_id} has status '{order.status}'. Policy allows a cancel, address, payment or item "
                "change only on an order whose status is exactly 'pending', so this order cannot be changed or "
                "cancelled any more. Tell the customer.")

    def _unverified_target(self, kind: str, args: dict[str, Any]) -> str | None:
        """Checked before any terms are built, so another account's details never reach the customer."""
        if self.authenticated_user is None:
            return "The customer must be verified (find_user_id_by_email or find_user_id_by_name_zip) first."
        try:
            db = self.adapter.db
            if kind == "modify_user_address":
                owner = args["user_id"]
            else:
                order = db.orders.get(args["order_id"])
                owner = order.user_id if order is not None else self.authenticated_user
        except (KeyError, TypeError):
            return None  # malformed arguments are reported by the snapshot step
        if owner != self.authenticated_user:
            return "That belongs to a different account than the verified customer."
        return None

    def unshown(self) -> list[dict[str, Any]]:
        return self.store.list_proposals(self.conversation_id, ("proposed",))

    def open_for_terms(self) -> list[dict[str, Any]]:
        """The one proposal whose terms the next agent message must carry. Others stay queued, so a plain yes can only
        answer the terms it was given. An item change waits behind an address or payment change on the same order,
        because the item change locks the order and the policy check would then reject the other change."""
        open_ = self.store.list_proposals(self.conversation_id, ("proposed", "terms_shown"))
        unlocking = {p["target"] for p in open_ if p["action_kind"] in ADDRESS_OR_PAYMENT_KINDS}
        ready = [p for p in open_ if not (p["action_kind"] == "modify_pending_order_items" and p["target"] in unlocking)]
        return ready[:1]

    def terms_block(self) -> str:
        return "\n".join(f"[{p['proposal_id']}] {p['terms_text']}" for p in self.open_for_terms())

    def record_agent_text(self, text: str) -> None:
        """Called with the exact message sent to the customer, after the stored terms were appended to it."""
        proposals = self.open_for_terms()
        shown = [p["proposal_id"] for p in proposals if p["terms_text"] in text]
        self.store.mark_terms_shown(shown, text)
        self._last_shown = shown
        self._last_shown_text = text

    def on_customer_reply(self, text: str) -> list[str]:
        """Apply the customer's reply to the proposals the last agent message showed. Returns notes for the agent."""
        notes: list[str] = []
        shown, self._last_shown = self._last_shown, []
        if not shown:
            return notes
        entry: dict[str, Any] = {"reply": text, "verdict": None, "proposals": list(shown), "notes": notes}
        self.reply_log.append(entry)
        for proposal_id in shown:
            with self.lock:
                proposal = self.store.get_proposal(proposal_id)
                if proposal["status"] != "terms_shown":
                    continue
                verdict = read_customer_reply(text, proposal["action_kind"], self._last_shown_text)
                entry["verdict"] = verdict
                if verdict == "unclear":
                    self._last_shown.append(proposal_id)
                    notes.append(f"The reply did not clearly confirm {proposal_id}; the gate recorded no yes. "
                                 "Its terms stay open. Ask the customer for a plain yes to the same terms, "
                                 "without adding or changing anything.")
                    continue
                self.store.record_customer_decision(proposal_id, confirm=verdict == "confirm", evidence=text)
                if verdict == "decline":
                    notes.append(f"The customer declined {proposal_id}; it will not run.")
                    continue
                self.stats.customer_confirms += 1
                self._confirmed.add(proposal_id)
                args = json.loads(proposal["args_json"])
                result = self.supervisor.check(kind=proposal["action_kind"], args=args, adapter=self.adapter,
                                               authenticated_user=self.authenticated_user, committed=self._committed)
                self.store.record_supervisor_decision(proposal_id, approve=result.approve,
                                                      actor_id=self.supervisor.actor_id, reason=result.reason)
                if not result.approve:
                    self.stats.supervisor_rejects += 1
                    notes.append(f"The supervisor check rejected {proposal_id}: {result.reason}.")
        return notes

    def next_approved(self) -> dict[str, Any] | None:
        approved = self.store.list_proposals(self.conversation_id, ("approved",))
        return approved[0] if approved else None

    def register_commit_call(self, call_id: str, proposal_id: str) -> None:
        self._commit_calls[call_id] = proposal_id

    def commit_failure_note(self, call_id: str, content: str) -> str:
        proposal_id = self._commit_calls.get(call_id, "the proposal")
        return f"The write for {proposal_id} did not run: {content}. A fresh proposal and fresh approvals are required."

    def authorize(self, call_id: str, kind: str, args: dict[str, Any]) -> CommitDecision | None:
        """Revalidate and consume the approvals for the approved proposal that matches this exact call.
        Returns None, and records an audit event, when no approved proposal matches: the write is refused."""
        with self.lock:
            wanted = args_key(kind, args)
            issued = self._commit_calls.get(call_id)
            match = next((p for p in self.store.list_proposals(self.conversation_id, ("approved",))
                          if p["proposal_id"] == issued
                          and args_key(p["action_kind"], json.loads(p["args_json"])) == wanted), None)
            if match is None:
                self.stats.refused_unapproved += 1
                self.store.audit_refusal(self.conversation_id, kind, args)
                return None
            current = self.adapter.snapshot(kind, args)
            decision = self.store.begin_commit(match["proposal_id"], current_snapshot=current,
                                               idempotency_key=f"{self.conversation_id}:{call_id}")
            if decision.ticket is None:
                self.stats.blocks += 1
                self.stats.blocks_by_kind[kind] = self.stats.blocks_by_kind.get(kind, 0) + 1
            return decision

    def finish(self, decision: CommitDecision, *, content: str, error: bool) -> None:
        ticket = decision.ticket
        assert ticket is not None
        if error:
            self.store.fail_commit(ticket, error=content)
            self.stats.blocks += 1
            self.stats.blocks_by_kind[ticket.action_kind] = self.stats.blocks_by_kind.get(ticket.action_kind, 0) + 1
            return
        self.store.complete_commit(ticket, result_hash=canonical_hash(content))
        self.stats.commits += 1
        if ticket.proposal_id not in self._confirmed:
            self.stats.commits_without_confirm += 1
        self.stats.commits_by_kind[ticket.action_kind] = self.stats.commits_by_kind.get(ticket.action_kind, 0) + 1
        self._committed.append((ticket.action_kind, str(ticket.arguments.get("order_id", ticket.arguments.get("user_id")))))
        self._refresh_open_on(target_of(ticket.action_kind, ticket.arguments))

    def _refresh_open_on(self, target: str) -> None:
        """A commit changes the target's state, so every proposal still waiting for a yes on that target would be
        blocked at its own commit. Each is proposed again from the new state before the customer is asked; one the
        tools or the policy now refuse stays as it was, and the policy check or the commit-time comparison stops it."""
        with self.lock:
            for waiting in self.store.list_proposals(self.conversation_id, ("proposed", "terms_shown")):
                if waiting["target"] == target:
                    self.propose(waiting["action_kind"], json.loads(waiting["args_json"]), refresh=True)

    @staticmethod
    def new_call_id() -> str:
        return f"gate_{uuid.uuid4().hex[:12]}"
