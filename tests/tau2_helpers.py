"""Real tau2 retail tasks and database for the gate tests. Needs the `tau2` extra and the pinned data."""

from __future__ import annotations

from typing import Any

from loguru import logger

from tau2.data_model.message import ToolCall
from tau2.domains.retail.environment import get_tasks

from exchange_replay.tau2_gate.bridge import GateBridge
from exchange_replay.tau2_gate.environment import GatedRetailEnvironment, make_gated_environment
from exchange_replay.tau2_gate.store import GateStore

logger.remove()


def reference_writes(kind: str) -> list[tuple[str, dict[str, Any]]]:
    """Every reference write of this kind in the 40 test tasks, with its task id, in task order."""
    found = []
    for task in get_tasks("test"):
        for action in task.evaluation_criteria.actions or []:
            if action.name == kind:
                found.append((str(task.id), dict(action.arguments)))
    return found


def fresh_gate() -> tuple[GatedRetailEnvironment, GateBridge, GateStore]:
    store = GateStore()
    env = make_gated_environment()
    bridge = GateBridge(env.tools, store, "conv")
    env.attach(bridge)
    return env, bridge, store


def verify_customer(env: GatedRetailEnvironment, user_id: str) -> None:
    """The real lookup call tau2 policy requires first, so the gate learns who the customer is."""
    email = env.tools.db.users[user_id].email
    env.get_response(ToolCall(id="auth", name="find_user_id_by_email", arguments={"email": email}))


def owner_of(env: GatedRetailEnvironment, kind: str, args: dict[str, Any]) -> str:
    return args["user_id"] if kind == "modify_user_address" else env.tools.db.orders[args["order_id"]].user_id


def approve(env: GatedRetailEnvironment, bridge: GateBridge, kind: str, args: dict[str, Any]) -> str | None:
    """Drive one write through proposal, shown terms, the customer's yes and the supervisor check."""
    verify_customer(env, owner_of(env, kind, args))
    result = bridge.propose(kind, args)
    if result.proposal is None:
        return None
    bridge.record_agent_text("Here are the details.\n\n" + bridge.terms_block())
    bridge.on_customer_reply("Yes, please go ahead.")
    return result.proposal["proposal_id"]


def issued_call(bridge: GateBridge, kind: str, args: dict[str, Any], call_id: str = "c1") -> ToolCall:
    """The call the agent emits for the approved proposal. The engine issues it; a model's own call never is."""
    approved = bridge.next_approved()
    assert approved is not None and approved["action_kind"] == kind
    bridge.register_commit_call(call_id, approved["proposal_id"])
    return ToolCall(id=call_id, name=kind, arguments=args)


def usable_reference_write(kind: str) -> tuple[str, dict[str, Any]]:
    """The first reference write of this kind that tau2's own tool accepts on the untouched database."""
    for task_id, args in reference_writes(kind):
        env, bridge, _ = fresh_gate()
        verify_customer(env, owner_of(env, kind, args))
        if bridge.propose(kind, args).proposal is not None:
            return task_id, args
    raise AssertionError(f"no usable reference write for {kind}")


def two_independent_writes() -> list[tuple[str, dict[str, Any]]]:
    """Two reference writes by one customer on different orders that tau2's tools both accept on the untouched database."""
    seen: dict[str, tuple[str, dict[str, Any]]] = {}
    for kind in ("cancel_pending_order", "modify_pending_order_address", "modify_pending_order_payment"):
        for _, args in reference_writes(kind):
            env, bridge, _ = fresh_gate()
            owner = owner_of(env, kind, args)
            verify_customer(env, owner)
            if bridge.propose(kind, args).proposal is None:
                continue
            if owner in seen and seen[owner][1]["order_id"] != args["order_id"]:
                return [seen[owner], (kind, args)]
            seen.setdefault(owner, (kind, args))
    raise AssertionError("no customer with two independent reference writes")
