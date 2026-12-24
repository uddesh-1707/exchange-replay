"""Every tau2 retail write reaches the tau2 database only through the gate, and a changed state blocks the commit.

Intent source: the ask to put each of the 7 tau2 retail write tools behind proposal, customer yes, supervisor approval
and a revalidated single commit, with a per-action stale-state test that blocks the commit.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402
from tau2.domains.retail.data_model import GiftCard  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402

from exchange_replay.tau2_gate.actions import WRITE_TOOLS  # noqa: E402
from exchange_replay.tau2_gate.agent import GatedRetailAgent  # noqa: E402
from tests.tau2_helpers import approve, fresh_gate, reference_writes, usable_reference_write, verify_customer  # noqa: E402


def _call(kind, args, call_id="c1"):
    return ToolCall(id=call_id, name=kind, arguments=args)


def _variants(env, args):
    order = env.tools.db.orders[args["order_id"]]
    for old_id, new_id in zip(args["item_ids"], args["new_item_ids"]):
        old = next(i for i in order.items if i.item_id == old_id)
        yield env.tools.db.products[old.product_id].variants[new_id]


def _order_status_changes(env, args):
    env.tools.db.orders[args["order_id"]].status = "processed"


def _variant_out_of_stock(env, args):
    for variant in _variants(env, args):
        variant.available = False


def _variant_price_up(env, args):
    for variant in _variants(env, args):
        variant.price = round(variant.price + 5, 2)


def _order_address_changes(env, args):
    env.tools.db.orders[args["order_id"]].address.zip = "00000"


def _payment_method_removed(env, args):
    order = env.tools.db.orders[args["order_id"]]
    del env.tools.db.users[order.user_id].payment_methods[args["payment_method_id"]]


def _user_address_changes(env, args):
    env.tools.db.users[args["user_id"]].address.zip = "00000"


def _returned_item_leaves_order(env, args):
    order = env.tools.db.orders[args["order_id"]]
    order.items = [i for i in order.items if i.item_id != args["item_ids"][0]]


CHANGES = {
    "cancel_pending_order": _order_status_changes,
    "exchange_delivered_order_items": _variant_out_of_stock,
    "modify_pending_order_items": _variant_price_up,
    "modify_pending_order_address": _order_address_changes,
    "modify_pending_order_payment": _payment_method_removed,
    "modify_user_address": _user_address_changes,
    "return_delivered_order_items": _returned_item_leaves_order,
}


def test_every_write_tool_has_a_stale_state_case():
    assert set(CHANGES) == set(WRITE_TOOLS)


@pytest.mark.parametrize("kind", WRITE_TOOLS)
def test_approved_write_commits_once_and_matches_tau2_own_result(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    assert store.get_proposal(proposal_id)["status"] == "approved"

    response = env.get_response(_call(kind, args))
    assert not response.error

    reference = get_environment()
    reference.make_tool_call(kind, **args)
    assert env.get_db_hash() == reference.get_db_hash()
    assert store.get_proposal(proposal_id)["status"] == "committed"

    again = env.get_response(_call(kind, args, "c2"))
    assert again.error and again.execution_status == "rejected"
    assert env.get_db_hash() == reference.get_db_hash()
    assert bridge.stats.commits == 1


@pytest.mark.parametrize("kind", WRITE_TOOLS)
def test_state_change_after_approval_blocks_the_commit_and_needs_a_fresh_proposal(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    CHANGES[kind](env, args)
    hash_after_change = env.get_db_hash()

    response = env.get_response(_call(kind, args))

    assert response.error and response.execution_status == "rejected"
    assert env.get_db_hash() == hash_after_change
    assert store.get_proposal(proposal_id)["status"] == "blocked"
    blocked = [e for e in store.audit_events("conv") if e["event_type"] == "blocked"]
    assert json.loads(blocked[-1]["details_json"])["reason_code"] == "state_changed"
    assert bridge.next_approved() is None
    retry = bridge.propose(kind, args)
    assert retry.proposal is None or retry.proposal["proposal_id"] != proposal_id


def test_gift_card_balance_change_after_approval_blocks_the_commit():
    kind = "exchange_delivered_order_items"
    task_id, args = next(
        (t, a) for t, a in reference_writes(kind)
        if isinstance(get_environment().tools.db.users[get_environment().tools.db.orders[a["order_id"]].user_id]
                      .payment_methods.get(a["payment_method_id"]), GiftCard))
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    assert proposal_id is not None, f"task {task_id}"
    user = env.tools.db.users[env.tools.db.orders[args["order_id"]].user_id]
    user.payment_methods[args["payment_method_id"]].balance = 0.0
    hash_after_change = env.get_db_hash()

    response = env.get_response(_call(kind, args))

    assert response.error and env.get_db_hash() == hash_after_change
    assert store.get_proposal(proposal_id)["status"] == "blocked"


@pytest.mark.parametrize("kind", WRITE_TOOLS)
def test_write_without_an_approved_proposal_is_refused(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    before = env.get_db_hash()

    response = env.get_response(_call(kind, args))

    assert response.error and response.execution_status == "rejected"
    assert env.get_db_hash() == before
    assert [e["event_type"] for e in store.audit_events("conv")] == ["unapproved_write_refused"]


def test_customer_yes_before_the_terms_are_shown_does_not_count():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]

    bridge.on_customer_reply("Yes, please go ahead.")

    assert store.get_proposal(proposal_id)["status"] == "proposed"
    assert bridge.next_approved() is None


def test_reply_that_changes_the_request_is_not_a_yes_and_the_terms_are_asked_again():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    bridge.record_agent_text(bridge.terms_block())

    notes = bridge.on_customer_reply("Yes, but wait, I also want to change the reason.")

    assert store.get_proposal(proposal_id)["status"] == "terms_shown"
    assert notes and "recorded no yes" in notes[0]
    assert bridge.terms_block().startswith(f"[{proposal_id}]")


def test_unverified_customer_is_rejected_by_the_supervisor_check_and_nothing_runs():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    bridge.record_agent_text(bridge.terms_block())

    notes = bridge.on_customer_reply("Yes")

    assert store.get_proposal(proposal_id)["status"] == "rejected"
    assert "not verified" in notes[0]
    assert bridge.next_approved() is None


def test_write_the_tool_would_refuse_is_never_proposed():
    kind = "exchange_delivered_order_items"
    task_id, args = next((t, a) for t, a in reference_writes(kind) if t == "64")
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)

    result = bridge.propose(kind, args)

    assert result.proposal is None and "Non-delivered order cannot be exchanged" in result.error
    assert store.list_proposals("conv") == []


class _Script:
    """A model that calls one write tool, then writes text."""

    def __init__(self, kind, args):
        self.replies = [AssistantMessage(role="assistant", content=None, tool_calls=[_call(kind, args, "m1")], cost=0.0),
                        AssistantMessage(role="assistant", content="I have what I need.", cost=0.0),
                        AssistantMessage(role="assistant", content="Your order is updated.", cost=0.0)]

    def __call__(self, **_):
        return self.replies.pop(0)


def test_agent_holds_a_model_write_then_commits_only_after_the_customers_yes():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    agent = GatedRetailAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="scripted", bridge=bridge,
                             generate_fn=_Script(kind, args))
    state = agent.get_init_state()
    before = env.get_db_hash()

    first, state = agent.generate_next_message(UserMessage(role="user", content="Please cancel my order."), state)

    assert not first.is_tool_call()
    assert first.content.startswith("I have what I need.")
    assert bridge.terms_block() in first.content
    assert env.get_db_hash() == before

    commit, state = agent.generate_next_message(UserMessage(role="user", content="Yes, please proceed."), state)

    assert commit.is_tool_call() and commit.tool_calls[0].name == kind
    assert commit.tool_calls[0].arguments == args
    result = env.get_response(commit.tool_calls[0])
    assert not result.error and env.get_db_hash() != before
    final, _ = agent.generate_next_message(result, state)
    assert final.content == "Your order is updated."
    assert [p["status"] for p in store.list_proposals("conv")] == ["committed"]
    assert isinstance(result, ToolMessage)
