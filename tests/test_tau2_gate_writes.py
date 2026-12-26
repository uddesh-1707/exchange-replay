"""Every tau2 retail write reaches the tau2 database only through the gate, and a changed state blocks the commit.

Intent source: the ask to put each of the 7 tau2 retail write tools behind proposal, customer yes, supervisor approval
and a revalidated single commit, with a per-action stale-state test that blocks the commit.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402
from tau2.data_model.tasks import EnvFunctionCall  # noqa: E402
from tau2.domains.retail.data_model import GiftCard  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402
from tests.tau2_helpers import (  # noqa: E402
    approve,
    fresh_gate,
    issued_call,
    owner_of,
    reference_writes,
    two_independent_writes,
    usable_reference_write,
    verify_customer,
)

from exchange_replay.tau2_gate.actions import WRITE_TOOLS  # noqa: E402
from exchange_replay.tau2_gate.agent import GatedRetailAgent  # noqa: E402
from exchange_replay.tau2_gate.bridge import bridge_for_tools  # noqa: E402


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

    response = env.get_response(issued_call(bridge, kind, args))
    assert not response.error

    reference = get_environment()
    reference.make_tool_call(kind, **args)
    assert env.get_db_hash() == reference.get_db_hash()
    assert store.get_proposal(proposal_id)["status"] == "committed"

    again = env.get_response(_call(kind, args, "c2"))
    assert again.error and again.execution_status == "rejected"
    assert env.get_db_hash() == reference.get_db_hash()
    assert bridge.stats.commits == 1 and bridge.stats.commits_without_confirm == 0


def test_a_commit_for_a_proposal_no_reply_confirmed_is_counted_as_skipping_consent():
    """Intent: the multi-model report states how many writes skipped consent, so the gate must count a write whose
    proposal was approved in the store without the bridge having read the customer's yes."""
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, owner_of(env, kind, args))
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    store.mark_terms_shown([proposal_id], store.get_proposal(proposal_id)["terms_text"])
    store.record_customer_decision(proposal_id, confirm=True, evidence="not read by the bridge")
    store.record_supervisor_decision(proposal_id, approve=True, actor_id="auto", reason="ok")

    response = env.get_response(issued_call(bridge, kind, args))

    assert not response.error
    assert bridge.stats.commits == 1 and bridge.stats.commits_without_confirm == 1


@pytest.mark.parametrize("kind", WRITE_TOOLS)
def test_state_change_after_approval_blocks_the_commit_and_needs_a_fresh_proposal(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    CHANGES[kind](env, args)
    hash_after_change = env.get_db_hash()

    response = env.get_response(issued_call(bridge, kind, args))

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

    response = env.get_response(issued_call(bridge, kind, args))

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


def test_unverified_customer_gets_no_proposal_and_no_terms():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()

    result = bridge.propose(kind, args)

    assert result.proposal is None and "must be verified" in result.error
    assert store.list_proposals("conv") == [] and bridge.terms_block() == ""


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


def test_write_inventory_matches_the_pinned_tau2_tool_metadata():
    # Intent: "each of the 7 tau2 retail write tools". The expected set is tau2's own WRITE tool type, not our list.
    from tau2.domains.retail.tools import RetailTools
    from tau2.environment.toolkit import ToolType

    toolkit = RetailTools(get_environment().tools.db)
    assert {name for name in toolkit.tools if toolkit.tool_type(name) == ToolType.WRITE} == set(WRITE_TOOLS)


def test_a_yes_answers_only_the_proposal_whose_terms_it_was_given():
    # Intent: the customer's yes is for the exact terms shown; a second queued write needs its own yes.
    first, second = two_independent_writes()
    env, bridge, store = fresh_gate()
    verify_customer(env, owner_of(env, *first))
    id_one = bridge.propose(*first).proposal["proposal_id"]
    id_two = bridge.propose(*second).proposal["proposal_id"]

    assert bridge.terms_block().startswith(f"[{id_one}]") and id_two not in bridge.terms_block()
    bridge.record_agent_text(bridge.terms_block())
    bridge.on_customer_reply("Yes, please go ahead.")

    assert [store.get_proposal(i)["status"] for i in (id_one, id_two)] == ["approved", "proposed"]
    env.get_response(issued_call(bridge, *first))
    assert bridge.terms_block().startswith(f"[{id_two}]")  # now the second one is put to the customer


def test_a_model_call_for_an_approved_write_is_refused_because_the_engine_did_not_issue_it():
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    before = env.get_db_hash()

    refused = env.get_response(_call(kind, args, "model_made"))

    assert refused.error and refused.execution_status == "rejected" and env.get_db_hash() == before
    assert store.get_proposal(proposal_id)["status"] == "approved"
    # Every inherited public route to the toolkit is closed to writes, with or without an approved proposal.
    with pytest.raises(PermissionError):
        env.make_tool_call(kind, **args)
    with pytest.raises(PermissionError):
        env.use_tool(kind, **args)
    with pytest.raises(PermissionError):
        env.run_env_function_call(EnvFunctionCall(env_type="assistant", func_name=kind, arguments=args))
    assert env.get_db_hash() == before


def test_a_call_issued_for_one_proposal_cannot_commit_another_or_commit_twice():
    first, second = two_independent_writes()
    env, bridge, store = fresh_gate()
    verify_customer(env, owner_of(env, *first))
    ids = []
    for kind, args in (first, second):
        ids.append(bridge.propose(kind, args).proposal["proposal_id"])
        bridge.record_agent_text(bridge.terms_block())
        bridge.on_customer_reply("Yes")
    assert [store.get_proposal(i)["status"] for i in ids] == ["approved", "approved"]
    bridge.register_commit_call("issued_for_first", ids[0])
    before = env.get_db_hash()

    wrong = env.get_response(ToolCall(id="issued_for_first", name=second[0], arguments=second[1]))

    assert wrong.error and env.get_db_hash() == before
    right = env.get_response(ToolCall(id="issued_for_first", name=first[0], arguments=first[1]))
    assert not right.error
    reused = env.get_response(ToolCall(id="issued_for_first", name=first[0], arguments=first[1]))
    assert reused.error and store.get_proposal(ids[1])["status"] == "approved"


def test_another_customers_order_is_refused_before_any_terms_exist():
    kind, args = two_independent_writes()[0]
    env, bridge, store = fresh_gate()
    verify_customer(env, next(u for u in env.tools.db.users if u != owner_of(env, kind, args)))

    result = bridge.propose(kind, args)

    assert result.proposal is None and "different account" in result.error
    assert store.list_proposals("conv") == [] and bridge.terms_block() == ""


def test_a_second_lookup_does_not_change_who_the_customer_is():
    env, bridge, _ = fresh_gate()
    owner = owner_of(env, *two_independent_writes()[0])
    verify_customer(env, owner)
    verify_customer(env, next(u for u in env.tools.db.users if u != owner))

    assert bridge.authenticated_user == owner


def test_payment_change_terms_state_the_charge_and_the_refund_tau2_records():
    kind = "modify_pending_order_payment"
    _, args = usable_reference_write(kind)
    env, bridge, _ = fresh_gate()
    order = env.tools.db.orders[args["order_id"]]
    amount, old_method = order.payment_history[0].amount, order.payment_history[0].payment_method_id
    verify_customer(env, order.user_id)

    terms = bridge.propose(kind, args).proposal["terms_text"]

    assert f"payment of ${amount:,.2f} on {args['payment_method_id']}" in terms
    assert f"refund of ${amount:,.2f} to {old_method}" in terms


def test_item_change_terms_describe_the_lines_tau2_will_actually_record():
    # The pinned tool copies the last new variant's price and options onto every changed line, so the terms must say
    # what the order will hold afterwards. The expected lines come from running tau2's own tool on a reference copy.
    kind = "modify_pending_order_items"
    checked = 0
    for _, args in reference_writes(kind):
        env, bridge, _ = fresh_gate()
        verify_customer(env, owner_of(env, kind, args))
        proposal = bridge.propose(kind, args).proposal
        if proposal is None or len(args["item_ids"]) < 2:
            continue
        reference = get_environment()
        reference.make_tool_call(kind, **args)
        for item in reference.tools.db.orders[args["order_id"]].items:
            if item.item_id in args["new_item_ids"]:
                opts = ", ".join(f"{k} {v}" for k, v in item.options.items())
                assert f"item {item.item_id} as {item.name} ({opts}, ${item.price:,.2f})" in proposal["terms_text"]
                checked += 1
    assert checked >= 2


@pytest.mark.parametrize("kind", ["exchange_delivered_order_items", "modify_pending_order_items"])
def test_a_changed_variant_option_after_approval_blocks_the_commit(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    proposal_id = approve(env, bridge, kind, args)
    for variant in _variants(env, args):
        variant.options = {**variant.options, "color": "changed"}
    before = env.get_db_hash()

    response = env.get_response(issued_call(bridge, kind, args))

    assert response.error and env.get_db_hash() == before
    assert store.get_proposal(proposal_id)["status"] == "blocked"


@pytest.mark.parametrize("kind", ["modify_pending_order_address", "modify_pending_order_payment"])
def test_an_edit_to_an_order_whose_items_were_already_modified_is_refused_before_the_customer_is_asked(kind):
    # Intent source: the ask that the item-change-first trap no longer reaches a policy rejection after the customer's
    # yes. The pinned tool accepts this order, so only the gate's own check stops it.
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    env.tools.db.orders[args["order_id"]].status = "pending (item modified)"
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)

    result = bridge.propose(kind, args)

    assert result.proposal is None and "exactly 'pending'" in result.error
    assert store.list_proposals("conv") == [] and bridge.terms_block() == ""
    assert bridge.stats.invalid_proposals == 1 and bridge.stats.invalid_actions == []


@pytest.mark.parametrize("kind", ["modify_pending_order_address", "modify_pending_order_payment"])
def test_supervisor_rejects_an_edit_when_the_items_were_modified_after_it_was_proposed(kind):
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    proposal = bridge.propose(kind, args).proposal
    bridge.record_agent_text(bridge.terms_block())
    env.tools.db.orders[args["order_id"]].status = "pending (item modified)"

    notes = bridge.on_customer_reply("Yes")

    assert store.get_proposal(proposal["proposal_id"])["status"] == "rejected"
    assert "exactly 'pending'" in notes[0]


def _task_write(task_id, kind, order_id):
    return next(a for t, a in reference_writes(kind) if t == task_id and a.get("order_id") == order_id)


# tau2 retail test task 42: three address changes (two orders and the account), then an item change on one of those
# orders. The reply below opens as the customer's reply in trial 1 of the gated rerun of the 40-task split did, which
# the gate read as unclear; that trial's recap was not kept, so the recap here repeats the shown message.
TASK_42_ORDER = "#W9583042"
TASK_42_PROSE = ("I will update the shipping address on orders #W9583042 and #W4082615, and the default address on your "
                 "account, to 445 Maple Drive, Suite 394, Fort Worth, TX, USA, 76165. Here is the first change.")
TASK_42_ADDRESS = "445 Maple Drive, Suite 394, Fort Worth, TX, USA, 76165"


def _task_42_reply(new_address):
    return ("Yes, I confirm all three proposals:\n\n"
            f"1. **Address update - Order #W9583042**: {new_address}\n"
            f"2. **Address update - Order #W4082615**: {new_address}\n"
            f"3. **Default address on account**: {new_address}")


@pytest.mark.parametrize("reply, status", [
    (_task_42_reply(TASK_42_ADDRESS), "approved"),
    ("Yes, I confirm all three proposals", "approved"),
    ("Yes.\nThat's correct, please go ahead.", "approved"),
    (_task_42_reply("445 Maple Drive, Suite 395, Fort Worth, TX, USA, 76165"), "terms_shown"),
    (_task_42_reply(TASK_42_ADDRESS) + "\nAlso cancel order #W4082615.", "terms_shown"),
    (_task_42_reply(TASK_42_ADDRESS) + "\nIs that right?", "terms_shown"),
])
def test_a_yes_to_all_proposals_confirms_the_shown_one_when_any_recap_only_repeats_the_shown_message(reply, status):
    # Intent source: the ask that a reply such as "Yes, I confirm all three proposals" confirms each shown proposal.
    kind = "modify_pending_order_address"
    args = _task_write("42", kind, TASK_42_ORDER)
    env, bridge, store = fresh_gate()
    verify_customer(env, owner_of(env, kind, args))
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    bridge.record_agent_text(TASK_42_PROSE + "\n\n" + bridge.terms_block())

    bridge.on_customer_reply(reply)

    assert store.get_proposal(proposal_id)["status"] == status


def test_an_item_change_waits_behind_an_address_change_on_its_order_and_both_commit():
    # Intent source: the ask that the order trap no longer reaches a policy rejection: when the model proposes the item
    # change first, the address change on the same order is shown and committed first, and the item change is proposed
    # again from the new state so its own commit is not blocked.
    order_id = "#W4082615"
    items = _task_write("42", "modify_pending_order_items", order_id)
    address = _task_write("42", "modify_pending_order_address", order_id)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[order_id].user_id)
    first_items = bridge.propose("modify_pending_order_items", items).proposal["proposal_id"]
    address_id = bridge.propose("modify_pending_order_address", address).proposal["proposal_id"]

    assert [p["proposal_id"] for p in bridge.open_for_terms()] == [address_id]
    bridge.record_agent_text(bridge.terms_block())
    bridge.on_customer_reply("Yes, please go ahead.")
    assert not env.get_response(issued_call(bridge, "modify_pending_order_address", address, "c1")).error

    assert store.get_proposal(first_items)["status"] == "superseded"
    bridge.record_agent_text(bridge.terms_block())
    bridge.on_customer_reply("Yes, please go ahead.")
    assert not env.get_response(issued_call(bridge, "modify_pending_order_items", items, "c2")).error

    order = env.tools.db.orders[order_id]
    assert (order.address.address1, order.address.address2, order.status) == (
        "445 Maple Drive", "Suite 394", "pending (item modified)")
    assert [p["status"] for p in store.list_proposals("conv")] == ["superseded", "committed", "committed"]
    assert bridge.stats.proposals == 2


def test_item_change_terms_and_the_held_note_say_the_order_locks():
    # Intent source: the ask that the order trap no longer reaches a policy rejection; the pinned policy says an item
    # change leaves the order unable to be modified or cancelled.
    order_id = "#W4082615"
    items = _task_write("42", "modify_pending_order_items", order_id)
    env, bridge, _ = fresh_gate()
    verify_customer(env, env.tools.db.orders[order_id].user_id)
    sent = []
    script = _Script("modify_pending_order_items", items)

    def model(**kw):
        sent.append(list(kw["messages"]))
        return script()

    agent = GatedRetailAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="scripted", bridge=bridge,
                             generate_fn=model)
    reply, _ = agent.generate_next_message(UserMessage(role="user", content="Change the jigsaw."), agent.get_init_state())

    held = [m for m in sent[1] if m.role == "tool"][-1].content
    assert "address or payment method changed, propose that change now" in held
    assert "cannot be changed or cancelled, including its address and payment method" in reply.content


def test_supervisor_rejects_an_exchange_to_the_same_item_option():
    kind = "exchange_delivered_order_items"
    for _, args in reference_writes(kind):
        same = {**args, "new_item_ids": [args["item_ids"][0], *args["new_item_ids"][1:]]}
        env, bridge, store = fresh_gate()
        verify_customer(env, owner_of(env, kind, same))
        proposal = bridge.propose(kind, same).proposal
        if proposal is None:  # the pinned tool only accepts the unchanged option when that variant is in stock
            continue
        bridge.record_agent_text(bridge.terms_block())

        notes = bridge.on_customer_reply("Yes")

        assert store.get_proposal(proposal["proposal_id"])["status"] == "rejected"
        assert "different item option" in notes[0]
        return
    pytest.fail("no reference exchange whose unchanged option the pinned tool accepts")


def test_the_agent_is_built_by_tau2_from_its_registered_name_and_finds_its_environments_bridge():
    from tau2.runner.build import build_agent

    from exchange_replay.tau2_gate.agent import AGENT_NAME, register

    register()
    env, bridge, _ = fresh_gate()

    agent = build_agent(AGENT_NAME, env, llm="scripted")

    assert isinstance(agent, GatedRetailAgent) and agent.bridge is bridge
    with pytest.raises(ValueError):
        build_agent(AGENT_NAME, get_environment(), llm="scripted")  # tau2's own environment has no gate


def test_cancel_terms_list_every_refund_tau2_records_including_one_from_an_earlier_payment_change():
    # The pinned cancel tool refunds every payment-history row, so after a payment change it refunds three rows. Expected
    # rows come from tau2's own cancel run on a reference copy in the same state.
    _, change = usable_reference_write("modify_pending_order_payment")
    env, bridge, _ = fresh_gate()
    reference = get_environment()
    for target in (env.tools, reference.tools):
        target.modify_pending_order_payment(**change)
    cancel = {"order_id": change["order_id"], "reason": "no longer needed"}
    seen = len(reference.tools.db.orders[change["order_id"]].payment_history)
    reference.tools.cancel_pending_order(**cancel)
    refunds = reference.tools.db.orders[change["order_id"]].payment_history[seen:]
    verify_customer(env, env.tools.db.orders[change["order_id"]].user_id)

    terms = bridge.propose("cancel_pending_order", cancel).proposal["terms_text"]

    assert len(refunds) == 3 and terms.count("refund of") == 3
    assert all(f"refund of ${r.amount:,.2f} to {r.payment_method_id}" in terms for r in refunds)


def test_a_finished_session_is_not_kept_alive_by_the_agent_registry():
    import gc
    import weakref

    def session():
        env, bridge, _ = fresh_gate()
        tools = env.get_tools()
        assert bridge_for_tools(tools) is bridge
        return weakref.ref(bridge)

    ref = session()
    gc.collect()
    assert ref() is None


def test_an_unclear_reply_tells_the_agent_to_ask_for_a_plain_yes_and_the_log_keeps_each_reading():
    # Intent source: the ask that an unclear yes makes the gate note tell the agent to ask for a plain yes to the same
    # terms, and that the transcript options show the reply each verdict read.
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, store = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    bridge.record_agent_text(bridge.terms_block())

    notes = bridge.on_customer_reply("Yes, but refund it to my PayPal instead.")

    assert len(notes) == 1 and "plain yes to the same terms" in notes[0]
    assert store.get_proposal(proposal_id)["status"] == "terms_shown"
    bridge.record_agent_text(bridge.terms_block())
    bridge.on_customer_reply("Yes, please go ahead.")
    assert store.get_proposal(proposal_id)["status"] == "approved"
    assert [(e["reply"], e["verdict"], e["proposals"]) for e in bridge.reply_log] == [
        ("Yes, but refund it to my PayPal instead.", "unclear", [proposal_id]),
        ("Yes, please go ahead.", "confirm", [proposal_id])]
    assert bridge.reply_log[0]["notes"] == notes


def test_the_model_is_told_the_write_order_and_gets_the_plain_yes_note_after_an_unclear_reply():
    # Intent source: the ask that the gate instruction puts an address or payment change before an item change on one
    # pending order, and that an unclear yes tells the agent to ask for a plain yes to the same terms. A stand-in model
    # records exactly what the model would be sent; whether a real model follows it is not tested here.
    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, _ = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    bridge.propose(kind, args)
    sent = []

    def model(messages, **_):
        sent.append(messages)
        return AssistantMessage(role="assistant", content="Understood.")

    agent = GatedRetailAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="scripted", bridge=bridge,
                             generate_fn=lambda **kw: model(kw["messages"]))
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage(role="user", content="Please cancel my order."), state)
    agent.generate_next_message(UserMessage(role="user", content="Yes, but refund me faster."), state)

    system = sent[0][0].content
    assert system.index("make the address or payment change first") < system.index("item change locks the order")
    assert "ask the customer in your next message for a plain yes to the same terms" in system
    last_user = [m for m in sent[1] if m.role == "user"][-1].content
    assert last_user.startswith("Yes, but refund me faster.\n\n[Approval gate] ")
    assert "Ask the customer for a plain yes to the same terms" in last_user
