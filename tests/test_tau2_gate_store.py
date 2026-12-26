"""Store rules of the tau2 gate that need no tau2 install.

Intent source: the ask for proposal, customer yes after the terms are shown, supervisor approval and a revalidated
single commit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exchange_replay.domain.models import DomainGuardError
from exchange_replay.tau2_gate.policy import read_customer_reply
from exchange_replay.tau2_gate.store import GateStore

ARGS = {"order_id": "#W9348897", "reason": "no longer needed"}
SNAPSHOT = {"kind": "cancel_pending_order", "order": {"order_id": "#W9348897", "status": "pending"},
            "outcome": {"ok": True}}
TERMS = "Cancel order #W9348897 (status pending) because it was no longer needed. Reply yes to confirm."


def _proposal(store: GateStore, snapshot=SNAPSHOT) -> dict:
    store.open_conversation("c")
    return store.create_proposal(conversation_id="c", action_kind="cancel_pending_order", target=ARGS["order_id"],
                                 arguments=ARGS, terms_text=TERMS, snapshot=snapshot)


def _approved(store: GateStore) -> dict:
    p = _proposal(store)
    store.mark_terms_shown([p["proposal_id"]], "Hello. " + TERMS)
    store.record_customer_decision(p["proposal_id"], confirm=True, evidence="Yes please")
    return store.record_supervisor_decision(p["proposal_id"], approve=True, actor_id="policy_check", reason="ok")


def test_customer_yes_needs_the_terms_shown_first():
    store = GateStore()
    p = _proposal(store)
    with pytest.raises(DomainGuardError) as err:
        store.record_customer_decision(p["proposal_id"], confirm=True, evidence="yes")
    assert err.value.code == "terms_not_shown"


def test_message_without_the_exact_terms_does_not_mark_them_shown():
    store = GateStore()
    p = _proposal(store)
    with pytest.raises(DomainGuardError) as err:
        store.mark_terms_shown([p["proposal_id"]], "I will cancel your order.")
    assert err.value.code == "terms_not_shown"


def test_supervisor_cannot_approve_before_the_customer_confirms():
    store = GateStore()
    p = _proposal(store)
    store.mark_terms_shown([p["proposal_id"]], TERMS)
    with pytest.raises(DomainGuardError) as err:
        store.record_supervisor_decision(p["proposal_id"], approve=True, actor_id="policy_check", reason="ok")
    assert err.value.code == "missing_customer_confirmation"


def test_the_customers_reply_is_kept_as_evidence():
    store = GateStore()
    p = _approved(store)
    customer = next(d for d in store.decisions(p["proposal_id"]) if d["decision"] == "customer_confirm")
    assert customer["evidence"] == "Yes please"


def test_commit_with_unchanged_state_gives_one_ticket_then_one_receipt():
    store = GateStore()
    p = _approved(store)
    first = store.begin_commit(p["proposal_id"], current_snapshot=SNAPSHOT, idempotency_key="k1")
    assert first.ticket is not None and first.ticket.arguments == ARGS
    assert all(d["consumed"] == 1 for d in store.decisions(p["proposal_id"]))
    receipt = store.complete_commit(first.ticket, result_hash="h")

    second = store.begin_commit(p["proposal_id"], current_snapshot=SNAPSHOT, idempotency_key="k2")
    assert second.ticket is None and second.receipt_id == receipt


def test_commit_with_changed_state_is_blocked_for_good():
    store = GateStore()
    p = _approved(store)
    changed = {**SNAPSHOT, "order": {"order_id": "#W9348897", "status": "processed"}}
    decision = store.begin_commit(p["proposal_id"], current_snapshot=changed, idempotency_key="k1")
    assert decision.ticket is None and decision.reason_code == "state_changed"
    assert store.get_proposal(p["proposal_id"])["status"] == "blocked"
    retry = store.begin_commit(p["proposal_id"], current_snapshot=SNAPSHOT, idempotency_key="k2")
    assert retry.ticket is None


def test_same_terms_open_twice_is_one_proposal_and_a_newer_one_on_the_target_replaces_the_older():
    store = GateStore()
    first = _proposal(store)
    assert _proposal(store)["proposal_id"] == first["proposal_id"]
    newer = store.create_proposal(conversation_id="c", action_kind="cancel_pending_order", target=ARGS["order_id"],
                                  arguments={**ARGS, "reason": "ordered by mistake"}, terms_text="Other terms",
                                  snapshot=SNAPSHOT)
    assert store.get_proposal(first["proposal_id"])["status"] == "superseded"
    assert newer["status"] == "proposed"


@pytest.mark.parametrize("reply, kind, expected", [
    ("Yes, please go ahead.", "cancel_pending_order", "confirm"),
    ("yes", "cancel_pending_order", "confirm"),
    ("Yes, I confirm.", "return_delivered_order_items", "confirm"),
    ("No, I changed my mind.", "cancel_pending_order", "decline"),
    ("No.", "cancel_pending_order", "decline"),
    ("Yes, but can you use my PayPal instead?", "exchange_delivered_order_items", "unclear"),
    ("Wait, how long does the refund take?", "return_delivered_order_items", "unclear"),
    ("What is the price difference?", "exchange_delivered_order_items", "unclear"),
    ("Yes if the refund is instant.", "cancel_pending_order", "unclear"),
    ("Sure, and can you also cancel my other order?", "cancel_pending_order", "unclear"),
    ("I think so, maybe yes.", "cancel_pending_order", "unclear"),
    ("Okay, thanks.", "cancel_pending_order", "confirm"),
    ("Yes?", "cancel_pending_order", "unclear"),
    ("Sure, 2 of them.", "return_delivered_order_items", "unclear"),
    ("Yes \u2014 please proceed with the exchange.", "exchange_delivered_order_items", "confirm"),
    ("Yes, that\u2019s correct. Please go ahead and make those changes.", "modify_pending_order_items", "confirm"),
    ("Yes, please cancel both orders.", "cancel_pending_order", "unclear"),
    ("Yes, please proceed with these exchanges.", "exchange_delivered_order_items", "unclear"),
    ("Yes, please proceed with these returns.", "return_delivered_order_items", "unclear"),
    ("Yes, please update it to Suite 641.", "modify_pending_order_address", "unclear"),
    ("Yes, please process the return for the water bottle.", "return_delivered_order_items", "unclear"),
    ("Yes, please update both orders to that address.", "modify_pending_order_address", "unclear"),
    ("Yes, please refund to my gift card instead.", "return_delivered_order_items", "unclear"),
    ("Yes, please go ahead and refund it.", "modify_pending_order_address", "unclear"),
    ("Yes, please refund it.", "exchange_delivered_order_items", "unclear"),
    ("Yes, please order it.", "cancel_pending_order", "unclear"),
    ("Yes, go ahead and order a new one.", "cancel_pending_order", "unclear"),
    ("Yes, please cancel the whole order.", "cancel_pending_order", "confirm"),
    ("Yes, I want this. Order it.", "cancel_pending_order", "unclear"),
    ("Yes, please process the order.", "cancel_pending_order", "unclear"),
    ("Yes, please cancel it. Order it.", "cancel_pending_order", "unclear"),
    ("Yes, please change these items.", "modify_pending_order_payment", "unclear"),
    ("Yes, please change these items.", "modify_pending_order_address", "unclear"),
    ("Yes, please change these items.", "modify_user_address", "unclear"),
    ("Yes, please change these items.", "modify_pending_order_items", "confirm"),
    ("Yes, please return all of my items.", "return_delivered_order_items", "unclear"),
    ("Yes, please process the return for those items.", "return_delivered_order_items", "confirm"),
    ("Yes, please order it.", "return_delivered_order_items", "unclear"),
    ("Yes, please order it.", "exchange_delivered_order_items", "unclear"),
    ("Yes, please go ahead and refund it.", "return_delivered_order_items", "confirm"),
    ("Please go ahead and cancel the order.", "cancel_pending_order", "unclear"),
    ("I want to return the other item as well.", "return_delivered_order_items", "unclear"),
    ("Yes, that\u2019s correct, but can you make it faster?", "modify_pending_order_items", "unclear"),
    ("Yes, please cancel the order.", "exchange_delivered_order_items", "unclear"),
    ("Yes, please cancel the order.", "cancel_pending_order", "confirm"),
    ("Yes, please process the return.", "cancel_pending_order", "unclear"),
    ("Yes, I will confirm then.", "cancel_pending_order", "unclear"),
    ("I'll confirm later.", "cancel_pending_order", "unclear"),
    ("No, my order is perfect as is.", "cancel_pending_order", "decline"),
])
def test_a_yes_names_only_the_shown_action_and_scope_and_a_clear_no_stays_a_decline(reply, kind, expected):
    # Intent source: the plan widens what counts as a yes to words that only name going ahead with the shown action,
    # and leaves what counts as a no unchanged.
    assert read_customer_reply(reply, kind) == expected


@pytest.mark.parametrize("reply, expected", [
    ("Yes, I confirm all three proposals", "confirm"),
    ("Yes, I confirm both proposals.", "confirm"),
    ("Yes, please go ahead with the proposal.", "confirm"),
    ("Yes, I confirm all three proposals and both orders.", "unclear"),
    ("Yes, I confirm three of them.", "unclear"),
    ("Yes, I confirm all three proposals:\n\n1. Cancel order #W9348897.", "unclear"),
])
def test_a_yes_to_the_proposals_answers_the_shown_one_and_names_no_wider_order_scope(reply, expected):
    # Intent source: the ask that "Yes, I confirm all three proposals" confirms each shown proposal; the gate shows one
    # proposal's terms at a time, so the yes answers the one shown. Without the shown message a recap stays unclear.
    assert read_customer_reply(reply, "cancel_pending_order") == expected


def test_the_displayed_terms_are_part_of_what_a_yes_approves():
    store = GateStore()
    first = _proposal(store)
    store.open_conversation("c")
    shown_differently = store.create_proposal(conversation_id="c", action_kind="cancel_pending_order",
                                              target=ARGS["order_id"], arguments=ARGS,
                                              terms_text=TERMS + " Refund goes to a gift card.", snapshot=SNAPSHOT)
    assert shown_differently["proposal_id"] != first["proposal_id"]
    assert shown_differently["terms_hash"] != first["terms_hash"]


REPLIES = json.loads((Path(__file__).parent / "data" / "tau2_retail_customer_replies.json").read_text(encoding="utf-8"))


def test_real_customer_replies_before_a_write_are_read_as_hand_labelled():
    """Intent source: the chosen wider yes rule, tested on the 513 replies from tau2's published GPT-4.1 retail run (source
    in the data file). Each label was set by reading the reply against the write that followed; a reply that restates
    a detail, widens the scope or names another action is labelled unclear."""
    replies = REPLIES["replies"]
    assert len(replies) == 513
    wrong = [r["reply"] for r in replies if read_customer_reply(r["reply"], r["action_kind"]) != r["expected"]]
    assert wrong == []
