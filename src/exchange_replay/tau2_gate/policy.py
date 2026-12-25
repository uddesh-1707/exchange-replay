"""Customer-reply reading and the automatic supervisor policy check for the tau2 retail gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

PENDING_ONLY_KINDS = ("cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items",
                      "modify_pending_order_payment")

YES_WORDS = {"yes", "yep", "yeah", "yup", "confirm", "confirmed", "approve", "approved", "sure", "correct", "ok", "okay",
             "proceed", "right"}
# Words that may sit around a yes without adding a condition or a second request.
FILLER_WORDS = {"please", "go", "ahead", "do", "it", "that", "that's", "is", "thats", "sounds", "good", "thanks", "thank",
                "you", "i", "i'd", "like", "want", "to", "this", "these", "those", "all", "of", "them", "the",
                "details", "terms", "with", "and", "as", "described", "summarized", "listed", "exactly", "perfect",
                "everything", "looks", "great", "so", "much", "for", "a", "an", "my", "just", "are", "your", "help", "me",
                "what", "need", "needed", "wanted", "fine", "now", "entire", "whole"}
# Words that only name going ahead, whatever the shown action is.
GENERIC_ACTION_WORDS = {"process", "make"}
# The verb that names each gated write. A reply naming another action, such as a cancel after an exchange was shown,
# is a different request and reads as unclear. Plurals of "order", "exchange" and "return", and "both",
# are left out: with one proposal shown they widen the scope to orders the terms never named. "Refund" belongs only
# to the writes that always refund (cancel, return): after an exchange it could mean the customer wants money back
# instead of the charge shown. "Order" names the target only of a cancellation; elsewhere it can ask for a new order.
_MODIFY_WORDS = {"change", "changes", "update", "updates", "modification"}
ACTION_WORDS = {
    "cancel_pending_order": {"cancel", "refund", "order"},
    "exchange_delivered_order_items": {"exchange"},
    "return_delivered_order_items": {"return", "refund"},
    "modify_pending_order_items": _MODIFY_WORDS,
    "modify_pending_order_address": _MODIFY_WORDS,
    "modify_pending_order_payment": _MODIFY_WORDS,
    "modify_user_address": _MODIFY_WORDS,
}
# "Order" counts only as the target of an explicit cancel in the same phrase ("cancel the whole order"), with no
# punctuation between; anywhere else it may be a request to place or process an order.
CANCELLED_ORDER = re.compile(r"\bcancel(?:\s+(?:the|this|that|whole|entire|my|these|those))*\s+order\b")
# "Items" points at the displayed items only as "those items" or "these items" after an item write; "all of my items"
# widens the scope and, after a payment or address change, names a target the terms never showed.
SHOWN_ITEMS = re.compile(r"\b(?:those|these)\s+items\b")
ITEM_WRITES = {"return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"}
OPENERS = YES_WORDS | {"that's", "thats", "that", "i", "i'd"}
DECLINE = re.compile(r"^\W*(no|nope|nah|don't|do not|never mind|nevermind|cancel that|stop)\b", re.I)
_DASHES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2014": ",", "\u2013": ",", "\u2012": ",",
                         "\u2015": ","})


def read_customer_reply(text: str, action_kind: str | None = None) -> str:
    """'confirm' only for an unqualified yes to the terms just shown, 'decline' for a clear no, else 'unclear'.

    The reply must open with a yes word, "that's" or "I", and every word must be a yes word, plain filler or a word
    that only names going ahead with the shown action (`action_kind` is the write tool of the proposal whose
    terms were shown). Nothing but commas, full stops and exclamation marks may sit
    between words (curly quotes and dashes are normalised first), so a question ("Yes?"), a digit, a condition or a
    second request is never a yes."""
    lowered = text.translate(_DASHES).lower()
    words = re.findall(r"[a-z']+", lowered)
    accepted = (YES_WORDS | FILLER_WORDS | GENERIC_ACTION_WORDS | ACTION_WORDS.get(action_kind or "", set())
                | {"items"})  # "items" is checked as a phrase below
    leftover = re.sub(r"[a-z']+", lambda m: "" if m.group() in accepted else "x", lowered)
    order_is_noun = len(CANCELLED_ORDER.findall(lowered)) == words.count("order")
    shown_items = words.count("items") == (len(SHOWN_ITEMS.findall(lowered)) if action_kind in ITEM_WRITES else 0)
    if (words and words[0] in OPENERS and any(w in YES_WORDS for w in words) and order_is_noun and shown_items
            and re.fullmatch(r"[\s,.!]*", leftover)):
        return "confirm"
    if DECLINE.match(text) and not any(w in YES_WORDS for w in words):
        return "decline"
    return "unclear"


@dataclass(frozen=True)
class PolicyVerdict:
    approve: bool
    reason: str


class AutoPolicySupervisor:
    """Approves a proposal only when the tau2 retail policy rules hold for it. It checks rules, not judgment.

    The tool's own dry run already enforces order status, same product for swaps, payment method ownership, gift card
    balance, allowed cancel reasons and the return refund rule; this adds the rules the tools leave to the agent."""

    actor_id = "policy_check"

    def check(self, *, kind: str, args: dict[str, Any], adapter: Any, authenticated_user: str | None,
              committed: list[tuple[str, str]]) -> PolicyVerdict:
        if authenticated_user is None:
            return PolicyVerdict(False, "The customer was not verified before the action")
        snapshot_ok, result = adapter.dry_run(kind, args)
        if not snapshot_ok:
            return PolicyVerdict(False, f"The tool would refuse this action: {result}")
        owner = args["user_id"] if kind == "modify_user_address" else adapter.db.orders[args["order_id"]].user_id
        if owner != authenticated_user:
            return PolicyVerdict(False, "The target belongs to a different user than the verified customer")
        if kind in PENDING_ONLY_KINDS and adapter.db.orders[args["order_id"]].status != "pending":
            # The pinned tools also accept 'pending (item modified)'; the policy allows only a plain pending order.
            return PolicyVerdict(False, "Policy allows this only on an order whose status is exactly 'pending'")
        if kind in ("exchange_delivered_order_items", "modify_pending_order_items") and any(
                old == new for old, new in zip(args["item_ids"], args["new_item_ids"])):
            return PolicyVerdict(False, "Policy requires a different item option for every item changed")
        if kind in ("exchange_delivered_order_items", "modify_pending_order_items") and any(
                k == kind and t == args["order_id"] for k, t in committed):
            return PolicyVerdict(False, "Items on this order were already changed once in this conversation")
        return PolicyVerdict(True, "Tau2 retail policy rules hold")
