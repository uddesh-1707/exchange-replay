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


# "Proposal" is the gate's own word for terms it holds, and the customer is shown one proposal's terms at a time, so a
# yes to "all three proposals" or "both proposals" agrees to the shown terms; the others are shown and asked about in
# turn. "Both", number words and "proposals" count only inside such a phrase, never against orders or items.
_COUNT = r"(?:two|three|four|five|six)"
PROPOSALS = re.compile(rf"\b(?:(?:all|both)\s+(?:of\s+)?(?:(?:the|these|those|your|my)\s+)?(?:{_COUNT}\s+)?proposals"
                       rf"|(?:(?:the|these|those|your|my)\s+)?(?:{_COUNT}\s+)?proposals"
                       r"|(?:the|this|that|your)\s+proposal)\b")
# A recap after a clear yes may only repeat what the customer was shown. These words add a condition, a correction or a
# second request even when the agent's own message happens to contain them.
RECAP_STOP_WORDS = {"but", "not", "no", "instead", "except", "only", "if", "unless", "wait", "actually", "however",
                    "also", "rather", "dont", "don't", "can't", "cant", "won't", "maybe"}
RECAP_WORDS = {"to", "for", "and", "the", "of", "a", "an", "on", "in", "with", "is", "are", "will", "be", "new",
               "proposal", "proposals", "please", "thanks", "thank", "you"}


def read_customer_reply(text: str, action_kind: str | None = None, shown_text: str | None = None) -> str:
    """'confirm' only for an unqualified yes to the terms just shown, 'decline' for a clear no, else 'unclear'.

    The reply must open with a yes word, "that's" or "I", and every word must be a yes word, plain filler or a word
    that only names going ahead with the shown action (`action_kind` is the write tool of the proposal whose
    terms were shown). Nothing but commas, full stops and exclamation marks may sit
    between words (curly quotes and dashes are normalised first), so a question ("Yes?"), a digit, a condition or a
    second request is never a yes.

    With `shown_text`, the agent message the customer answered, a yes line ending at a colon or line break may be
    followed by a recap whose every word and number appears in that message, with no question mark and none of
    `RECAP_STOP_WORDS`: the customer repeating back what they were shown adds nothing to agree to."""
    whole = _read_yes_line(text, action_kind)
    if whole == "confirm" or not shown_text:
        return whole
    split = re.search(r"[:\n]", text)
    if split and split.start() > 0 and _read_yes_line(text[:split.start()], action_kind) == "confirm":
        return "confirm" if _echoes(text[split.end():], shown_text, action_kind) else "unclear"
    return whole


def _read_yes_line(text: str, action_kind: str | None) -> str:
    lowered = PROPOSALS.sub(" ", text.translate(_DASHES).lower())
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


def _echoes(recap: str, shown_text: str, action_kind: str | None) -> bool:
    # List numbers and bullets at a line start only lay the recap out; a number anywhere else must be in the message.
    lowered = re.sub(r"(?m)^\s*(?:\d+[.)]|[-*\u2022])\s+", " ", recap.translate(_DASHES).lower())
    if "?" in lowered:
        return False
    shown = set(re.findall(r"[a-z0-9']+", shown_text.translate(_DASHES).lower()))
    allowed = shown | YES_WORDS | RECAP_WORDS | ACTION_WORDS.get(action_kind or "", set())
    words = re.findall(r"[a-z0-9']+", lowered)
    return all(w not in RECAP_STOP_WORDS and w in allowed for w in words)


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
