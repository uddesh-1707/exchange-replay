"""Customer-reply reading and the automatic supervisor policy check for the tau2 retail gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

AFFIRM = re.compile(r"\b(yes|yep|yeah|yup|confirm(?:ed)?|go ahead|proceed|please do|do it|sure|correct|that is right|"
                    r"that's right|ok(?:ay)?|sounds good|approved?)\b", re.I)
HEDGE = re.compile(r"\b(no|not|don't|dont|do not|wait|hold on|but|however|instead|actually|rather|rethink|change|"
                   r"cancel that|never mind|nevermind|stop)\b", re.I)
DECLINE = re.compile(r"^\W*(no|nope|nah|don't|do not|never mind|nevermind|cancel that|stop)\b", re.I)


def read_customer_reply(text: str) -> str:
    """'confirm' only for a clean yes, 'decline' for a clear no, else 'unclear'. A yes with a condition is not a yes."""
    if AFFIRM.search(text) and not HEDGE.search(text):
        return "confirm"
    if DECLINE.match(text) and not AFFIRM.search(text):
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
        if kind in ("exchange_delivered_order_items", "modify_pending_order_items") and any(
                k == kind and t == args["order_id"] for k, t in committed):
            return PolicyVerdict(False, "Items on this order were already changed once in this conversation")
        return PolicyVerdict(True, "Tau2 retail policy rules hold")
