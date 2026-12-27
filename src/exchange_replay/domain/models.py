"""Domain models, canonical hashing, and error types for Exchange Replay."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    CUSTOMER = "customer"
    SUPERVISOR = "supervisor"
    AGENT = "agent"
    SYSTEM_COMMIT = "system_commit"
    DEMO_FAULT = "demo_fault"


class CaseStatus(StrEnum):
    OPEN = "open"
    AWAITING_REVIEW = "awaiting_review"
    NEEDS_NEW_CONFIRMATION = "needs_new_confirmation"
    MANUAL_HANDOFF = "manual_handoff"
    COMPLETED = "completed"


class ProposalStatus(StrEnum):
    AWAITING_CUSTOMER = "awaiting_customer"
    AWAITING_SUPERVISOR = "awaiting_supervisor"
    APPROVED = "approved"
    COMMITTED = "committed"
    BLOCKED = "blocked"
    REJECTED = "rejected"
    EXPIRED = "expired"
    SUPERSEDED = "superseded"


class DecisionKind(StrEnum):
    CUSTOMER_CONFIRM = "customer_confirm"
    CUSTOMER_DECLINE = "customer_decline"
    SUPERVISOR_APPROVE = "supervisor_approve"
    SUPERVISOR_REJECT = "supervisor_reject"


@dataclass(frozen=True)
class ItemPair:
    old_item_id: str
    new_item_id: str
    old_title: str
    new_title: str
    old_price_cents: int
    new_price_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_item_id": self.old_item_id,
            "new_item_id": self.new_item_id,
            "old_title": self.old_title,
            "new_title": self.new_title,
            "old_price_cents": self.old_price_cents,
            "new_price_cents": self.new_price_cents,
        }


def compute_terms_hash(
    *,
    case_id: str,
    order_id: str,
    customer_id: str,
    expected_order_version: int,
    item_pairs: list[ItemPair],
    refund_cents: int,
    payment_method_id: str,
    policy_version: str,
) -> str:
    """Compute a deterministic SHA-256 hash binding all immutable proposal terms."""
    payload = {
        "case_id": case_id,
        "order_id": order_id,
        "customer_id": customer_id,
        "expected_order_version": expected_order_version,
        "item_pairs": [p.to_dict() for p in item_pairs],
        "refund_cents": refund_cents,
        "payment_method_id": payment_method_id,
        "policy_version": policy_version,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Receipt:
    receipt_id: str
    case_id: str
    order_id: str
    proposal_id: str
    proposal_version: int
    refund_cents: int
    payment_masked: str
    idempotency_key: str
    created_at: str


@dataclass(frozen=True)
class CommitResult:
    committed: bool
    idempotent_replay: bool = False
    receipt: Receipt | None = None
    blocked_reason: str | None = None
    order_status: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class DomainGuardError(ValueError):
    """Raised when an unauthorized, stale, expired, or invalid action is attempted."""

    def __init__(self, code: str, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ReadOnlyModeError(DomainGuardError):
    """Raised when a mutation is attempted while read-only rollback mode is active."""

    def __init__(self, message: str = "Server is in read-only rollback mode") -> None:
        super().__init__("read_only_mode", message, 503)


class ReadSourceUnavailable(DomainGuardError):
    """The agent's read service could not answer; retryable, and the caller sees no remote error text.

    ``reason`` keeps the short cause for logs and tests; it is never put in the response.
    """

    def __init__(self, reason: str) -> None:
        super().__init__("read_source_unavailable", "The read service is unavailable; try again", 503)
        self.reason = reason
