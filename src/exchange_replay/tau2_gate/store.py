"""Multi-action approval store for the tau2 retail gate.

The case 0 store (`exchange_replay.domain.db`) ties one case to one delivered order and one exchange. A tau2
conversation can hold several proposals over several orders, each with its own action kind, arguments, terms hash
and state snapshot, so this store keeps them in its own tables and leaves the case 0 schema untouched.
The store never touches the tau2 database. It decides whether a commit may start; the caller executes the write.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from exchange_replay.domain.models import DomainGuardError

GATE_POLICY_VERSION = "tau2-retail-gate-v1"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS gate_conversations (
    conversation_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gate_proposals (
    proposal_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES gate_conversations(conversation_id),
    seq INTEGER NOT NULL,
    action_kind TEXT NOT NULL,
    target TEXT NOT NULL,
    args_json TEXT NOT NULL,
    terms_text TEXT NOT NULL,
    terms_hash TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (conversation_id, seq)
);
CREATE TABLE IF NOT EXISTS gate_decisions (
    decision_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL REFERENCES gate_proposals(proposal_id),
    terms_hash TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    evidence TEXT NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0 CHECK (consumed IN (0, 1)),
    created_at TEXT NOT NULL,
    UNIQUE (proposal_id, decision)
);
CREATE TABLE IF NOT EXISTS gate_receipts (
    receipt_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL UNIQUE REFERENCES gate_proposals(proposal_id),
    conversation_id TEXT NOT NULL,
    action_kind TEXT NOT NULL,
    result_hash TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gate_audit (
    event_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    proposal_id TEXT,
    event_type TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    reason TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

# Statuses that can still move forward. The rest are final for that proposal.
OPEN_STATUSES = ("proposed", "terms_shown", "customer_confirmed", "approved")


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CommitTicket:
    """What a caller needs to execute one approved write exactly once."""

    proposal_id: str
    action_kind: str
    arguments: dict[str, Any]
    idempotency_key: str


@dataclass(frozen=True)
class CommitDecision:
    ticket: CommitTicket | None
    blocked_reason: str | None = None
    reason_code: str | None = None
    receipt_id: str | None = None  # set when this exact proposal already committed


class GateStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._memory = str(db_path) == ":memory:"
        self.db_path = str(db_path)
        # An in-memory SQLite database is per connection, so one shared connection serves it.
        self._shared: sqlite3.Connection | None = None
        if self._memory:
            self._shared = sqlite3.connect(":memory:", isolation_level=None)
            self._shared.row_factory = sqlite3.Row
        # executescript commits on its own, so it cannot run inside _tx.
        conn = self._shared or sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        try:
            conn.executescript(SCHEMA_SQL)
        finally:
            if self._shared is None:
                conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._shared or sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            if self._shared is None:
                conn.close()

    @staticmethod
    def _audit(conn: sqlite3.Connection, conversation_id: str, proposal_id: str | None, event_type: str,
               actor_role: str, reason: str, details: dict[str, Any] | None = None) -> None:
        conn.execute(
            "INSERT INTO gate_audit VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (f"evt_{uuid.uuid4().hex[:12]}", conversation_id, proposal_id, event_type, actor_role, reason,
             json.dumps(details or {}, sort_keys=True), _now()),
        )

    def open_conversation(self, conversation_id: str, label: str = "") -> None:
        with self._tx() as conn:
            conn.execute("INSERT OR IGNORE INTO gate_conversations VALUES (?, ?, ?)", (conversation_id, label, _now()))

    def create_proposal(self, *, conversation_id: str, action_kind: str, target: str, arguments: dict[str, Any],
                        terms_text: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Record one immutable proposal. The same open terms are returned instead of duplicated; a new proposal on the
        same target replaces an open older one, because the customer has changed what they are asked to approve."""
        terms_hash = canonical_hash({"kind": action_kind, "args": arguments, "snapshot": snapshot,
                                     "policy": GATE_POLICY_VERSION})
        with self._tx() as conn:
            marks = ",".join("?" * len(OPEN_STATUSES))
            same = conn.execute(
                f"SELECT * FROM gate_proposals WHERE conversation_id = ? AND terms_hash = ? AND status IN ({marks})",
                (conversation_id, terms_hash, *OPEN_STATUSES),
            ).fetchone()
            if same is not None:
                return dict(same)
            older = conn.execute(
                f"SELECT proposal_id FROM gate_proposals WHERE conversation_id = ? AND target = ? AND action_kind = ? "
                f"AND status IN ({marks})",
                (conversation_id, target, action_kind, *OPEN_STATUSES),
            ).fetchall()
            for row in older:
                conn.execute("UPDATE gate_proposals SET status = 'superseded' WHERE proposal_id = ?", (row["proposal_id"],))
                self._audit(conn, conversation_id, row["proposal_id"], "superseded", "system_commit",
                            "A newer proposal on the same target replaced it")
            seq = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM gate_proposals WHERE conversation_id = ?",
                               (conversation_id,)).fetchone()["n"]
            proposal_id = f"{conversation_id}:p{seq}"
            conn.execute(
                "INSERT INTO gate_proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'proposed', '', ?)",
                (proposal_id, conversation_id, seq, action_kind, target, json.dumps(arguments, sort_keys=True),
                 terms_text, terms_hash, json.dumps(snapshot, sort_keys=True), _now()),
            )
            self._audit(conn, conversation_id, proposal_id, "proposal_created", "agent", action_kind,
                        {"terms_hash": terms_hash})
            return dict(conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone())

    def get_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
        return dict(row)

    def list_proposals(self, conversation_id: str, statuses: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute("SELECT * FROM gate_proposals WHERE conversation_id = ? ORDER BY seq",
                                (conversation_id,)).fetchall()
        return [dict(r) for r in rows if statuses is None or r["status"] in statuses]

    def mark_terms_shown(self, proposal_ids: list[str], message_text: str) -> None:
        """Record that the exact stored terms went to the customer in an agent message."""
        with self._tx() as conn:
            for proposal_id in proposal_ids:
                row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
                if row is None or row["status"] != "proposed":
                    continue
                if row["terms_text"] not in message_text:
                    raise DomainGuardError("terms_not_shown", f"Message does not contain the terms of {proposal_id}", 409)
                conn.execute("UPDATE gate_proposals SET status = 'terms_shown' WHERE proposal_id = ?", (proposal_id,))
                self._audit(conn, row["conversation_id"], proposal_id, "terms_shown", "agent", "Exact terms shown")

    def record_customer_decision(self, proposal_id: str, *, confirm: bool, evidence: str) -> dict[str, Any]:
        """A yes only counts for a proposal whose terms were shown, and keeps the customer's reply as evidence."""
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if row is None:
                raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
            if row["status"] != "terms_shown":
                raise DomainGuardError("terms_not_shown", f"Proposal {proposal_id} is {row['status']}; "
                                       "a customer yes needs the exact terms shown first", 409)
            decision = "customer_confirm" if confirm else "customer_decline"
            conn.execute("INSERT INTO gate_decisions VALUES (?, ?, ?, 'customer', 'customer', ?, ?, 0, ?)",
                         (f"dec_{uuid.uuid4().hex[:12]}", proposal_id, row["terms_hash"], decision, evidence, _now()))
            conn.execute("UPDATE gate_proposals SET status = ? WHERE proposal_id = ?",
                         ("customer_confirmed" if confirm else "rejected", proposal_id))
            self._audit(conn, row["conversation_id"], proposal_id, decision, "customer", "Reply after the terms",
                        {"evidence": evidence})
            return dict(conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone())

    def record_supervisor_decision(self, proposal_id: str, *, approve: bool, actor_id: str, reason: str) -> dict[str, Any]:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if row is None:
                raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
            if row["status"] != "customer_confirmed":
                raise DomainGuardError("missing_customer_confirmation",
                                       f"Proposal {proposal_id} is {row['status']}; the customer must confirm first", 409)
            decision = "supervisor_approve" if approve else "supervisor_reject"
            conn.execute("INSERT INTO gate_decisions VALUES (?, ?, ?, 'supervisor', ?, ?, ?, 0, ?)",
                         (f"dec_{uuid.uuid4().hex[:12]}", proposal_id, row["terms_hash"], actor_id, decision, reason, _now()))
            conn.execute("UPDATE gate_proposals SET status = ?, reason = ? WHERE proposal_id = ?",
                         ("approved" if approve else "rejected", "" if approve else reason, proposal_id))
            self._audit(conn, row["conversation_id"], proposal_id, decision, "supervisor", reason)
            return dict(conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone())

    def begin_commit(self, proposal_id: str, *, current_snapshot: dict[str, Any], idempotency_key: str) -> CommitDecision:
        """Revalidate the live state against the approved terms and consume the approvals, in one transaction.

        The caller executes the write only when a ticket comes back. A changed snapshot blocks the proposal for good:
        the customer and supervisor approved other terms, so a fresh proposal is required."""
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if row is None:
                raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
            conv = row["conversation_id"]
            receipt = conn.execute("SELECT receipt_id FROM gate_receipts WHERE proposal_id = ?", (proposal_id,)).fetchone()
            if receipt is not None:
                return CommitDecision(None, receipt_id=receipt["receipt_id"])

            def block(code: str, message: str, final: bool) -> CommitDecision:
                if final:
                    conn.execute("UPDATE gate_proposals SET status = 'blocked', reason = ? WHERE proposal_id = ?",
                                 (message, proposal_id))
                self._audit(conn, conv, proposal_id, "blocked", "system_commit", message, {"reason_code": code})
                return CommitDecision(None, blocked_reason=message, reason_code=code)

            if row["status"] != "approved":
                return block("proposal_not_approved", f"Proposal {proposal_id} is {row['status']}, not approved", False)
            decisions = {r["decision"]: r for r in conn.execute(
                "SELECT * FROM gate_decisions WHERE proposal_id = ?", (proposal_id,)).fetchall()}
            customer, supervisor = decisions.get("customer_confirm"), decisions.get("supervisor_approve")
            if customer is None or supervisor is None:
                return block("missing_approvals", "Both the customer yes and the supervisor approval are required", False)
            if customer["consumed"] or supervisor["consumed"]:
                return block("approvals_already_consumed", "The approvals were already used", False)
            if customer["terms_hash"] != row["terms_hash"] or supervisor["terms_hash"] != row["terms_hash"]:
                return block("decision_terms_mismatch", "The approvals are for other terms", True)
            if canonical_hash(current_snapshot) != canonical_hash(json.loads(row["snapshot_json"])):
                return block("state_changed", "The state changed after approval; a fresh proposal is required", True)
            conn.execute("UPDATE gate_decisions SET consumed = 1 WHERE proposal_id = ?", (proposal_id,))
            conn.execute("UPDATE gate_proposals SET status = 'committing' WHERE proposal_id = ?", (proposal_id,))
            self._audit(conn, conv, proposal_id, "commit_started", "system_commit", "Revalidated; approvals consumed")
            return CommitDecision(CommitTicket(proposal_id, row["action_kind"], json.loads(row["args_json"]), idempotency_key))

    def complete_commit(self, ticket: CommitTicket, *, result_hash: str) -> str:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM gate_proposals WHERE proposal_id = ?", (ticket.proposal_id,)).fetchone()
            if row is None or row["status"] != "committing":
                raise DomainGuardError("commit_not_started", "No commit is in progress for this proposal", 409)
            receipt_id = f"rcpt_{uuid.uuid4().hex[:12]}"
            conn.execute("INSERT INTO gate_receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (receipt_id, ticket.proposal_id, row["conversation_id"], ticket.action_kind, result_hash,
                          ticket.idempotency_key, _now()))
            conn.execute("UPDATE gate_proposals SET status = 'committed' WHERE proposal_id = ?", (ticket.proposal_id,))
            self._audit(conn, row["conversation_id"], ticket.proposal_id, "committed", "system_commit",
                        "Write executed once", {"receipt_id": receipt_id})
            return receipt_id

    def fail_commit(self, ticket: CommitTicket, *, error: str) -> None:
        """The write raised after approvals were consumed; the proposal cannot be retried."""
        with self._tx() as conn:
            row = conn.execute("SELECT conversation_id FROM gate_proposals WHERE proposal_id = ?",
                               (ticket.proposal_id,)).fetchone()
            conn.execute("UPDATE gate_proposals SET status = 'blocked', reason = ? WHERE proposal_id = ?",
                         (error, ticket.proposal_id))
            self._audit(conn, row["conversation_id"], ticket.proposal_id, "blocked", "system_commit", error,
                        {"reason_code": "write_failed"})

    def audit_refusal(self, conversation_id: str, action_kind: str, arguments: dict[str, Any]) -> None:
        """A write reached the commit point with no approved proposal behind it, and was refused."""
        with self._tx() as conn:
            self._audit(conn, conversation_id, None, "unapproved_write_refused", "system_commit",
                        f"{action_kind} has no approved proposal", {"arguments": arguments})

    def audit_events(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute("SELECT * FROM gate_audit WHERE conversation_id = ? ORDER BY rowid",
                                (conversation_id,)).fetchall()
        return [dict(r) for r in rows]

    def decisions(self, proposal_id: str) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute("SELECT * FROM gate_decisions WHERE proposal_id = ? ORDER BY rowid", (proposal_id,)).fetchall()
        return [dict(r) for r in rows]
