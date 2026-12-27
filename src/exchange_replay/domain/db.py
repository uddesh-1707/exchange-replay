"""Persistence and transactional write guard for Exchange Replay: SQLite by default, Postgres by database URL."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from exchange_replay.domain.models import (
    CaseStatus,
    CommitResult,
    DecisionKind,
    DomainGuardError,
    ItemPair,
    ProposalStatus,
    ReadOnlyModeError,
    Receipt,
    Role,
    compute_terms_hash,
)
from exchange_replay.domain.pg import PgConnection, is_database_url
from exchange_replay.metrics import Metrics
from exchange_replay.pg_migrations import upgrade_to_head

POLICY_VERSION = "retail-v1"
DEFAULT_PROPOSAL_TTL_SECONDS = 900

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email_masked TEXT NOT NULL,
    zip_code TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog_variants (
    variant_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    available INTEGER NOT NULL CHECK (available IN (0, 1))
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    status TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    payment_method_id TEXT NOT NULL,
    payment_masked TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    item_id TEXT NOT NULL,
    variant_id TEXT NOT NULL REFERENCES catalog_variants(variant_id),
    title TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    PRIMARY KEY (order_id, item_id)
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    status TEXT NOT NULL,
    active_proposal_id TEXT,
    handoff_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    version INTEGER NOT NULL,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    expected_order_version INTEGER NOT NULL,
    item_pairs_json TEXT NOT NULL,
    refund_cents INTEGER NOT NULL,
    payment_method_id TEXT NOT NULL,
    payment_masked TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    terms_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    UNIQUE (case_id, version)
);

CREATE TABLE IF NOT EXISTS approval_decisions (
    decision_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
    proposal_version INTEGER NOT NULL,
    terms_hash TEXT NOT NULL,
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    actor_role TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0 CHECK (consumed IN (0, 1)),
    created_at TEXT NOT NULL,
    UNIQUE (proposal_id, decision)
);

CREATE TABLE IF NOT EXISTS receipts (
    receipt_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    proposal_id TEXT NOT NULL UNIQUE REFERENCES proposals(proposal_id),
    proposal_version INTEGER NOT NULL,
    refund_cents INTEGER NOT NULL,
    payment_masked TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    proposal_id TEXT,
    event_type TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    reason TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customer_messages (
    message_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(case_id),
    proposal_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('proposal', 'receipt', 'handoff')),
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trace_spans (
    span_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    attributes_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


# Each entry moves ``PRAGMA user_version`` up by one, so a database's version is its index into this list. Never edit a
# shipped entry: append a new one, because databases already past it will not run it again.
STOCK_AND_INDEX_SQL = """
ALTER TABLE catalog_variants ADD COLUMN stock_qty INTEGER NOT NULL DEFAULT 0 CHECK (stock_qty >= 0);
UPDATE catalog_variants SET stock_qty = available;
CREATE INDEX IF NOT EXISTS idx_proposals_case_created ON proposals (case_id, created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_case_created ON approval_decisions (case_id, created_at);
CREATE INDEX IF NOT EXISTS idx_receipts_case_created ON receipts (case_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_case_created ON audit_events (case_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_case_created ON customer_messages (case_id, created_at);
CREATE INDEX IF NOT EXISTS idx_trace_case_created ON trace_spans (case_id, created_at);
"""

# A reservation holds units of a replacement variant from supervisor approval until its proposal commits or expires,
# so the last unit is never promised to two approvals. Postgres gets the same table from its Alembic revision 0003.
RESERVATIONS_SQL = """
CREATE TABLE IF NOT EXISTS stock_reservations (
    reservation_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
    variant_id TEXT NOT NULL REFERENCES catalog_variants(variant_id),
    qty INTEGER NOT NULL CHECK (qty > 0),
    status TEXT NOT NULL CHECK (status IN ('active', 'committed', 'released', 'expired')),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    UNIQUE (proposal_id, variant_id)
);
CREATE INDEX IF NOT EXISTS idx_reservations_variant_status ON stock_reservations (variant_id, status);
"""

MIGRATIONS: list[str] = [SCHEMA_SQL, STOCK_AND_INDEX_SQL, RESERVATIONS_SQL]

# Spans live in their own file so a burst of trace writes never queues behind, or in front of, an order write.
TRACE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trace_spans (
    span_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    attributes_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trace_case_created ON trace_spans (case_id, created_at);
"""
TRACE_MIGRATIONS: list[str] = [TRACE_SCHEMA_SQL]

# Stock a seeded available variant starts with; the last-unit case sets it to 1 explicitly.
DEFAULT_STOCK_QTY = 10


def _statements(script: str) -> list[str]:
    # executescript would COMMIT first, which would split a migration from its version bump.
    return [part.strip() for part in script.split(";") if part.strip()]


def run_migrations(conn: Any, migrations: list[str]) -> int:
    """Apply every migration past the database's ``user_version``, each in its own transaction with its version bump.

    The version is re-read after taking the write lock, so two processes starting together apply each step once.
    """
    for target in range(1, len(migrations) + 1):
        if conn.execute("PRAGMA user_version").fetchone()[0] >= target:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            if conn.execute("PRAGMA user_version").fetchone()[0] < target:
                for statement in _statements(migrations[target - 1]):
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {target}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return conn.execute("PRAGMA user_version").fetchone()[0]


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_now(now: datetime | None = None) -> str:
    return (now or utc_now()).isoformat()


class _StockWaitRefusal(DomainGuardError):
    """A refusal found after approval's stock locks were taken, stamped with the time it was found."""

    def __init__(self, code: str, message: str, status_code: int, at: datetime) -> None:
        super().__init__(code, message, status_code)
        self.at = at


class StockLostError(_StockWaitRefusal):
    """Approval found the replacement physically gone, as opposed to held by another approval."""


class QuoteExpiredError(_StockWaitRefusal):
    """The quote expired while approval waited for its stock locks."""


class ExchangeStore:
    """Authoritative store for orders, proposals, approvals, receipts, audits, and traces.

    ``db_path`` is a SQLite file, or a ``postgresql://`` URL to run on Postgres. Both backends run the same
    statements; Postgres adds row locks (``FOR UPDATE``) where SQLite's single writer already serializes.
    """

    def __init__(self, db_path: str | Path, read_only: bool = False) -> None:
        self.db_path = str(db_path)
        self.postgres = is_database_url(self.db_path)
        # Appended to a SELECT whose row the transaction goes on to change; SQLite has one writer and no such clause.
        self._fu = " FOR UPDATE" if self.postgres else ""
        # Orders rows that share a timestamp by insertion.
        self._insertion_order = "seq" if self.postgres else "rowid"
        self.read_only = read_only
        self._wal_anchor: sqlite3.Connection | None = None
        self.metrics = Metrics()
        if self.read_only:
            if not self.postgres and not Path(self.db_path).exists():
                raise ReadOnlyModeError(f"Read-only mode requires an existing database at {self.db_path}")
        else:
            self._init_schema()

    def keep_wal_open(self) -> None:
        """Hold one SQLite connection open so the -wal and -shm files outlive the last request.

        SQLite deletes them when the last connection closes, and a reader on a read-only mount (the MCP server) cannot
        open a WAL database without them.
        """
        if self.postgres or self.read_only or self._wal_anchor is not None:
            return
        self._wal_anchor = sqlite3.connect(self.db_path, check_same_thread=False)
        self._wal_anchor.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()

    def release_wal(self) -> None:
        if self._wal_anchor is not None:
            self._wal_anchor.close()
            self._wal_anchor = None

    def _require_writable(self) -> None:
        if self.read_only:
            raise ReadOnlyModeError()

    def _connect(self) -> Any:
        if self.postgres:
            return PgConnection(self.db_path, read_only=self.read_only)
        if self.read_only:
            if not Path(self.db_path).exists():
                raise ReadOnlyModeError(f"Read-only mode requires an existing database at {self.db_path}")
            uri = Path(self.db_path).resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10.0, isolation_level=None)
        else:
            conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        # NORMAL is crash-safe under WAL: a power cut can lose the last commits but never corrupt the file.
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @property
    def trace_db_path(self) -> str:
        return self.db_path + ".traces"

    def _connect_traces(self) -> Any:
        if self.postgres:
            # Spans share the one server; the separate-file reason below is SQLite's single writer.
            return self._connect()
        if self.read_only:
            if not Path(self.trace_db_path).exists():
                return None
            uri = Path(self.trace_db_path).resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10.0, isolation_level=None)
        else:
            conn = sqlite3.connect(self.trace_db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def _tx(self, immediate: bool = False) -> Iterator[Any]:
        conn = self._connect()
        try:
            # READ COMMITTED is pinned: under a REPEATABLE READ server default, a statement after a lock wait would
            # keep the snapshot taken before it and miss the reservation the lock holder just wrote.
            conn.execute("BEGIN ISOLATION LEVEL READ COMMITTED" if self.postgres
                         else "BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        if self.postgres:
            upgrade_to_head(self.db_path)
            return
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            run_migrations(conn, MIGRATIONS)
        finally:
            conn.close()
        traces = self._connect_traces()
        assert traces is not None
        try:
            traces.execute("PRAGMA journal_mode = WAL;")
            run_migrations(traces, TRACE_MIGRATIONS)
        finally:
            traces.close()

    def _audit(
        self,
        conn: Any,
        *,
        case_id: str,
        proposal_id: str | None,
        event_type: str,
        actor_role: str,
        reason: str,
        details: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, case_id, proposal_id, event_type, actor_role, reason, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"evt_{uuid.uuid4().hex[:12]}",
                case_id,
                proposal_id,
                event_type,
                actor_role,
                reason,
                json.dumps(details or {}, sort_keys=True),
                iso_now(now),
            ),
        )

    @staticmethod
    def _message(
        conn: Any, *, case_id: str, proposal_id: str | None, kind: str, text: str,
        now: datetime | None = None,
    ) -> None:
        """Store what the customer is told. The text is built from stored terms, never from model output."""
        conn.execute(
            "INSERT INTO customer_messages (message_id, case_id, proposal_id, kind, text, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (f"msg_{uuid.uuid4().hex[:12]}", case_id, proposal_id, kind, text, iso_now(now)),
        )

    @classmethod
    def _handoff_notice(cls, conn: Any, *, case_id: str, proposal_id: str | None, now: datetime | None = None) -> None:
        # Internal handoff reasons can quote store errors, so the customer never sees them.
        cls._message(conn, case_id=case_id, proposal_id=proposal_id, kind="handoff", now=now,
                     text="I cannot complete this request myself, so I am transferring you to a human agent.")

    @staticmethod
    def _settlement_text(refund_cents: int, payment_masked: str) -> str:
        amount = f"${abs(refund_cents) // 100}.{abs(refund_cents) % 100:02d}"
        if refund_cents >= 0:
            return f"The price difference is a refund of {amount} to {payment_masked}."
        return f"The price difference is an additional payment of {amount} from {payment_masked}."

    def _lock_case(self, conn: Any, case_id: str) -> None:
        """Take the case's row lock first, so every writer of one case queues behind the one before it."""
        if self.postgres:
            conn.execute("SELECT 1 FROM cases WHERE case_id = ? FOR UPDATE", (case_id,))

    def _held_by_others(self, conn: Any, variant_id: str, proposal_id: str, now: datetime) -> int:
        """Units of a variant that other approved, unexpired proposals have reserved."""
        row = conn.execute(
            """
            SELECT COALESCE(SUM(r.qty), 0) AS held
            FROM stock_reservations r JOIN proposals p ON p.proposal_id = r.proposal_id
            WHERE r.variant_id = ? AND r.proposal_id <> ? AND r.status = 'active'
              AND r.expires_at > ? AND p.status = ?
            """,
            (variant_id, proposal_id, iso_now(now), ProposalStatus.APPROVED),
        ).fetchone()
        return int(row["held"])

    def _reserve_stock(self, conn: Any, prop: Any, explicit_now: datetime | None) -> datetime:
        """Hold the proposal's units until it commits or expires; refuse when the unreserved stock cannot cover them.

        Every variant is locked before the clock is read, so a wait on another approval cannot leave a hold that is
        already past its expiry; ``explicit_now`` is a test's fixed clock. The whole quote is judged before any new hold
        is inserted (older holds that no longer count may be closed while checking), and a unit that is gone for
        good (``StockLostError``) outranks one that is only held. Returns the time the hold was taken, which the approval records as its own, and refusals carry it as ``at``.
        """
        pairs = [ItemPair(**p) for p in json.loads(prop["item_pairs_json"])]
        needed: dict[str, int] = {}
        for pair in pairs:
            needed[pair.new_item_id] = needed.get(pair.new_item_id, 0) + 1
        variants = {
            variant_id: conn.execute(
                "SELECT * FROM catalog_variants WHERE variant_id = ?" + self._fu, (variant_id,)
            ).fetchone()
            for variant_id in sorted(needed)
        }
        now = explicit_now or utc_now()
        if datetime.fromisoformat(prop["expires_at"]) <= now:
            raise QuoteExpiredError(
                "proposal_expired", f"Proposal {prop['proposal_id']} expired while waiting for stock", 409, at=now)
        gone: str | None = None
        held_short: str | None = None
        for variant_id, variant in variants.items():
            # Rows that no longer hold units are closed under the variant lock, so the sum below counts live holds only.
            conn.execute(
                "UPDATE stock_reservations SET status = 'expired' WHERE variant_id = ? AND status = 'active' AND expires_at <= ?",
                (variant_id, iso_now(now)),
            )
            conn.execute(
                """
                UPDATE stock_reservations SET status = 'released'
                WHERE variant_id = ? AND status = 'active'
                  AND proposal_id IN (SELECT proposal_id FROM proposals WHERE status <> ?)
                """,
                (variant_id, ProposalStatus.APPROVED),
            )
            message = (f"Replacement variant {variant_id} ({variant['title'] if variant else variant_id}) "
                       "has no unreserved stock left to approve")
            if variant is None or variant["available"] != 1 or int(variant["stock_qty"]) < needed[variant_id]:
                gone = gone or message
            elif int(variant["stock_qty"]) - self._held_by_others(conn, variant_id, prop["proposal_id"], now) < needed[variant_id]:
                held_short = held_short or message
        if gone:
            raise StockLostError("variant_unavailable", gone, 409, at=now)
        if held_short:
            raise DomainGuardError("variant_unavailable", held_short, 409)
        for variant_id in variants:
            conn.execute(
                """
                INSERT INTO stock_reservations (reservation_id, proposal_id, variant_id, qty, status, created_at, expires_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
                """,
                (f"rsv_{uuid.uuid4().hex[:12]}", prop["proposal_id"], variant_id, needed[variant_id],
                 iso_now(now), prop["expires_at"]),
            )
        return now

    def _close_quote(self, conn: Any, *, case_id: str, proposal_id: str, now: datetime, actor_role: Role,
                     event_type: str, reason: str) -> None:
        """Expire a quote that can no longer be decided: free its holds and send the case back for a new plan."""
        conn.execute("UPDATE stock_reservations SET status = 'released' WHERE proposal_id = ? AND status = 'active'", (proposal_id,))
        conn.execute("UPDATE proposals SET status = ? WHERE proposal_id = ?", (ProposalStatus.EXPIRED, proposal_id))
        conn.execute(
            "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ? AND status NOT IN (?, ?)",
            (CaseStatus.NEEDS_NEW_CONFIRMATION, iso_now(now), case_id, CaseStatus.COMPLETED, CaseStatus.MANUAL_HANDOFF),
        )
        self._audit(conn, case_id=case_id, proposal_id=proposal_id, event_type=event_type,
                    actor_role=actor_role, reason=reason, now=now)

    def create_proposal(
        self,
        *,
        case_id: str,
        item_pairs: list[ItemPair],
        reason: str,
        ttl_seconds: int = DEFAULT_PROPOSAL_TTL_SECONDS,
        now: datetime | None = None,
        expected_active_proposal_id: str | None = None,
    ) -> dict[str, Any]:
        """Create an immutable, versioned, expiring exchange proposal using authoritative catalog/order rows."""
        self._require_writable()
        with self._tx(immediate=True) as conn:
            current_time = now or utc_now()
            case_row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?" + self._fu, (case_id,)
            ).fetchone()
            if case_row is None:
                raise DomainGuardError("case_not_found", f"Case {case_id} not found", 404)
            if case_row["status"] in (CaseStatus.COMPLETED, CaseStatus.MANUAL_HANDOFF):
                raise DomainGuardError(
                    "case_terminal",
                    f"Case {case_id} is terminal ({case_row['status']}) and cannot accept new proposals",
                    409,
                )
            if case_row["active_proposal_id"] != expected_active_proposal_id:
                raise DomainGuardError("active_proposal_changed", "The active proposal changed", 409)
            if expected_active_proposal_id is not None:
                active = conn.execute(
                    "SELECT status FROM proposals WHERE proposal_id = ?" + self._fu,
                    (expected_active_proposal_id,),
                ).fetchone()
                if not active or active["status"] not in (ProposalStatus.BLOCKED, ProposalStatus.EXPIRED):
                    raise DomainGuardError("active_proposal_exists", "The active proposal is not eligible for replacement", 409)

            order_row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?" + self._fu, (case_row["order_id"],)
            ).fetchone()
            if order_row is None:
                raise DomainGuardError("order_not_found", "Order not found", 404)
            if order_row["status"] != "delivered":
                raise DomainGuardError(
                    "invalid_order_status",
                    f"Order {order_row['order_id']} status is {order_row['status']}, expected delivered",
                )

            order_items = {
                r["item_id"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM order_items WHERE order_id = ?", (order_row["order_id"],)
                ).fetchall()
            }
            if not item_pairs:
                raise DomainGuardError("empty_items", "At least one item pair is required", 400)

            seen_old_items: set[str] = set()
            requested: dict[str, int] = {}
            authoritative_pairs: list[ItemPair] = []
            old_total = 0
            new_total = 0
            for pair in item_pairs:
                if pair.old_item_id in seen_old_items:
                    raise DomainGuardError(
                        "duplicate_order_item",
                        f"Duplicate original item {pair.old_item_id} in proposal",
                        400,
                    )
                seen_old_items.add(pair.old_item_id)

                if pair.old_item_id not in order_items:
                    raise DomainGuardError(
                        "item_not_in_order",
                        f"Item {pair.old_item_id} is not part of order {order_row['order_id']}",
                        400,
                    )
                orig_item = order_items[pair.old_item_id]
                if int(orig_item["price_cents"]) != pair.old_price_cents:
                    raise DomainGuardError(
                        "price_mismatch",
                        f"Old item {pair.old_item_id} price mismatch",
                    )
                variant = conn.execute(
                    "SELECT * FROM catalog_variants WHERE variant_id = ?",
                    (pair.new_item_id,),
                ).fetchone()
                if variant is None:
                    raise DomainGuardError(
                        "variant_not_found", f"Variant {pair.new_item_id} not found", 404
                    )
                requested[pair.new_item_id] = requested.get(pair.new_item_id, 0) + 1
                # Physical stock only: units another approval holds can come back, so they are not counted here.
                if variant["available"] != 1 or int(variant["stock_qty"]) < requested[pair.new_item_id]:
                    raise DomainGuardError(
                        "variant_unavailable",
                        f"Variant {pair.new_item_id} ({variant['title']}) is out of stock",
                    )
                if int(variant["price_cents"]) != pair.new_price_cents:
                    raise DomainGuardError(
                        "price_mismatch",
                        f"Variant {pair.new_item_id} price mismatch",
                    )
                authoritative_pairs.append(
                    ItemPair(
                        old_item_id=orig_item["item_id"],
                        new_item_id=variant["variant_id"],
                        old_title=orig_item["title"],
                        new_title=variant["title"],
                        old_price_cents=int(orig_item["price_cents"]),
                        new_price_cents=int(variant["price_cents"]),
                    )
                )
                old_total += int(orig_item["price_cents"])
                new_total += int(variant["price_cents"])

            refund_cents = old_total - new_total
            max_ver = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM proposals WHERE case_id = ?",
                (case_id,),
            ).fetchone()["max_v"]
            next_version = int(max_ver) + 1

            conn.execute(
                """
                UPDATE proposals
                SET status = ?
                WHERE case_id = ? AND status IN (?, ?, ?)
                """,
                (
                    ProposalStatus.SUPERSEDED,
                    case_id,
                    ProposalStatus.AWAITING_CUSTOMER,
                    ProposalStatus.AWAITING_SUPERVISOR,
                    ProposalStatus.APPROVED,
                ),
            )

            proposal_id = f"prop_{case_id}_v{next_version}"
            terms_hash = compute_terms_hash(
                case_id=case_id,
                order_id=order_row["order_id"],
                customer_id=case_row["customer_id"],
                expected_order_version=int(order_row["version"]),
                item_pairs=authoritative_pairs,
                refund_cents=refund_cents,
                payment_method_id=order_row["payment_method_id"],
                policy_version=POLICY_VERSION,
            )
            expires_at = current_time + timedelta(seconds=ttl_seconds)

            conn.execute(
                """
                INSERT INTO proposals (
                    proposal_id, case_id, version, order_id, customer_id,
                    expected_order_version, item_pairs_json, refund_cents,
                    payment_method_id, payment_masked, policy_version, terms_hash,
                    status, reason, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal_id,
                    case_id,
                    next_version,
                    order_row["order_id"],
                    case_row["customer_id"],
                    int(order_row["version"]),
                    json.dumps([p.to_dict() for p in authoritative_pairs]),
                    refund_cents,
                    order_row["payment_method_id"],
                    order_row["payment_masked"],
                    POLICY_VERSION,
                    terms_hash,
                    ProposalStatus.AWAITING_CUSTOMER,
                    reason,
                    iso_now(current_time),
                    iso_now(expires_at),
                ),
            )
            next_case_status = (
                CaseStatus.NEEDS_NEW_CONFIRMATION
                if case_row["status"] == CaseStatus.NEEDS_NEW_CONFIRMATION
                else CaseStatus.AWAITING_REVIEW
            )
            conn.execute(
                "UPDATE cases SET active_proposal_id = ?, status = ?, updated_at = ? WHERE case_id = ?",
                (proposal_id, next_case_status, iso_now(current_time), case_id),
            )
            self._audit(
                conn,
                case_id=case_id,
                proposal_id=proposal_id,
                event_type="proposal_created",
                actor_role=Role.AGENT,
                reason=reason,
                details={"version": next_version, "refund_cents": refund_cents, "terms_hash": terms_hash},
                now=current_time,
            )
            lines = "; ".join(f"{p.old_title} for {p.new_title}" for p in authoritative_pairs)
            self._message(
                conn, case_id=case_id, proposal_id=proposal_id, kind="proposal", now=current_time,
                text=(f"Proposed exchange {next_version} for order {order_row['order_id']}: {lines}. "
                      f"{self._settlement_text(refund_cents, order_row['payment_masked'])} "
                      "Please confirm to continue; a supervisor must also approve before anything changes."),
            )
            row = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone()
            return self._proposal_to_dict(row)

    def record_decision(
        self,
        *,
        case_id: str,
        proposal_id: str,
        proposal_version: int,
        terms_hash: str,
        actor_role: Role,
        actor_id: str,
        decision: DecisionKind,
        reason: str = "",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Record a role-checked customer or supervisor decision for an immutable proposal version."""
        self._require_writable()
        if decision in (DecisionKind.CUSTOMER_CONFIRM, DecisionKind.CUSTOMER_DECLINE):
            if actor_role != Role.CUSTOMER:
                raise DomainGuardError(
                    "forbidden_role",
                    f"Role {actor_role} cannot submit {decision}",
                    403,
                )
        elif decision in (DecisionKind.SUPERVISOR_APPROVE, DecisionKind.SUPERVISOR_REJECT):
            if actor_role != Role.SUPERVISOR:
                raise DomainGuardError(
                    "forbidden_role",
                    f"Role {actor_role} cannot submit {decision}",
                    403,
                )

        expired_error: DomainGuardError | None = None
        with self._tx(immediate=True) as conn:
            self._lock_case(conn, case_id)
            prop = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?" + self._fu, (proposal_id,)
            ).fetchone()
            # Sampled after the lock wait: a clock read before it could approve a quote that expired while queued.
            current_time = now or utc_now()
            if prop is None:
                raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
            if prop["case_id"] != case_id:
                raise DomainGuardError(
                    "cross_case_mismatch",
                    f"Proposal {proposal_id} belongs to case {prop['case_id']}, not {case_id}",
                    403,
                )
            if int(prop["version"]) != proposal_version or prop["terms_hash"] != terms_hash:
                raise DomainGuardError(
                    "stale_proposal_version",
                    f"Proposal version/terms mismatch for {proposal_id}",
                    409,
                )
            if prop["status"] in (
                ProposalStatus.COMMITTED,
                ProposalStatus.BLOCKED,
                ProposalStatus.REJECTED,
                ProposalStatus.EXPIRED,
                ProposalStatus.SUPERSEDED,
            ):
                raise DomainGuardError(
                    "proposal_not_actionable",
                    f"Proposal {proposal_id} is {prop['status']} and cannot be decided",
                    409,
                )

            if datetime.fromisoformat(prop["expires_at"]) <= current_time:
                self._close_quote(conn, case_id=case_id, proposal_id=proposal_id, now=current_time, actor_role=actor_role,
                                  event_type="proposal_expired", reason="Proposal expired before decision")
                expired_error = DomainGuardError("proposal_expired", f"Proposal {proposal_id} has expired", 409)
            else:
                if decision in (DecisionKind.SUPERVISOR_APPROVE, DecisionKind.SUPERVISOR_REJECT):
                    cust_confirm = conn.execute(
                        "SELECT 1 FROM approval_decisions WHERE proposal_id = ? AND decision = ?",
                        (proposal_id, DecisionKind.CUSTOMER_CONFIRM),
                    ).fetchone()
                    if cust_confirm is None and decision == DecisionKind.SUPERVISOR_APPROVE:
                        raise DomainGuardError(
                            "missing_customer_confirmation",
                            "Customer must confirm exact proposal terms before supervisor approval",
                            409,
                        )

                existing = conn.execute(
                    "SELECT 1 FROM approval_decisions WHERE proposal_id = ? AND decision = ?",
                    (proposal_id, decision),
                ).fetchone()
                if existing is not None:
                    raise DomainGuardError(
                        "duplicate_decision",
                        f"Decision {decision} already recorded for {proposal_id}",
                        409,
                    )

                # Approval is the promise of the units: it is recorded only after every unit is held. A refused approval
                # leaves no decision behind, so the ledger never shows an approval for a quote that was never promised.
                refusal: DomainGuardError | None = None
                if decision == DecisionKind.SUPERVISOR_APPROVE:
                    try:
                        # Everything the approval writes carries the time the hold was taken, after the lock wait.
                        current_time = self._reserve_stock(conn, prop, now)
                    except StockLostError as lost:
                        current_time = lost.at
                        # A unit that is gone for good never returns to this quote, so the quote is closed for a new plan;
                        # a unit that another approval merely holds can free up, so that refusal leaves the quote retryable.
                        refusal = lost
                        self._close_quote(conn, case_id=case_id, proposal_id=proposal_id, now=current_time,
                                          actor_role=actor_role, event_type="proposal_stock_lost", reason=str(lost))
                    except QuoteExpiredError as late:
                        current_time = late.at
                        refusal = late
                        self._close_quote(conn, case_id=case_id, proposal_id=proposal_id, now=current_time,
                                          actor_role=actor_role, event_type="proposal_expired",
                                          reason="Proposal expired while waiting for stock")
                expired_error = refusal

                if refusal is None:
                    conn.execute(
                        """
                        INSERT INTO approval_decisions (
                            decision_id, proposal_id, proposal_version, terms_hash,
                            case_id, actor_role, actor_id, decision, consumed, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (
                            f"dec_{uuid.uuid4().hex[:12]}",
                            proposal_id,
                            proposal_version,
                            terms_hash,
                            case_id,
                            actor_role,
                            actor_id,
                            decision,
                            iso_now(current_time),
                        ),
                    )


                if decision in (DecisionKind.CUSTOMER_DECLINE, DecisionKind.SUPERVISOR_REJECT):
                    handoff_reason = reason or f"Declined by {actor_role}"
                    conn.execute(
                        "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                        (ProposalStatus.REJECTED, proposal_id),
                    )
                    conn.execute(
                        "UPDATE cases SET status = ?, handoff_reason = ?, updated_at = ? WHERE case_id = ?",
                        (CaseStatus.MANUAL_HANDOFF, handoff_reason, iso_now(current_time), case_id),
                    )
                    self._audit(
                        conn,
                        case_id=case_id,
                        proposal_id=proposal_id,
                        event_type="manual_handoff",
                        actor_role=actor_role,
                        reason=handoff_reason,
                        details={"decision": decision},
                        now=current_time,
                    )
                    self._handoff_notice(conn, case_id=case_id, proposal_id=proposal_id, now=current_time)
                elif decision == DecisionKind.CUSTOMER_CONFIRM:
                    conn.execute(
                        "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                        (ProposalStatus.AWAITING_SUPERVISOR, proposal_id),
                    )
                    conn.execute(
                        "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                        (CaseStatus.AWAITING_REVIEW, iso_now(current_time), case_id),
                    )
                    self._audit(
                        conn,
                        case_id=case_id,
                        proposal_id=proposal_id,
                        event_type="customer_confirmed",
                        actor_role=actor_role,
                        reason=reason or "Customer confirmed exact proposal terms",
                        now=current_time,
                    )
                elif decision == DecisionKind.SUPERVISOR_APPROVE and refusal is None:
                    conn.execute(
                        "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                        (ProposalStatus.APPROVED, proposal_id),
                    )
                    self._audit(
                        conn,
                        case_id=case_id,
                        proposal_id=proposal_id,
                        event_type="supervisor_approved",
                        actor_role=actor_role,
                        reason=reason or "Supervisor approved exact proposal terms",
                        now=current_time,
                    )

                updated = conn.execute(
                    "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
                ).fetchone()
                result = self._proposal_to_dict(updated)

        if decision == DecisionKind.SUPERVISOR_APPROVE and result["status"] == ProposalStatus.APPROVED:
            self.metrics.proposal_approved()
        if expired_error is not None:
            raise expired_error
        return result

    def commit_exchange(self, **kwargs: Any) -> CommitResult:
        """Run the commit, then count it after its transaction ended, so a rolled-back attempt is no outcome."""
        try:
            result = self._commit_exchange(**kwargs)
        except DomainGuardError as exc:
            self.metrics.commit_attempt("error", exc.code)
            raise
        if result.committed and not result.idempotent_replay:
            self.metrics.commit_attempt("committed", "", self._approval_age_seconds(result, kwargs.get("now")))
        elif result.committed:
            self.metrics.commit_attempt("replayed", "")
        else:
            self.metrics.commit_attempt("blocked", str(result.details.get("reason_code", "")))
        return result

    def _approval_age_seconds(self, result: CommitResult, now: datetime | None) -> float | None:
        if result.receipt is None:
            return None
        with self._tx() as conn:
            row = conn.execute(
                "SELECT d.created_at FROM approval_decisions d JOIN receipts r ON r.proposal_id = d.proposal_id "
                "WHERE r.receipt_id = ? AND d.decision = ?",
                (result.receipt.receipt_id, DecisionKind.SUPERVISOR_APPROVE),
            ).fetchone()
        if row is None:
            return None
        return ((now or utc_now()) - datetime.fromisoformat(row["created_at"])).total_seconds()

    def _commit_exchange(
        self,
        *,
        case_id: str,
        proposal_id: str,
        proposal_version: int,
        terms_hash: str,
        actor_role: Role,
        idempotency_key: str,
        now: datetime | None = None,
    ) -> CommitResult:
        """Atomically revalidate current state, mutate order once, consume approvals, and issue receipt."""
        self._require_writable()
        if actor_role not in (Role.SYSTEM_COMMIT, Role.SUPERVISOR):
            raise DomainGuardError(
                "forbidden_writer",
                f"Role {actor_role} is not permitted to invoke the order writer",
                403,
            )

        with self._tx(immediate=True) as conn:
            # Lock order is case, proposal, order, then variants by id, in every writer, so no two commits can deadlock.
            self._lock_case(conn, case_id)
            prop = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?" + self._fu, (proposal_id,)
            ).fetchone()
            if prop is None:
                raise DomainGuardError("proposal_not_found", f"Proposal {proposal_id} not found", 404)
            if prop["case_id"] != case_id:
                raise DomainGuardError(
                    "cross_case_mismatch",
                    f"Proposal {proposal_id} belongs to case {prop['case_id']}, not {case_id}",
                    403,
                )

            case_row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            order_row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?" + self._fu, (prop["order_id"],)
            ).fetchone()
            pairs = [ItemPair(**p) for p in json.loads(prop["item_pairs_json"])]
            needed_by: dict[str, int] = {}
            for pair in pairs:
                needed_by[pair.new_item_id] = needed_by.get(pair.new_item_id, 0) + 1
            current_time = now or utc_now()

            def block_commit(
                reason_code: str,
                message: str,
                next_case_status: CaseStatus | None,
                mark_prop_blocked: bool = True,
            ) -> CommitResult:
                is_active = case_row is not None and case_row["active_proposal_id"] == proposal_id
                is_terminal = case_row is not None and case_row["status"] in (
                    CaseStatus.COMPLETED,
                    CaseStatus.MANUAL_HANDOFF,
                )
                if (
                    mark_prop_blocked
                    and is_active
                    and not is_terminal
                    and prop["status"]
                    not in (
                        ProposalStatus.COMMITTED,
                        ProposalStatus.REJECTED,
                        ProposalStatus.EXPIRED,
                        ProposalStatus.SUPERSEDED,
                    )
                ):
                    conn.execute(
                        "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                        (ProposalStatus.BLOCKED, proposal_id),
                    )
                if next_case_status is not None and is_active and not is_terminal:
                    conn.execute(
                        "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                        (next_case_status, iso_now(current_time), case_id),
                    )
                    if next_case_status == CaseStatus.MANUAL_HANDOFF:
                        self._handoff_notice(conn, case_id=case_id, proposal_id=proposal_id, now=current_time)
                self._audit(
                    conn,
                    case_id=case_id,
                    proposal_id=proposal_id,
                    event_type="blocked",
                    actor_role=actor_role,
                    reason=message,
                    details={"reason_code": reason_code, "proposal_version": prop["version"]},
                    now=current_time,
                )
                return CommitResult(
                    committed=False,
                    blocked_reason=message,
                    order_status=order_row["status"] if order_row else None,
                    details={"reason_code": reason_code},
                )

            # Validate exact proposal version & terms hash BEFORE receipt recovery.
            if int(prop["version"]) != proposal_version or prop["terms_hash"] != terms_hash:
                return block_commit(
                    "stale_proposal_version",
                    f"Stale proposal version or terms hash for {proposal_id}",
                    None,
                    mark_prop_blocked=False,
                )

            # Scoped idempotent receipt recovery for authorized retries of this exact proposal.
            existing_by_prop = conn.execute(
                "SELECT * FROM receipts WHERE case_id = ? AND proposal_id = ? AND proposal_version = ?",
                (case_id, proposal_id, proposal_version),
            ).fetchone()
            if existing_by_prop is not None:
                return CommitResult(
                    committed=True,
                    idempotent_replay=True,
                    receipt=self._receipt_from_row(existing_by_prop),
                    order_status=order_row["status"] if order_row else None,
                )

            existing_by_key = conn.execute(
                "SELECT * FROM receipts WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing_by_key is not None:
                raise DomainGuardError(
                    "idempotency_conflict",
                    "Idempotency key belongs to another case or proposal",
                    409,
                )

            if prop["status"] in (
                ProposalStatus.REJECTED,
                ProposalStatus.EXPIRED,
                ProposalStatus.SUPERSEDED,
                ProposalStatus.BLOCKED,
            ):
                return block_commit(
                    f"proposal_{prop['status']}",
                    f"Proposal {proposal_id} is {prop['status']} and cannot commit",
                    None,
                    mark_prop_blocked=False,
                )

            if case_row is None or case_row["status"] in (CaseStatus.COMPLETED, CaseStatus.MANUAL_HANDOFF):
                return block_commit(
                    "case_terminal",
                    f"Case {case_id} is terminal and cannot commit",
                    None,
                    mark_prop_blocked=False,
                )

            if case_row["active_proposal_id"] != proposal_id:
                return block_commit(
                    "not_active_proposal",
                    f"Proposal {proposal_id} is not the active proposal for {case_id}",
                    None,
                    mark_prop_blocked=False,
                )

            def expired_result() -> CommitResult:
                is_active = case_row is not None and case_row["active_proposal_id"] == proposal_id
                is_terminal = case_row is not None and case_row["status"] in (
                    CaseStatus.COMPLETED,
                    CaseStatus.MANUAL_HANDOFF,
                )
                if is_active and not is_terminal:
                    conn.execute(
                        "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                        (ProposalStatus.EXPIRED, proposal_id),
                    )
                return block_commit(
                    "proposal_expired",
                    f"Proposal {proposal_id} expired at {prop['expires_at']}",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                    mark_prop_blocked=False,
                )

            if datetime.fromisoformat(prop["expires_at"]) <= current_time:
                return expired_result()

            if prop["status"] != ProposalStatus.APPROVED:
                return block_commit(
                    "proposal_not_approved",
                    f"Proposal {proposal_id} status is {prop['status']}, expected approved",
                    None,
                    mark_prop_blocked=False,
                )

            decisions = {
                r["decision"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM approval_decisions WHERE proposal_id = ?", (proposal_id,)
                ).fetchall()
            }
            cust_dec = decisions.get(DecisionKind.CUSTOMER_CONFIRM)
            sup_dec = decisions.get(DecisionKind.SUPERVISOR_APPROVE)
            if not cust_dec or not sup_dec:
                return block_commit(
                    "missing_approvals",
                    "Both unconsumed customer confirmation and supervisor approval are required",
                    None,
                    mark_prop_blocked=False,
                )
            if cust_dec["consumed"] == 1 or sup_dec["consumed"] == 1:
                return block_commit(
                    "approvals_already_consumed",
                    "Approval decisions were already consumed",
                    None,
                    mark_prop_blocked=False,
                )
            if cust_dec["terms_hash"] != terms_hash or sup_dec["terms_hash"] != terms_hash:
                return block_commit(
                    "decision_terms_mismatch",
                    "Approval decisions do not match current proposal terms",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                )

            if order_row is None:
                return block_commit("order_not_found", "Order not found", CaseStatus.MANUAL_HANDOFF)
            if order_row["customer_id"] != prop["customer_id"]:
                return block_commit(
                    "customer_mismatch",
                    "Order customer does not match proposal customer",
                    CaseStatus.MANUAL_HANDOFF,
                )
            if order_row["status"] != "delivered":
                return block_commit(
                    "order_not_delivered",
                    f"Order status is {order_row['status']}, expected delivered",
                    CaseStatus.MANUAL_HANDOFF,
                )
            if int(order_row["version"]) != int(prop["expected_order_version"]):
                return block_commit(
                    "order_version_changed",
                    f"Order version changed from {prop['expected_order_version']} to {order_row['version']}",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                )
            if order_row["payment_method_id"] != prop["payment_method_id"]:
                return block_commit(
                    "payment_method_changed",
                    "Order payment method changed after proposal",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                )
            if prop["policy_version"] != POLICY_VERSION:
                return block_commit(
                    "policy_version_mismatch",
                    f"Policy version {prop['policy_version']} is stale",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                )

            # Variants are locked only for a commit that can still succeed, so retries, stale terms and refused
            # proposals above never wait behind unrelated stock writes.
            variants: dict[str, Any] = {}
            for variant_id in sorted(needed_by):
                variants[variant_id] = conn.execute(
                    "SELECT * FROM catalog_variants WHERE variant_id = ?" + self._fu, (variant_id,)
                ).fetchone()
            # Sampled again once every lock is held, so expiry is judged at the moment the write can happen.
            current_time = now or utc_now()
            if datetime.fromisoformat(prop["expires_at"]) <= current_time:
                return expired_result()

            order_items = {
                r["item_id"]: dict(r)
                for r in conn.execute(
                    "SELECT * FROM order_items WHERE order_id = ?", (order_row["order_id"],)
                ).fetchall()
            }
            seen_old: set[str] = set()
            free_units: dict[str, int] = {}
            recomputed_old = 0
            recomputed_new = 0
            for pair in pairs:
                if pair.old_item_id in seen_old:
                    return block_commit(
                        "duplicate_order_item",
                        f"Duplicate item {pair.old_item_id} in proposal",
                        CaseStatus.MANUAL_HANDOFF,
                    )
                seen_old.add(pair.old_item_id)
                if pair.old_item_id not in order_items:
                    return block_commit(
                        "order_item_missing",
                        f"Original item {pair.old_item_id} missing from order",
                        CaseStatus.MANUAL_HANDOFF,
                    )
                variant = variants[pair.new_item_id]
                needed = needed_by[pair.new_item_id]
                if variant is not None and pair.new_item_id not in free_units:
                    # An approval that reserved its units needs only physical stock; one without a reservation
                    # (approved before reservations existed) may not take units another approval holds.
                    holds_own = conn.execute(
                        "SELECT 1 FROM stock_reservations WHERE proposal_id = ? AND variant_id = ? AND status = 'active'",
                        (proposal_id, pair.new_item_id),
                    ).fetchone() is not None
                    held = 0 if holds_own else self._held_by_others(conn, pair.new_item_id, proposal_id, current_time)
                    free_units[pair.new_item_id] = int(variant["stock_qty"]) - held
                if variant is None or variant["available"] != 1 or free_units[pair.new_item_id] < needed:
                    title = variant["title"] if variant else pair.new_title
                    return block_commit(
                        "variant_unavailable",
                        f"Replacement variant {pair.new_item_id} ({title}) became unavailable after approval",
                        CaseStatus.NEEDS_NEW_CONFIRMATION,
                    )
                if int(variant["price_cents"]) != pair.new_price_cents:
                    return block_commit(
                        "variant_price_changed",
                        f"Replacement variant {pair.new_item_id} price changed",
                        CaseStatus.NEEDS_NEW_CONFIRMATION,
                    )
                recomputed_old += int(order_items[pair.old_item_id]["price_cents"])
                recomputed_new += int(variant["price_cents"])

            if recomputed_old - recomputed_new != int(prop["refund_cents"]):
                return block_commit(
                    "quote_mismatch",
                    "Recomputed refund amount differs from approved proposal",
                    CaseStatus.NEEDS_NEW_CONFIRMATION,
                )

            # Decrement inside the commit so the stock check above and the unit it takes are one atomic step. The guard
            # in the WHERE clause refuses to go below zero even if a future path skips the check.
            for pair in pairs:
                taken = conn.execute(
                    """
                    UPDATE catalog_variants
                    SET stock_qty = stock_qty - 1, available = CASE WHEN stock_qty - 1 > 0 THEN 1 ELSE 0 END
                    WHERE variant_id = ? AND stock_qty >= 1
                    """,
                    (pair.new_item_id,),
                ).rowcount
                if taken != 1:
                    raise DomainGuardError("variant_unavailable", f"Replacement variant {pair.new_item_id} sold out", 409)
            conn.execute(
                "UPDATE stock_reservations SET status = 'committed' WHERE proposal_id = ? AND status = 'active'",
                (proposal_id,),
            )
            conn.execute(
                """
                UPDATE orders
                SET status = 'exchange requested', version = version + 1, updated_at = ?
                WHERE order_id = ? AND version = ?
                """,
                (iso_now(current_time), order_row["order_id"], int(order_row["version"])),
            )
            conn.execute(
                "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                (ProposalStatus.COMMITTED, proposal_id),
            )
            conn.execute(
                "UPDATE approval_decisions SET consumed = 1 WHERE proposal_id = ?",
                (proposal_id,),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                (CaseStatus.COMPLETED, iso_now(current_time), case_id),
            )
            receipt_id = f"rcpt_{uuid.uuid4().hex[:12]}"
            # The key's unique index is the arbiter: when a commit of another case took the key first, this insert is a
            # no-op and the exception rolls back the stock decrement above with it.
            inserted = conn.execute(
                """
                INSERT INTO receipts (
                    receipt_id, case_id, order_id, proposal_id, proposal_version,
                    refund_cents, payment_masked, idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (idempotency_key) DO NOTHING
                """,
                (
                    receipt_id,
                    case_id,
                    order_row["order_id"],
                    proposal_id,
                    int(prop["version"]),
                    int(prop["refund_cents"]),
                    prop["payment_masked"],
                    idempotency_key,
                    iso_now(current_time),
                ),
            ).rowcount
            if inserted != 1:
                raise DomainGuardError("idempotency_conflict", "Idempotency key belongs to another case or proposal", 409)
            self._audit(
                conn,
                case_id=case_id,
                proposal_id=proposal_id,
                event_type="committed",
                actor_role=actor_role,
                reason="Exchange committed after full revalidation",
                details={
                    "receipt_id": receipt_id,
                    "refund_cents": int(prop["refund_cents"]),
                    "proposal_version": int(prop["version"]),
                },
                now=current_time,
            )
            self._message(
                conn, case_id=case_id, proposal_id=proposal_id, kind="receipt", now=current_time,
                text=(f"Your exchange for order {order_row['order_id']} is requested. "
                      f"{self._settlement_text(int(prop['refund_cents']), prop['payment_masked'])}"),
            )
            receipt_row = conn.execute(
                "SELECT * FROM receipts WHERE receipt_id = ?", (receipt_id,)
            ).fetchone()
            return CommitResult(
                committed=True,
                idempotent_replay=False,
                receipt=self._receipt_from_row(receipt_row),
                order_status="exchange requested",
            )

    def transition_to_handoff(
        self, *, case_id: str, reason: str, expected_active_proposal_id: str | None = None
    ) -> bool:
        """Move a case to handoff only if the caller's proposal remains current."""
        self._require_writable()
        with self._tx(immediate=True) as conn:
            row = conn.execute("SELECT status, active_proposal_id FROM cases WHERE case_id = ?" + self._fu, (case_id,)).fetchone()
            if (row is None or row["status"] in (CaseStatus.COMPLETED, CaseStatus.MANUAL_HANDOFF)
                    or row["active_proposal_id"] != expected_active_proposal_id):
                return False
            if expected_active_proposal_id is not None:
                active = conn.execute("SELECT status FROM proposals WHERE proposal_id = ?", (expected_active_proposal_id,)).fetchone()
                if not active or active["status"] not in (ProposalStatus.BLOCKED, ProposalStatus.EXPIRED):
                    return False
            conn.execute(
                "UPDATE cases SET status = ?, handoff_reason = ?, updated_at = ? WHERE case_id = ?",
                (CaseStatus.MANUAL_HANDOFF, reason, iso_now(), case_id),
            )
            self._audit(
                conn,
                case_id=case_id,
                proposal_id=None,
                event_type="manual_handoff",
                actor_role=Role.AGENT,
                reason=reason,
            )
            self._handoff_notice(conn, case_id=case_id, proposal_id=None)
            return True

    def claim_case_start(self, *, case_id: str) -> dict[str, Any]:
        """Atomically check whether a case can start or already has an active/terminal state."""
        self._require_writable()
        with self._tx(immediate=True) as conn:
            case_row = conn.execute("SELECT * FROM cases WHERE case_id = ?" + self._fu, (case_id,)).fetchone()
            if case_row is None:
                raise DomainGuardError("case_not_found", f"Case {case_id} not found", 404)
            status = case_row["status"]
            if status == CaseStatus.COMPLETED:
                rcpt = conn.execute("SELECT receipt_id FROM receipts WHERE case_id = ?", (case_id,)).fetchone()
                return {"action": "completed", "receipt_id": rcpt["receipt_id"] if rcpt else None}
            if status == CaseStatus.MANUAL_HANDOFF:
                return {"action": "manual_handoff", "handoff_reason": case_row["handoff_reason"]}
            if case_row["active_proposal_id"]:
                active = conn.execute(
                    "SELECT proposal_id, version, status FROM proposals WHERE proposal_id = ?",
                    (case_row["active_proposal_id"],),
                ).fetchone()
                if active and active["status"] in (
                    ProposalStatus.AWAITING_CUSTOMER,
                    ProposalStatus.AWAITING_SUPERVISOR,
                    ProposalStatus.APPROVED,
                ):
                    return {
                        "action": "already_active",
                        "active_proposal_id": active["proposal_id"],
                        "active_proposal_version": int(active["version"]),
                    }
            return {
                "action": "start",
                "customer_id": case_row["customer_id"],
                "order_id": case_row["order_id"],
            }

    def record_trace_span(self, **span: Any) -> None:
        self.record_trace_spans([span])

    def record_trace_spans(self, spans: list[dict[str, Any]]) -> None:
        """Write a batch of spans in one transaction on the trace database."""
        if self.read_only or not spans:
            return
        conn = self._connect_traces()
        assert conn is not None
        try:
            conn.execute("BEGIN" if self.postgres else "BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    """
                    INSERT INTO trace_spans (
                        span_id, case_id, trace_id, parent_span_id, name, duration_ms, attributes_json, status, created_at
                    ) VALUES (:span_id, :case_id, :trace_id, :parent_span_id, :name, :duration_ms,
                              :attributes_json, :status, :created_at)
                    ON CONFLICT (span_id) DO NOTHING
                    """,
                    spans,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def ping(self) -> None:
        """Raise when the database cannot be opened and read; readiness probes call this, not a case lookup."""
        conn = self._connect()
        try:
            conn.execute("SELECT 1 FROM cases LIMIT 1").fetchall()
        finally:
            conn.close()

    def case_exists(self, case_id: str) -> bool:
        """Identifier-only lookup, so tracing a failed write never loads a case's history."""
        conn = self._connect()
        try:
            return conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone() is not None
        finally:
            conn.close()

    def get_trace_spans(self, case_id: str) -> list[dict[str, Any]]:
        # Spans written before the trace database existed stay in the main file; they read first.
        rows: list[Any] = []
        # On Postgres both connections reach the one table, so reading it twice would repeat every span.
        for connect in (self._connect,) if self.postgres else (self._connect, self._connect_traces):
            conn = connect()
            if conn is None:
                continue
            try:
                rows += conn.execute(
                    "SELECT * FROM trace_spans WHERE case_id = ? ORDER BY created_at ASC", (case_id,)
                ).fetchall()
            finally:
                conn.close()
        return [
            {
                "name": r["name"],
                "trace_id": r["trace_id"],
                "span_id": r["span_id"],
                "parent_span_id": r["parent_span_id"],
                "duration_ms": r["duration_ms"],
                "attributes": json.loads(r["attributes_json"]),
                "status": r["status"],
            }
            for r in rows
        ]

    def get_case_bundle(self, case_id: str) -> dict[str, Any]:
        """Return full persisted case state: case, customer, order, items, proposals, decisions, receipt, audits."""
        conn = self._connect()
        try:
            case_row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if case_row is None:
                raise DomainGuardError("case_not_found", f"Case {case_id} not found", 404)
            customer = dict(
                conn.execute(
                    "SELECT * FROM customers WHERE customer_id = ?", (case_row["customer_id"],)
                ).fetchone()
            )
            order = dict(
                conn.execute(
                    "SELECT * FROM orders WHERE order_id = ?", (case_row["order_id"],)
                ).fetchone()
            )
            order_items = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM order_items WHERE order_id = ?", (order["order_id"],)
                ).fetchall()
            ]
            proposals = [
                self._proposal_to_dict(r)
                for r in conn.execute(
                    "SELECT * FROM proposals WHERE case_id = ? ORDER BY version ASC", (case_id,)
                ).fetchall()
            ]
            decisions = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM approval_decisions WHERE case_id = ? ORDER BY created_at ASC",
                    (case_id,),
                ).fetchall()
            ]
            receipt_row = conn.execute(
                "SELECT * FROM receipts WHERE case_id = ?", (case_id,)
            ).fetchone()
            audits = [
                {**dict(r), "details": json.loads(r["details_json"])}
                for r in conn.execute(
                    "SELECT * FROM audit_events WHERE case_id = ? ORDER BY created_at ASC",
                    (case_id,),
                ).fetchall()
            ]
            try:
                messages = [
                    dict(r) for r in conn.execute(
                        "SELECT message_id, proposal_id, kind, text, created_at FROM customer_messages "
                        f"WHERE case_id = ? ORDER BY created_at ASC, {self._insertion_order} ASC", (case_id,),
                    ).fetchall()
                ]
            except sqlite3.OperationalError as exc:
                # Only a read-only snapshot taken before this table existed has no messages; it is never migrated.
                # Any other failure must surface rather than look like an empty conversation.
                if not (self.read_only and "no such table: customer_messages" in str(exc)):
                    raise
                messages = []
            return {
                "customer_messages": messages,
                "case": dict(case_row),
                "customer": customer,
                "order": order,
                "order_items": order_items,
                "proposals": proposals,
                "decisions": decisions,
                "receipt": self._receipt_from_row(receipt_row).__dict__ if receipt_row else None,
                "audit_events": audits,
            }
        finally:
            conn.close()

    def list_cases(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM cases ORDER BY updated_at DESC, case_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _proposal_to_dict(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["item_pairs"] = json.loads(d.pop("item_pairs_json"))
        return d

    @staticmethod
    def _receipt_from_row(row: Any) -> Receipt:
        return Receipt(
            receipt_id=row["receipt_id"],
            case_id=row["case_id"],
            order_id=row["order_id"],
            proposal_id=row["proposal_id"],
            proposal_version=int(row["proposal_version"]),
            refund_cents=int(row["refund_cents"]),
            payment_masked=row["payment_masked"],
            idempotency_key=row["idempotency_key"],
            created_at=row["created_at"],
        )
