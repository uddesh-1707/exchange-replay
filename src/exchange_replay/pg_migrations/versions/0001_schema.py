"""Initial schema, the Postgres form of SQLite migration 1.

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

STATEMENTS = [
    """CREATE TABLE customers (
        customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, email_masked TEXT NOT NULL, zip_code TEXT NOT NULL)""",
    """CREATE TABLE catalog_variants (
        variant_id TEXT PRIMARY KEY, product_id TEXT NOT NULL, category TEXT NOT NULL, title TEXT NOT NULL,
        attributes_json TEXT NOT NULL, price_cents INTEGER NOT NULL,
        available INTEGER NOT NULL CHECK (available IN (0, 1)))""",
    """CREATE TABLE orders (
        order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id), status TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1, payment_method_id TEXT NOT NULL, payment_masked TEXT NOT NULL,
        updated_at TEXT NOT NULL)""",
    """CREATE TABLE order_items (
        order_id TEXT NOT NULL REFERENCES orders(order_id), item_id TEXT NOT NULL,
        variant_id TEXT NOT NULL REFERENCES catalog_variants(variant_id), title TEXT NOT NULL,
        price_cents INTEGER NOT NULL, PRIMARY KEY (order_id, item_id))""",
    """CREATE TABLE cases (
        case_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
        order_id TEXT NOT NULL REFERENCES orders(order_id), status TEXT NOT NULL, active_proposal_id TEXT,
        handoff_reason TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE proposals (
        proposal_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id), version INTEGER NOT NULL,
        order_id TEXT NOT NULL REFERENCES orders(order_id), customer_id TEXT NOT NULL REFERENCES customers(customer_id),
        expected_order_version INTEGER NOT NULL, item_pairs_json TEXT NOT NULL, refund_cents INTEGER NOT NULL,
        payment_method_id TEXT NOT NULL, payment_masked TEXT NOT NULL, policy_version TEXT NOT NULL,
        terms_hash TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL, UNIQUE (case_id, version))""",
    """CREATE TABLE approval_decisions (
        decision_id TEXT PRIMARY KEY, proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
        proposal_version INTEGER NOT NULL, terms_hash TEXT NOT NULL, case_id TEXT NOT NULL REFERENCES cases(case_id),
        actor_role TEXT NOT NULL, actor_id TEXT NOT NULL, decision TEXT NOT NULL,
        consumed INTEGER NOT NULL DEFAULT 0 CHECK (consumed IN (0, 1)), created_at TEXT NOT NULL,
        UNIQUE (proposal_id, decision))""",
    """CREATE TABLE receipts (
        receipt_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id),
        order_id TEXT NOT NULL REFERENCES orders(order_id), proposal_id TEXT NOT NULL UNIQUE REFERENCES proposals(proposal_id),
        proposal_version INTEGER NOT NULL, refund_cents INTEGER NOT NULL, payment_masked TEXT NOT NULL,
        idempotency_key TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL)""",
    """CREATE TABLE audit_events (
        event_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id), proposal_id TEXT,
        event_type TEXT NOT NULL, actor_role TEXT NOT NULL, reason TEXT NOT NULL, details_json TEXT NOT NULL,
        created_at TEXT NOT NULL)""",
    # seq stands in for SQLite's rowid: it orders messages that share a timestamp by insertion.
    """CREATE TABLE customer_messages (
        message_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id), proposal_id TEXT,
        kind TEXT NOT NULL CHECK (kind IN ('proposal', 'receipt', 'handoff')), text TEXT NOT NULL,
        created_at TEXT NOT NULL, seq BIGSERIAL)""",
    """CREATE TABLE trace_spans (
        span_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, trace_id TEXT NOT NULL, parent_span_id TEXT,
        name TEXT NOT NULL, duration_ms DOUBLE PRECISION NOT NULL, attributes_json TEXT NOT NULL,
        status TEXT NOT NULL, created_at TEXT NOT NULL)""",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)
