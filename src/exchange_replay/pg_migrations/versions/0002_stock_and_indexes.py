"""Stock quantity and per-case indexes, the Postgres form of SQLite migration 2.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE catalog_variants ADD COLUMN stock_qty INTEGER NOT NULL DEFAULT 0 CHECK (stock_qty >= 0)")
    op.execute("UPDATE catalog_variants SET stock_qty = available")
    for table, index in (
        ("proposals", "idx_proposals_case_created"),
        ("approval_decisions", "idx_decisions_case_created"),
        ("receipts", "idx_receipts_case_created"),
        ("audit_events", "idx_audit_case_created"),
        ("customer_messages", "idx_messages_case_created"),
        ("trace_spans", "idx_trace_case_created"),
    ):
        op.execute(f"CREATE INDEX {index} ON {table} (case_id, created_at)")
