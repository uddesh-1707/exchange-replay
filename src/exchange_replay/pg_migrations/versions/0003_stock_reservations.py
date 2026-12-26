"""Stock reservations held from supervisor approval until commit or expiry, the form of SQLite migration 3.

Revision ID: 0003
Revises: 0002
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """CREATE TABLE stock_reservations (
            reservation_id TEXT PRIMARY KEY, proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
            variant_id TEXT NOT NULL REFERENCES catalog_variants(variant_id), qty INTEGER NOT NULL CHECK (qty > 0),
            status TEXT NOT NULL CHECK (status IN ('active', 'committed', 'released', 'expired')),
            created_at TEXT NOT NULL, expires_at TEXT NOT NULL, UNIQUE (proposal_id, variant_id))"""
    )
    op.execute("CREATE INDEX idx_reservations_variant_status ON stock_reservations (variant_id, status)")
