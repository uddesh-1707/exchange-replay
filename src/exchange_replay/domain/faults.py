"""Demo-only fault injection adapter (isolated from agent and core policy)."""

from __future__ import annotations

from exchange_replay.domain.db import ExchangeStore, iso_now
from exchange_replay.domain.models import DomainGuardError, Role


class DemoFaultAdapter:
    """Controlled demo-only fault switches for reproducing stale-approval and crash scenarios."""

    def __init__(self, store: ExchangeStore) -> None:
        self.store = store

    def set_variant_availability(
        self,
        *,
        variant_id: str,
        available: bool,
        actor_role: Role,
        case_id: str | None = None,
    ) -> dict[str, object]:
        """Toggle a catalog variant's availability to simulate post-approval stock change."""
        self.store._require_writable()
        if actor_role != Role.DEMO_FAULT:
            raise DomainGuardError(
                "forbidden_fault_role",
                f"Role {actor_role} cannot trigger demo fault controls",
                403,
            )
        with self.store._tx(immediate=True) as conn:
            if case_id:
                # Case first, like approval and commit: the audit row below takes a lock on the case, and taking it
                # after the variant lock would deadlock with a commit that holds the case and waits for the variant.
                self.store._lock_case(conn, case_id)
            row = conn.execute(
                "SELECT * FROM catalog_variants WHERE variant_id = ?", (variant_id,)
            ).fetchone()
            if row is None:
                raise DomainGuardError("variant_not_found", f"Variant {variant_id} not found", 404)
            conn.execute(
                "UPDATE catalog_variants SET available = ?, stock_qty = CASE WHEN ? = 1 THEN (CASE WHEN stock_qty > 1 THEN stock_qty ELSE 1 END) ELSE 0 END "
                "WHERE variant_id = ?",
                (1 if available else 0, 1 if available else 0, variant_id),
            )
            if case_id:
                self.store._audit(
                    conn,
                    case_id=case_id,
                    proposal_id=None,
                    event_type="demo_stock_changed",
                    actor_role=Role.DEMO_FAULT,
                    reason=f"Demo fault set {variant_id} available={available}",
                    details={"variant_id": variant_id, "available": available, "at": iso_now()},
                )
        return {"variant_id": variant_id, "available": available}
