# Supervisor Runbook (One-Page)

## Queue States

- **Awaiting Review**: Customer confirmed exact terms; verify original vs. replacement items, masked payment method, and simulated refund before clicking **Supervisor Approve**.
- **Needs New Confirmation**: Server blocked a previously approved proposal (e.g., stock sold out after approval). Review the side-by-side V1 vs. V2 diff; V1 buttons are disabled and rejected server-side. Obtain fresh customer confirmation before approving V2.
- **Manual Handoff**: Customer declined, supervisor rejected, or agent hit step budget. Order remains `delivered` with zero writes; handle manually outside the automated flow.
- **Completed**: Order updated once to `exchange requested` with a committed audit event and unique receipt.

## Rollback to Read-Only

If unexpected blocks or stock drift occur in a pilot:
1. Stop invoking `/api/cases/{case_id}/commit` or `/resume` (or set `EXCHANGE_REPLAY_READ_ONLY=1` at the gateway).
2. Keep the read-only MCP server active for customer/order lookups.
3. Route all open `awaiting_review` and `needs_new_confirmation` cases to **Manual Handoff**.

## Audit & Trace Inspection

- View persisted audit events (`proposal_created`, `customer_confirmed`, `supervisor_approved`, `blocked`, `committed`) in the case detail view.
- Export redacted OpenTelemetry traces via `GET /api/cases/{case_id}/trace` (payment references masked; customer email/ZIP and secrets redacted).

## What to Measure in a Pilot

- **Stale-block rate**: fraction of approved proposals blocked at commit due to inventory or price drift.
- **Supervisor touches per completed exchange**: baseline 1 touch; 2 touches when a stale-approval recovery occurs.
- **Unnecessary escalation rate**: cases sent to `manual_handoff` where valid in-stock alternatives existed.
