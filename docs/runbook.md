# Supervisor Runbook (One-Page)

## Queue States

- **Open**: Case initialized; click **Start Case Replay** to run bounded MCP reads and prepare V1.
- **Awaiting Review**: Customer confirmed exact terms; verify original vs. replacement items, masked payment method, and simulated refund before clicking **Supervisor Approve**.
- **Needs New Confirmation**: Server blocked a previously approved proposal (e.g., stock sold out after approval). Review all proposal versions side by side; obsolete V1 buttons are disabled and rejected server-side. Obtain fresh customer confirmation before approving V2.
- **Manual Handoff**: Customer declined, supervisor rejected, or agent hit step budget. Order remains `delivered` with zero writes; handle manually outside the automated flow.
- **Completed**: Order updated once to `exchange requested` with a committed audit event and unique receipt.

## Rollback to Read-Only (Server-Enforced)

If unexpected blocks or stock drift occur in a pilot:
1. Restart or configure the server with `EXCHANGE_REPLAY_READ_ONLY=1`.
2. The API and HTML queue immediately reject all write, approval, start, resume, and demo-fault endpoints with `503 read_only_mode` and display the read-only rollback banner.
3. All `GET` endpoints and read-only MCP lookups remain available for audit and trace inspection while open cases are handled manually.

## Audit & Trace Inspection

- View persisted audit events (`proposal_created`, `customer_confirmed`, `supervisor_approved`, `blocked`, `committed`) in the case detail view.
- Export redacted OpenTelemetry traces via `GET /api/cases/{case_id}/trace` (persisted in SQLite across restarts; payment references masked; customer email/ZIP and secrets redacted).

## What to Measure in a Pilot

- **Stale-block rate**: fraction of approved proposals blocked at commit due to inventory or price drift.
- **Supervisor touches per completed exchange**: baseline 1 touch; 2 touches when a stale-approval recovery occurs.
- **Unnecessary escalation rate**: cases sent to `manual_handoff` where valid in-stock alternatives existed.
