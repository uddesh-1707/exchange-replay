# Reviewer Walkthrough — Case 0 Stale-Approval Replay

## 1. Start a Disposable No-Key Replay

Set an isolated data directory so a fresh replay never collides with prior runs:
```bash
EXCHANGE_REPLAY_DATA_DIR=/tmp/exchange_replay_demo uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/?case_id=case_0` and click **Start Case Replay** (or `POST /api/cases/case_0/start` with `X-Capability-Token: cap_supervisor_local`).

## 2. V1 ($16.63) Approved, Then Stock Changes

- The agent invokes read-only MCP tools (`mcp.find_customer`, `mcp.get_order`, `mcp.get_policy_rules`, `mcp.search_catalog`) to inspect `cust_case0_mei` and delivered order `W2611340` ($272.33 keyboard + $262.47 thermostat).
- Preferred RGB keyboard is out of stock; the agent proposes **V1** (no-backlight keyboard $269.16 + Google Home thermostat $249.01 = **$16.63** simulated refund).
- Confirm V1 as customer (`cap_customer_local`) and approve V1 as supervisor (`cap_supervisor_local`).
- Click **Demo Fault: Sell Out No-Backlight** (`cap_demo_fault_local`) to simulate inventory dropping after approval.
- Click **Run Server Commit / Resume**. The server revalidates stock inside SQLite `BEGIN IMMEDIATE`, **blocks V1** with zero writes (`order.status == "delivered"`), records a `blocked` audit event naming `var_kbd_no_backlight`, and proposes **V2** ($40.88 refund).

## 3. Restart While Awaiting Approval & Fresh V2 Confirmation

- You can restart the server while V2 is awaiting human approval; durable `SqliteSaver` checkpoints and SQLite state preserve V1 (blocked) and V2 (awaiting customer).
- The supervisor queue shows V1 and V2 side by side with V1 buttons disabled. Any direct API call against V1 is rejected with `409`.
- Confirm V2 as customer and approve V2 as supervisor, then click **Run Server Commit / Resume**.
- V2 commits once (`order.status == "exchange requested"`), writes one `committed` audit event, and issues one unique receipt.
- Resuming or retrying after a simulated post-commit crash returns the exact same receipt (`idempotent_replay=true`) without repeating the mutation.

## 4. Redacted Trace Continuity

Fetch `GET /api/cases/case_0/trace` to inspect persisted OpenTelemetry spans (`agent.gather_facts`, `mcp.find_customer`, `mcp.get_order`, `mcp.get_policy_rules`, `mcp.search_catalog`, `agent.prepare_proposal`, `server.commit_exchange`) across restarts, with payment references masked (`Visa •••• 4242`) and email/ZIP/secrets redacted.
