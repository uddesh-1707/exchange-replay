# Reviewer Walkthrough — Case 0 Stale-Approval Replay

## 1. Start the No-Key Replay

Run the local server:
```bash
uvicorn exchange_replay.api:app --port 8000
```
Open `http://127.0.0.1:8000/?case_id=case_0` and start Case 0 via `POST /api/cases/case_0/start`.

## 2. V1 ($16.63) Approved, Then Stock Changes

- The agent reads customer `cust_case0_mei`, delivered order `W2611340` ($272.33 keyboard + $262.47 thermostat), and catalog stock via read-only MCP tools.
- Preferred RGB keyboard is out of stock; the agent proposes **V1** (no-backlight keyboard $269.16 + Google Home thermostat $249.01 = **$16.63** simulated refund).
- Customer confirms V1 and supervisor approves V1.
- Click **Demo Fault: Sell Out No-Backlight** (`POST /api/demo/stock-fault`) to simulate inventory dropping after approval.
- Click **Run Server Commit / Resume** (`POST /api/cases/case_0/resume`). The server revalidates stock inside SQLite `BEGIN IMMEDIATE`, **blocks V1** with zero writes (`order.status == "delivered"`), and records a `blocked` audit event naming `var_kbd_no_backlight`.

## 3. Side-by-Side V1/V2 & Fresh Confirmation

- The agent re-reads stock and proposes **V2** (white-backlight keyboard $244.91 + Google Home thermostat $249.01 = **$40.88** simulated refund).
- The supervisor queue shows V1 and V2 side by side with V1 buttons disabled. Even if a stale tab submits V1, the server rejects it (`409`).
- Confirm V2 as customer and approve V2 as supervisor, then click **Run Server Commit / Resume**.
- V2 commits once (`order.status == "exchange requested"`), writes one `committed` audit event, and issues one unique receipt.
- Resuming or retrying after a simulated post-commit crash returns the original receipt (`idempotent_replay=true`) without repeating the mutation.

## 4. Redacted Trace Inspection

Fetch `GET /api/cases/case_0/trace` to inspect correlated OpenTelemetry spans (`agent.gather_facts`, `agent.prepare_proposal`, `server.commit_exchange`) with payment references masked (`Visa •••• 4242`) and email/ZIP/secrets redacted.
