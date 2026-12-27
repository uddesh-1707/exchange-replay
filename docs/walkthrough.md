# Reviewer Walkthrough — Case 0 Stale-Approval Replay

## 1. Start a Disposable No-Key Replay (Local or Compose)

Allocate a fresh temporary data directory so a new replay never collides with prior runs:
```bash
export EXCHANGE_REPLAY_DATA_DIR="$(mktemp -d)"
uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```
Stop the server with Ctrl+C. Run the same `uvicorn` command again in that shell to restart with the same data. Start a fresh replay by allocating a new directory.

Or via Docker Compose (bound to `127.0.0.1:8000`), use a unique project to isolate its volume:
```bash
EXR_COMPOSE_DIR="$(mktemp -d)"
export COMPOSE_PROJECT_NAME="exr$(basename "$EXR_COMPOSE_DIR" | tr -cd '[:alnum:]' | tr '[:upper:]' '[:lower:]')"
docker compose up --build
```
Restart with `docker compose up` in the same shell to reuse that volume. When finished, `docker compose down --volumes` removes only that project's volume; remove the empty temporary directory with `rmdir "$EXR_COMPOSE_DIR"`.
Open `http://127.0.0.1:8000/?case_id=case_0`, set your local capability token in the header (the value of `EXCHANGE_REPLAY_SUPERVISOR_TOKEN`), and click **Start the agent** (the page shows one primary button per step; the labels below are its buttons).

## 2. V1 ($16.63) Approved, Then Stock Changes

- The agent invokes read-only MCP tools (`mcp.find_customer`, `mcp.get_order`, `mcp.get_policy_rules`, `mcp.search_catalog`) to inspect customer `yusuf_rossi_9620` and delivered order `#W2378156` (five lines; the exchanged lines are keyboard `1151293680` at $272.33 and thermostat `4983901480` at $262.47). The start request carries the task's stated items and preferences.
- Preferred clicky full-size RGB keyboard `9025753381` is out of stock upstream; the agent proposes **V1** (no-backlight keyboard `7706410293` $269.16 + Google Assistant thermostat `7747408585` $249.01 = **$16.63** simulated refund).
- The queue titles each variant with its upstream options, such as keyboard `7706410293` (none, full size, clicky) and `6342039236` (white, full size, clicky), and shows the refund going to the masked Mastercard ending 2478.
- Confirm V1 as customer (the customer token) and approve V1 as supervisor (the supervisor token).
- Trigger **Sell out the keyboard** (the fault token, with `EXCHANGE_REPLAY_DEMO_ROUTES=1`) to simulate inventory dropping after approval.
- Click **Run the server commit**. The server revalidates stock inside one transaction (SQLite `BEGIN IMMEDIATE`, or Postgres row locks), **blocks V1** with zero writes (`order.status == "delivered"`), records a `blocked` audit event naming keyboard `7706410293`, and proposes **V2** ($40.88 refund).

## 3. Isolated V2 Decline Branch vs. Restart & Fresh V2 Commit

- **V2 Decline Branch:** In an isolated case, declining V2 as customer or rejecting as supervisor sends the case to `manual_handoff` with zero order writes.
- **Restart While Awaiting Approval:** Restarting the server while V2 is awaiting human confirmation preserves V1 (`blocked`) and V2 (`awaiting_customer`) via `SqliteSaver` and SQLite.
- **Fresh V2 Commit & Terminal Checkpoint Recovery:** Confirm V2 as customer, approve V2 as supervisor, and click **Run the server commit**. V2 commits once (`order.status == "exchange requested"`), writes one `committed` audit event, and issues one unique receipt. After a simulated post-commit crash and process restart, resuming reconciles the LangGraph checkpoint to `END` (`state.next == ()`) and returns the exact pre-restart receipt without repeating the mutation.

## 4. Redacted Trace Continuity

Fetch `GET /api/cases/case_0/trace` to inspect persisted OpenTelemetry spans (`agent.gather_facts`, `mcp.*`, `agent.prepare_proposal`, `server.commit_exchange` for both `blocked` and `committed` outcomes) across restarts, with allowlisted attributes and no payment data; the masked Mastercard ending 2478 never appears in the trace; it appears only in the queue's refund line, the receipt and the stored proposal and receipt messages to the customer.
