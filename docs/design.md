# Exchange Replay — Design & Invariants

## Architecture

Exchange Replay separates **agent reasoning & read adapters** from the **authoritative order & approval domain**:

1. **Read-Only MCP Server (`src/exchange_replay/mcp_server.py`)**: Exposes `find_customer`, `get_order`, `search_catalog`, `get_variant_availability`, and `get_policy_rules`. It has zero write or approval tools.
2. **Bounded LangGraph Workflow (`src/exchange_replay/agent/graph.py`)**: A configurable driver selects typed read-only tools, handoff or a proposal. Both workflows share a 12-call default budget. `SqliteSaver` retains the approval checkpoint, and a separate local SQLite lock serializes workflow start and resume without locking the order database. The `await_approvals` node calls `interrupt()` with **no side effects**; on resume, the graph reads authoritative state from SQLite. `ScriptedNoKeyDriver` is the default. `LiveToolCallingDriver` (`agent/live.py`) is a real ReAct driver: a tool-calling chat model chooses one read-only tool, a proposal or a handoff, sees the result and chooses again, with execution, argument checks and the budget still enforced by the read loop. The model is offered only the five read tools, `propose_exchange` and `request_handoff`; any other name (writer, approval, demo fault) is refused with no MCP call. Payment fields and customer contact details are removed before a result reaches the model. Each model call emits one `model.call` span (step, action type, tool, latency, token counts; no reasoning text). Each live run writes `<case_id>.replay.json` holding only the chosen actions, with customer and order ids replaced by placeholders; `RecordedReplayDriver` replays it with no key, so tests and hosted demos need no model. Files go to `EXCHANGE_REPLAY_REPLAY_DIR` (default `<data dir>/replays`). Recorder and replay positions live in process memory only: a restart between V1 approval and V2 recovery makes a live driver start a new file for the case (overwriting the old one) and a replay driver start again from the first action, so replay is a single-process demo of one run, not a resumable record.

Driver selection (`driver_from_env`): `EXCHANGE_REPLAY_DRIVER=scripted` (default), `replay`, or `live` with `EXCHANGE_REPLAY_MODEL_PROVIDER` (`anthropic`, `openai`, `google_genai`), `EXCHANGE_REPLAY_MODEL_NAME` and the provider's own key variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`) in the environment only. Install the `live` extra for provider packages. Without a key the live driver reports NOT RUN. `python -m evals.live_smoke` runs case 0 once live.
3. **Transactional Order Writer (`src/exchange_replay/domain/db.py`)**: Executes `BEGIN IMMEDIATE` in SQLite to atomically revalidate every invariant and write the order mutation, decision consumption, `committed` audit event, and unique `receipt` once.
   **Customer messages** (`customer_messages` table): the store writes the policy-required communication from stored terms, never from model text: a proposal message (items, price difference as a refund or an additional payment, masked payment method, ask to confirm) in the proposal transaction, a receipt message in the committing transaction (once, not on an idempotent retry), and a fixed handoff notice, without reason text, on every path into manual handoff (agent handoff, customer decline, supervisor rejection, a commit blocked into handoff). A commit blocked while the case stays open sends no receipt. The evaluation scorer reads these stored messages.
4. **Demo-Only Fault Adapter (`src/exchange_replay/domain/faults.py`)**: Isolated behind `Role.DEMO_FAULT` to toggle variant availability after V1 approval.

## State Transitions & Invariant Table

| Invariant | Enforcement Layer | Behavior on Violation |
| --- | --- | --- |
| Agent cannot approve or write | MCP tool surface + `Role` check | `403 forbidden_role` / `forbidden_writer` |
| Customer confirms before supervisor | `record_decision` | `409 missing_customer_confirmation` |
| Cross-case isolation | `record_decision` & `commit_exchange` | `403 cross_case_mismatch` |
| Immutable expiring proposal | `version` + `terms_hash` + `expires_at` + active-proposal comparison | `409 stale_proposal_version` / `proposal_expired`; a concurrent replacement cannot supersede the active quote |
| Stock & price revalidation at commit | `commit_exchange` inside `BEGIN IMMEDIATE` | 0 order writes, `blocked` audit event, case moves to `needs_new_confirmation` |
| Post-commit restart & retry safety | `receipts(proposal_id, idempotency_key)` + `SqliteSaver` | Returns stored receipt (`idempotent_replay=True`), 0 extra writes |
| Decline or unresolved case | `CUSTOMER_DECLINE` / `SUPERVISOR_REJECT` / budget cap | Order stays `delivered`, case moves to `manual_handoff` |

## Evaluation

`python -m evals.runner` runs the frozen held-out set (`evals/frozen_holdout.json`) under both loops and prints the report. It scores task success, tool accuracy over consequential calls (order, catalog and variant lookups, each proposal and a handoff), appropriate escalation on the transfer-to-human cases, unnecessary escalation on the exchange cases, and pass^k for k up to the trials per case. Without a model the scripted driver runs and the report says so; `--live` needs `--spend-approval`, a provider key, and a separate `--extra-trials-approval` above three trials per case. The earlier eight cases were inspected during development and are only regression data (`--set development`). Fault drills on case 0 run beside the matrix and are never part of a score.
