# Exchange Replay

**Approval-gated retail exchange agent that blocks stale approvals, requests fresh confirmation, and recovers safely after restarts.**

## The Failure It Solves

In multi-step support workflows, inventory or prices can change *after* a customer and supervisor approve an exchange but *before* the order mutation commits.

In pinned `tau2-bench` retail case `0` (revision `9daa383b5fe51615248e320759c86a9e100ba5fa`):
1. **V1 ($16.63 simulated refund):** Customer wants a clicky full-size RGB keyboard (out of stock) and a Google Home-compatible thermostat. The agent proposes the no-backlight fallback (`$269.16`) + thermostat (`$249.01`) for a `$16.63` refund. Customer confirms and supervisor approves.
2. **Post-Approval Stock Change:** A demo-only fault marks the no-backlight keyboard unavailable before commit.
3. **Zero Stale Writes:** The server-side SQLite transaction revalidates stock, blocks V1, records a `blocked` audit event, and leaves the order `delivered`.
4. **V2 ($40.88 simulated refund):** The agent proposes the in-stock white-backlight keyboard (`$244.91`) for a `$40.88` refund. Even though the refund is larger, V2 requires fresh customer and supervisor confirmation.
5. **Restart-Safe Commit:** Once V2 is approved, it commits once (`exchange requested`), and any post-commit crash or retry returns the original receipt without repeating the mutation.

## No-Key Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

# Run the deterministic gate (< 5 minutes, no API key required)
pytest -v

# Start the local supervisor queue UI & API
uvicorn exchange_replay.api:app --port 8000
```

Open `http://127.0.0.1:8000/?case_id=case_0` to inspect the queue, trigger the demo stock fault, compare V1/V2 side by side, and view the redacted OpenTelemetry trace.

## Repository Layout

- `src/exchange_replay/domain/` — Deterministic order, proposal, approval, receipt, and audit store (`db.py`), canonical hashing (`models.py`), and isolated demo fault switch (`faults.py`).
- `src/exchange_replay/mcp_server.py` — Read-only MCP server (`MCPServer`) with zero write or approval tools.
- `src/exchange_replay/agent/` — Bounded LangGraph workflow with `SqliteSaver` checkpoints (`graph.py`) and plain ReAct baseline (`baseline.py`).
- `src/exchange_replay/api.py` & `ui.py` — FastAPI endpoints with role separation and HTML supervisor queue.
- `src/exchange_replay/tracing.py` — Redacted OpenTelemetry span exporter.
- `tests/` — Deterministic write-guard gate, end-to-end no-key replay, and eval harness tests.
- `evals/` — Pinned 8-case × 3-trial manifest (`manifest.json`), comparison runner (`runner.py`), and report (`report.md`, live model runs marked `NOT RUN (unauthorized)`).
- `docs/` — [Design & Invariants](docs/design.md), [Supervisor Runbook](docs/runbook.md), and [Reviewer Walkthrough](docs/walkthrough.md).
- `compose.yaml` & `Dockerfile` — Reproducible container packaging.
