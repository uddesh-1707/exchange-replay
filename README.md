# Exchange Replay

**Approval-gated retail exchange agent that blocks stale approvals, requests fresh confirmation, and recovers safely after restarts.**

## Public Replay Demo

Try the scripted no-key replay in a browser: **[exchange-replay.onrender.com](https://exchange-replay.onrender.com/)**

The hosted demo runs the scripted replay of pinned case `0` only; no live model runs and no model key is online. Pick **Customer**, **Supervisor** or **Demo fault** in the header, and press **Reset demo** to return your own sandbox to the start. It runs on a free plan that sleeps when idle, so the first visit can take about a minute. See [Public demo hosting](docs/runbook.md#public-demo-hosting) for how it is deployed and limited.

**Trace debugging:** the supervisor queue shows a per-case [trace timeline](docs/runbook.md#audit--trace-inspection) readable without any trace viewer, and redacted spans can also go to a local Phoenix. The debugging write-up, [`docs/debugging.md`](docs/debugging.md), explains how to read a trace and is waiting on live training-case runs for its failure entries. To start the app and Phoenix together (UI at `http://127.0.0.1:6006`):

```bash
EXCHANGE_REPLAY_OTLP_ENDPOINT=http://phoenix:6006/v1/traces docker compose --profile tracing up --build
```

```powershell
$env:EXCHANGE_REPLAY_OTLP_ENDPOINT = "http://phoenix:6006/v1/traces"; docker compose --profile tracing up --build
Remove-Item Env:EXCHANGE_REPLAY_OTLP_ENDPOINT   # afterwards, so later runs stay SQLite-only
```

`docker compose up` is SQLite-only whenever `EXCHANGE_REPLAY_OTLP_ENDPOINT` is not set in your shell.

## The Failure It Solves

In multi-step support workflows, inventory or prices can change *after* a customer and supervisor approve an exchange but *before* the order mutation commits.

In pinned `tau2-bench` retail train case `0` (revision `9daa383b5fe51615248e320759c86a9e100ba5fa`; customer `yusuf_rossi_9620`, delivered order `#W2378156` with five lines, of which the keyboard and thermostat are exchanged; upstream row IDs and digests are kept in `src/exchange_replay/fixtures/case0_pinned.json`):
1. **V1 ($16.63 simulated refund):** Customer wants a clicky full-size RGB keyboard (out of stock) and a Google-compatible thermostat instead of Apple HomeKit. The agent proposes the no-backlight fallback (`$269.16`) + thermostat (`$249.01`) for a `$16.63` refund. Customer confirms and supervisor approves.
2. **Post-Approval Stock Change:** A demo-only fault marks the no-backlight keyboard unavailable before commit.
3. **Zero Stale Writes:** The server-side SQLite transaction revalidates stock, blocks V1, records a `blocked` audit event, and leaves the order `delivered`.
4. **V2 ($40.88 simulated refund):** The agent proposes the in-stock white-backlight keyboard (`$244.91`) for a `$40.88` refund. Even though the refund is larger, V2 requires fresh customer and supervisor confirmation.
5. **Restart-Safe Commit:** Once V2 is approved, it commits once (`exchange requested`), and any post-commit crash or retry returns the original receipt without repeating the mutation.

## No-Key Quickstart (Fresh Checkout)

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run the deterministic gate (< 5 minutes, no API key required)
pytest -v

# Disposable fresh replay (allocates a unique temp directory each run)
$env:EXCHANGE_REPLAY_DATA_DIR = Join-Path $env:TEMP ("exr-" + [guid]::NewGuid().ToString("N").Substring(0,8))
uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```

### Linux / macOS (Bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the deterministic gate (< 5 minutes, no API key required)
pytest -v

# Disposable fresh replay (allocates a unique temp directory each run)
export EXCHANGE_REPLAY_DATA_DIR="$(mktemp -d)"
uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```

### Optional: whole tau2 retail split tier

Three tests replay all 114 tau2 retail tasks and score the pinned 40 with stand-in models. They are left out of the default run to keep it under five minutes, and they skip unless the `tau2` extra is installed, which needs Python 3.12 or newer (3.13 is what they were checked on). Add the extra to the same environment on either platform, then run the tier:

```
pip install -e ".[dev,tau2]"
pytest -m full_split
```

Run it when the replay, the gate, the scored runner or its checks, or the pinned data change, and before a release. It takes about two minutes and needs no API key.

### Optional: tau2 retail score on NVIDIA's free catalog

`evals/tau2_runner.py` can score the retail split at $0 on `nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b` from build.nvidia.com, one model for the agent, the simulated customer and the judge. The runner also needs the pinned tau2-bench data (`tasks.json`, `db.json`, `split_tasks.json`, `policy.md`) at the revision above. The `tau2` package from pip does not include it: copy the `data` folder of a tau2-bench checkout at that revision to `Lib\data` in the virtual environment, beside `Lib\site-packages` (verified on Windows). Without it the `pytest -m full_split` tier and the live run fail on a missing file.
The key goes in `NVIDIA_NIM_API_KEY`. Use one account, set `--rpm` to at most 40 (the free limit for the whole account), and set `--workers` for parallel conversations; all workers share the one cap and back off together on a 429. `--state-file` saves each finished conversation and resumes from it. `--transcripts-dir DIR` also writes one JSON per conversation (messages, and for the gated agent each customer reply with the gate's reading and every proposal's final status); keep that folder out of git and together with the state file, since a resumed run does not rerun saved conversations and reports any whose transcript is missing.

```
python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --free-tier --rpm 38 --workers 8 --trials 4 \
  --agent-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --user-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b \
  --judge-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --state-file run.json --report report.md
```

NVIDIA's terms allow testing and evaluation, not production use, and it may use prompts.

**Results:** on the 40 tau2 retail test tasks, 4 trials each, with `nvidia/nemotron-3.5-lightning-30b-a3b` in all three roles at $0 estimated cost, the gated agent scored below the stock tau2 agent, by a smaller margin after the yes-reader and order fixes. On the fixed gate, pass^1 was 0.600 for the gate against 0.656 for stock (task-level 95% interval for the gap -0.155 to +0.042), and pass^4 was 0.275 against 0.375. The earlier full run, before those fixes, read 0.594 against 0.662 at pass^1 and 0.200 against 0.425 at pass^4. [`evals/tau2_report.md`](evals/tau2_report.md) explains in plain terms what was tested, how it was run and what the results show, with the full tables, per-action results, gate counts and failure classification in its appendix.

To restart against **persistent** data instead of a fresh replay, reuse the same `EXCHANGE_REPLAY_DATA_DIR` path. Open `http://127.0.0.1:8000/?case_id=case_0` and authenticate in the header with a local capability token (`cap_supervisor_local`, `cap_customer_local`, or `cap_demo_fault_local` by default in local sandbox mode).

## Repository Layout

- `src/exchange_replay/domain/` — Deterministic order, proposal, approval, receipt, customer-message and audit store (`db.py`), canonical hashing (`models.py`), and isolated demo fault switch (`faults.py`).
- `src/exchange_replay/mcp_server.py` — Read-only MCP server (`MCPServer`) and typed runtime client (`ReadOnlyMCPClient`) with zero write or approval tools.
- `src/exchange_replay/agent/` — Bounded LangGraph workflow with `SqliteSaver` checkpoints (`graph.py`) and plain ReAct baseline (`baseline.py`).
- `src/exchange_replay/agent/live.py` — Optional live tool-calling model driver, redacted replay recorder and no-key replay driver (default driver stays scripted; see `docs/design.md`).
- `src/exchange_replay/api.py` & `ui.py` — FastAPI endpoints with distinct local capability tokens (`X-Capability-Token` / `HttpOnly` cookie), server-side read-only rollback (`EXCHANGE_REPLAY_READ_ONLY=1`), and HTML supervisor queue.
- `src/exchange_replay/tracing.py` — SQLite-persisted allowlisted OpenTelemetry span exporter, plus optional redacted OTLP forwarding to Phoenix. `timeline.py` builds the queue's trace timeline.
- `tests/` — Deterministic write-guard gate, end-to-end no-key replay, HTTP capability boundary, and eval harness tests.
- `evals/` — Manifest (`manifest.json`), the frozen held-out set with fixture and request digests (`frozen_holdout.json`: seven tau2 retail tasks, three of which must end in a transfer to a human), the fixture builder (`build_pinned.py`), comparison runner (`runner.py`) and report (`report.md`; live model runs are marked `NOT RUN` until a key and spend are approved). Run `python -m evals.runner --report evals/report.md` for the scripted no-key run.
- `docs/` — [Design & Invariants](docs/design.md), [Supervisor Runbook](docs/runbook.md), and [Reviewer Walkthrough](docs/walkthrough.md).
- `src/exchange_replay/public_demo.py` — Public demo host: one disposable scripted-replay sandbox per visitor, role buttons, reset and rate limits.
- `compose.yaml` & `Dockerfile` — Loopback-bound (`127.0.0.1:8000`) container packaging.
- `Dockerfile.demo` & `render.yaml` — Public replay demo image and its free Render web service.
