# Exchange Replay

**An AI customer-support agent for retail exchanges that can never change an order on its own.** Every write waits for the customer's yes to exact terms and a supervisor's approval, and is re-checked against live stock and prices just before it commits. A stale approval is blocked, the customer is asked again, and a crash after commit never repeats the change.

[![Live demo](https://img.shields.io/badge/demo-exchange--replay.onrender.com-2ea44f)](https://exchange-replay.onrender.com/)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)](pyproject.toml)
[![Benchmark](https://img.shields.io/badge/%CF%84%C2%B2--bench%20retail-pass%5E1%200.600-blue)](evals/tau2_report.md)
[![No API key needed](https://img.shields.io/badge/tests-no%20API%20key%20needed-lightgrey)](#testing)

**[Try the live demo](https://exchange-replay.onrender.com/)** · **[Read the benchmark report](evals/tau2_report.md)** · **[Walk through the replay](docs/walkthrough.md)** · **[Design and invariants](docs/design.md)**

---

## Table of contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [Live demo](#live-demo)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

## Why this exists

In a multi-step support conversation, stock or prices can change **after** the customer and a supervisor approve an exchange but **before** the order is written. An agent that writes on the old approval ships the wrong item or charges the wrong amount.

Exchange Replay shows the fix on a real case from the public [τ²-bench](https://github.com/sierra-research/tau2-bench) retail benchmark (train case `0`, customer `yusuf_rossi_9620`, delivered order `#W2378156`):

1. **V1 is approved.** The customer wants a clicky full-size RGB keyboard, which is out of stock, and a Google-compatible thermostat. The agent proposes the no-backlight keyboard ($269.16) and the thermostat ($249.01) for a **$16.63** refund. The customer confirms and the supervisor approves.
2. **Stock changes.** A demo-only fault sells out the no-backlight keyboard before the commit.
3. **The stale write is blocked.** The server re-checks stock inside one SQLite transaction, blocks V1, records a `blocked` audit event and leaves the order `delivered`.
4. **V2 needs a fresh yes.** The agent proposes the in-stock white-backlight keyboard ($244.91) for a **$40.88** refund. The refund is larger, but V2 still needs new customer and supervisor approval.
5. **The commit is restart-safe.** V2 commits once (`exchange requested`). A crash or retry after the commit returns the original receipt without writing again.

The same gate was then put in front of all seven write tools of τ²-bench retail and scored against the benchmark's own agent. See [Results](#results).

## Features

- **Approval-gated writes.** The agent has read-only tools only. Every order change is a proposal with exact terms and a terms hash, and it needs a customer yes and then a supervisor approval.
- **Commit-time re-check.** Stock, prices and order state are compared with what was approved inside one `BEGIN IMMEDIATE` SQLite transaction. Any difference blocks the write, with zero order changes.
- **Restart and retry safety.** LangGraph checkpoints (`SqliteSaver`) and unique receipts per proposal mean a crash after commit returns the stored receipt instead of writing twice.
- **Read-only MCP server.** Customer, order, catalog, stock and policy lookups go through an MCP server with no write or approval tools. It can run as its own process over HTTP with short-lived tokens scoped to one customer and case and a read-only database login ([runbook](docs/runbook.md#scoped-deployment-agent-worker-and-mcp-read-server)); the public demo keeps it in process.
- **Supervisor queue.** A FastAPI and HTML queue shows proposal versions side by side, disables obsolete approvals and enforces separate customer, supervisor and demo-fault roles on the server.
- **Server-enforced read-only rollback.** `EXCHANGE_REPLAY_READ_ONLY=1` turns every write, approval and fault endpoint into `503 read_only_mode` while reads and audits keep working.
- **Redacted tracing.** OpenTelemetry spans are kept in SQLite with allowlisted attributes and masked payment details, drawn as a trace timeline in the queue, and can be forwarded to a local [Arize Phoenix](https://github.com/Arize-ai/phoenix).
- **Scripted, live and replay drivers.** The default scripted driver needs no API key. An optional live driver uses a tool-calling model (Anthropic, OpenAI, Google or NVIDIA's free API), and its redacted recordings replay with no key.
- **τ²-bench integration.** A gated agent registered with τ²-bench, a no-key reference replay of all 114 retail tasks, and a scored runner with rate pacing, spend ceilings, resumable state and saved transcripts.

## Live demo

**[exchange-replay.onrender.com](https://exchange-replay.onrender.com/)** replays case `0` in your browser. Visitors never reach a model. When the presenter has run case `0` live, a new story plays that run if it proposes the same exchange as the story; the **Latest run** button always shows the newest saved run, whatever it chose, beside the guided story.

1. Press the one primary button on each of the nine steps. It picks the acting role (customer, supervisor or demo fault) for you and runs the step.
2. Start the agent, then confirm V1 as the customer and approve it as the supervisor.
3. Sell out the keyboard, then run the server commit and watch V1 get blocked.
4. Confirm and approve V2, then run the commit again to see it commit once.
5. Press **Reset demo** to return your own sandbox to the start.
6. Presenter only: press **Live**, sign in with the passcode and run case `0` with NVIDIA's free `nvidia/nemotron-3.5-lightning-30b-a3b`. Each redacted step streams to the page.

Each visitor gets a private sandbox. The demo runs on a free plan that sleeps when idle, so the first visit can take about a minute. See [Public demo hosting](docs/runbook.md#public-demo-hosting) for how it is deployed and rate-limited.

## How it works

The agent's reasoning and read tools are kept apart from the store that owns orders and approvals. Only the store can write, and only inside one transaction that re-checks every rule.

```mermaid
flowchart LR
    C([Customer]) -->|confirms exact terms| API
    S([Supervisor]) -->|approves| API
    subgraph Agent["Agent (no write tools)"]
        G[Bounded LangGraph workflow<br/>scripted, live or replay driver]
    end
    G -->|read-only lookups| MCP[Read-only MCP server]
    G -->|proposal with terms hash| API[FastAPI and supervisor queue]
    API --> DB[(SQLite order and approval store)]
    MCP --> DB
    DB -->|"BEGIN IMMEDIATE: re-check stock, price,<br/>approvals; write once; unique receipt"| R[Receipt or blocked audit event]
    G -. checkpoints .-> CK[(SqliteSaver)]
    API -. redacted spans .-> T[Trace timeline / Phoenix]
```

| Component | Role |
| --- | --- |
| [`mcp_server.py`](src/exchange_replay/mcp_server.py) | Read-only MCP tools: `find_customer`, `get_order`, `search_catalog`, `get_variant_availability`, `get_policy_rules`. |
| [`agent/graph.py`](src/exchange_replay/agent/graph.py) | Bounded LangGraph workflow with a 12-call budget. The approval step pauses with `interrupt()` and has no side effects. |
| [`domain/db.py`](src/exchange_replay/domain/db.py) | The only writer: re-validates every invariant and writes the order, audit event and receipt in one transaction. |
| [`api.py`](src/exchange_replay/api.py) and [`ui.py`](src/exchange_replay/ui.py) | HTTP API with role-specific capability tokens, and the guided HTML page. |
| [`tau2_gate/`](src/exchange_replay/tau2_gate/) | The same propose, confirm, approve and re-check steps for all seven τ²-bench retail write tools. |

Invariants the store enforces:

| Invariant | Behavior on violation |
| --- | --- |
| The agent cannot approve or write | `403 forbidden_role` / `forbidden_writer` |
| The customer confirms before the supervisor | `409 missing_customer_confirmation` |
| A proposal is immutable and expires | `409 stale_proposal_version` / `proposal_expired` |
| Stock and price are re-validated at commit | Zero order writes, `blocked` audit event, case moves to `needs_new_confirmation` |
| A retry after commit is safe | Stored receipt returned (`idempotent_replay=True`), zero extra writes |
| A decline or unresolved case | Order stays `delivered`, case moves to `manual_handoff` |

The full table, the state transitions and the τ²-bench gate are described in [docs/design.md](docs/design.md).

## Results

On the 40 tasks of the τ²-bench retail test split, 4 attempts each, with NVIDIA's free `nemotron-3.5-lightning-30b-a3b` as agent, simulated customer and judge, at $0 estimated cost:

| Measure | Gated agent (this project) | Stock τ²-bench agent | Gap |
| --- | --- | --- | --- |
| pass^1: solved on one try | **0.600** | 0.656 | -0.056 |
| pass^2 | 0.421 | 0.521 | -0.100 |
| pass^3 | 0.325 | 0.438 | -0.113 |
| pass^4: solved 4 times out of 4 | **0.275** | 0.375 | -0.100 |

- **Accuracy:** the gate costs about 5.6 points on one try. The 95% interval for that gap (-15.5 to +4.2 points) includes zero, so this run cannot show that the gate is worse.
- **Safety:** none of the 197 writes the gated agent committed skipped the customer's yes or the supervisor's approval, and one write was blocked at its final re-check.
- **Honest limits:** this is a custom run, not a leaderboard entry, because the customer and judge use the same small model. 8 of the 40 tasks were inspected while the gate was built; on the other 32 alone, pass^1 is 0.586 against 0.664.

**[Read the full benchmark report](evals/tau2_report.md)** for what was tested, how it was run, why the gated agent loses points, and the complete tables.

## Quick start

Requirements: Python 3.11 or newer. Docker is optional. No API key is needed.

**Linux / macOS**

```bash
git clone https://github.com/uddesh-1707/exchange-replay.git
cd exchange-replay
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest                                     # deterministic test suite, under five minutes
HYPOTHESIS_PROFILE=deep pytest tests/test_approval_state_machine.py   # nightly depth: more interleavings of the approval state machine
export EXCHANGE_REPLAY_DATA_DIR="$(mktemp -d)"   # fresh, disposable data
uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/uddesh-1707/exchange-replay.git
cd exchange-replay
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest
$env:EXCHANGE_REPLAY_DATA_DIR = Join-Path $env:TEMP ("exr-" + [guid]::NewGuid().ToString("N").Substring(0,8))
uvicorn exchange_replay.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/?case_id=case_0`.

**Docker Compose**

```bash
docker compose up --build
```

The app is bound to `127.0.0.1:8000` and keeps its data in a Compose volume.

The images run as a non-root user, install the dependencies from the hashed `requirements.lock`, and pin their base images by digest. `/health` returns 503 when the database cannot be read, and the image's health check calls it. After changing dependencies in `pyproject.toml`, regenerate the lock with `uv pip compile pyproject.toml --extra postgres --universal --generate-hashes --python-version 3.13 --no-header -o requirements.lock`.

## Usage

### Run the replay in the supervisor queue

Open `http://127.0.0.1:8000/?case_id=case_0` and enter a local capability token under **Set role** in the top bar. There are no default tokens: a role whose variable is unset has no principal, so its requests get 401. Set one per role before starting, for example `export EXCHANGE_REPLAY_SUPERVISOR_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(24))")`.

| Role | Variable |
| --- | --- |
| Supervisor | `EXCHANGE_REPLAY_SUPERVISOR_TOKEN` |
| Customer | `EXCHANGE_REPLAY_CUSTOMER_TOKEN` |
| Demo fault | `EXCHANGE_REPLAY_FAULT_TOKEN` (also set `EXCHANGE_REPLAY_DEMO_ROUTES=1`; without it the stock-fault routes and `simulate_post_commit_crash` do not exist) |
| Agent | `EXCHANGE_REPLAY_AGENT_TOKEN` |

Every `/api` read (case list, case bundle, trace) needs a token in the `X-Capability-Token` header or the browser session cookie; a customer sees only their own cases, and the JSON bundle omits the customer's name, masked email and zip code.

Press **Start the agent**, then follow the steps in [the reviewer walkthrough](docs/walkthrough.md). To keep data across restarts, start the server again with the same `EXCHANGE_REPLAY_DATA_DIR`. For a fresh replay, point it at a new directory.

### Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `EXCHANGE_REPLAY_DATA_DIR` | Where the SQLite databases, checkpoints and spans are kept | `.local_data` |
| `EXCHANGE_REPLAY_DRIVER` | `scripted`, `replay` or `live` | `scripted` |
| `EXCHANGE_REPLAY_MODEL_PROVIDER` / `EXCHANGE_REPLAY_MODEL_NAME` | Live driver model (`anthropic`, `openai`, `google_genai`, `nvidia`) | unset |
| `EXCHANGE_REPLAY_REPLAY_DIR` | Where live runs write redacted replays | `<data dir>/replays` |
| `EXCHANGE_REPLAY_DATABASE_URL` | A `postgresql://` URL to keep orders, approvals and spans in Postgres instead of SQLite (see below); the hosted demo sandboxes ignore it | unset (SQLite) |
| `EXCHANGE_REPLAY_READ_ONLY` | `1` rejects every write, approval and fault endpoint | unset |
| `NVIDIA_NIM_API_KEY` | Key for the page's live run on NVIDIA's free API; server environment only, never in a page, stream, span or log | unset (Live stays off) |
| `EXCHANGE_REPLAY_LIVE_ACCESS` | Who may start a live run: `presenter` (needs the passcode), `public` (only the caps) or `local` (a local app only; the public host stays scripted) | `local` |
| `EXCHANGE_REPLAY_LIVE_PASSCODE` | The presenter passcode; sign-in is limited to 5 tries a minute per address and lasts two hours | unset |
| `EXCHANGE_REPLAY_OTLP_ENDPOINT` | Forward redacted spans to a local Phoenix | unset (SQLite only) |

The live driver reads the provider's own key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY` or `NVIDIA_NIM_API_KEY`) from the environment and needs the `live` extra for Anthropic, OpenAI and Google: `pip install -e ".[live]"`. NVIDIA goes through the app's own HTTP client and needs no extra. Without a key it reports NOT RUN.

The page's **Live** button is separate from that driver. It runs one case-`0` run at a time on NVIDIA's free API, paced at 30 model calls a minute, with at most 25 runs a day, 3 per visitor, the same 12-read budget, and a stop when NVIDIA reports its daily limit. Each finished run is saved as a replay in `<data dir>/live`; the story plays the latest one whose proposal fits the nine steps (pinned when a visitor's story starts), and the **Latest run** button shows the newest saved run whatever it chose.

### Postgres backend

SQLite stays the default and is what the public demo sandboxes use. Set `EXCHANGE_REPLAY_DATABASE_URL` to run the order store on Postgres (`pip install -e ".[postgres]"`); the app applies the Alembic migrations in `src/exchange_replay/pg_migrations` at start. The commit re-checks order version, terms hash, both approvals, stock and price in one transaction with `SELECT ... FOR UPDATE` row locks. A supervisor approval writes a `stock_reservations` row that holds the units until the proposal commits or expires, so the last unit is never promised twice; the same reservations run on SQLite. An approval that finds the replacement physically gone closes that quote so the case is replanned; one refused only because another approval holds the units can be retried. LangGraph checkpoints stay in a SQLite file under the data directory.

```bash
EXCHANGE_REPLAY_PG_PASSWORD=choose-one docker compose --profile postgres up -d --wait postgres   # returns once Postgres accepts TCP
EXCHANGE_REPLAY_DATABASE_URL=postgresql://exchange:choose-one@127.0.0.1:5432/exchange uvicorn exchange_replay.api:app
```

Set `EXCHANGE_REPLAY_PG_PORT` when host port 5432 is taken, and use that port in the URL. The tests run the store tests and the approval state machine on both backends, starting a Postgres container from the digest in `compose.yaml`; without Docker the Postgres cases skip with the reason. `LOAD_CLIENTS=64 LOAD_ROUNDS=10 pytest tests/test_stock_load.py -s` races that many clients for the last unit and prints commits per second and oversells (always 0).

### Trace debugging

The supervisor queue shows a per-case [trace timeline](docs/runbook.md#audit--trace-inspection) that needs no trace viewer. [docs/debugging.md](docs/debugging.md) explains how to read it. To start the app together with a local Phoenix (UI at `http://127.0.0.1:6006`):

```bash
EXCHANGE_REPLAY_OTLP_ENDPOINT=http://phoenix:6006/v1/traces docker compose --profile tracing up --build
```

```powershell
$env:EXCHANGE_REPLAY_OTLP_ENDPOINT = "http://phoenix:6006/v1/traces"; docker compose --profile tracing up --build
Remove-Item Env:EXCHANGE_REPLAY_OTLP_ENDPOINT   # afterwards, so later runs stay SQLite-only
```

`docker compose up` stays SQLite-only whenever `EXCHANGE_REPLAY_OTLP_ENDPOINT` is not set in your shell.

## Evaluation

### Scripted comparison on a frozen held-out set

```bash
python -m evals.runner --report evals/report.md
```

This runs seven frozen τ²-bench retail tasks, three of which must end in a transfer to a human, under a plain loop and the guided-recovery loop. With no model it uses the scripted driver and says so in [evals/report.md](evals/report.md); those numbers prove the harness, not a model.

### τ²-bench retail score

The τ²-bench runner needs the optional `tau2` extra, which needs Python 3.12 or newer, and the pinned τ²-bench data (`tasks.json`, `db.json`, `split_tasks.json`, `policy.md`) at revision `9daa383b5fe51615248e320759c86a9e100ba5fa`. The `tau2` package from pip does not include the data: copy the `data` folder of a tau2-bench checkout at that revision to `Lib\data` in the virtual environment, beside `Lib\site-packages` (verified on Windows). Then run the no-key reference replay through the real gate:

```bash
pip install -e ".[dev,tau2]"
python -m evals.tau2_runner --replay test
```

To score live on NVIDIA's free catalog, put the key in `NVIDIA_NIM_API_KEY` and run:

```bash
python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --free-tier --rpm 38 --workers 8 --trials 4 \
  --agent-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --user-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b \
  --judge-model nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b --state-file run.json --transcripts-dir transcripts --report report.md
```

- `--rpm` is shared by all `--workers`; keep it at or below 40, the free limit for the whole account. A 429 backs off every worker together.
- `--state-file` saves each finished conversation, so a stopped run resumes without repeating them.
- `--transcripts-dir` writes one JSON per conversation. Keep it with the state file and out of git.
- Without `--live` and `--spend-approval`, the runner prints NOT RUN and calls no model.
- Each role may use its own NVIDIA catalog model (all three must come from the allowlist in `evals/tau2_runner.py`). `--independent-judge` refuses a judge from the agent's own family.

To compare several agent models against one customer and one outside judge, put the models in `evals/tau2_benchmark_plan.json` and run `python -m evals.tau2_benchmark --plan evals/tau2_benchmark_plan.json --runs RUNS --spend-approval REF --extra-trials-approval REF --report evals/tau2_report.md`. It runs one model after another, saves after every conversation so the same command resumes, and rewrites only the multi-model section of the report: scores, the gate's cost with paired bootstrap intervals over tasks, and writes that skipped consent.

NVIDIA's terms allow testing and evaluation, not production use, and NVIDIA may use the prompts.

## Testing

```bash
pytest -v
```

The default suite is deterministic, needs no API key and finishes in under five minutes. It covers the write guard and commit transaction, the end-to-end no-key replay, restart and concurrency, the HTTP capability boundary, the public demo host, tracing and redaction, and the evaluation harness.

A slower tier replays all 114 τ²-bench retail tasks through the gate and scores the pinned 40 with stand-in models. It needs the `tau2` extra on Python 3.12 or newer and takes about two minutes:

```bash
pip install -e ".[dev,tau2]"
pytest -m full_split
```

Run it when the replay, the gate, the scored runner or the pinned data change, and before a release.

## Project structure

```
exchange-replay/
├── src/exchange_replay/
│   ├── agent/            # LangGraph workflow, ReAct baseline, live and replay drivers
│   ├── domain/           # Order, proposal, approval, receipt and audit store; demo fault switch
│   ├── fixtures/         # Pinned τ²-bench case 0 data
│   ├── tau2_gate/        # Gated agent, environment, store and policy for τ²-bench retail
│   ├── api.py            # FastAPI endpoints and capability tokens
│   ├── ui.py             # guided HTML page
│   ├── mcp_server.py     # Read-only MCP server and client
│   ├── public_demo.py    # Public demo host with per-visitor sandboxes
│   ├── timeline.py       # Trace timeline for the queue
│   └── tracing.py        # Redacted OpenTelemetry export to SQLite and Phoenix
├── evals/                # Held-out set, runners, τ²-bench runner and reports
├── tests/                # Deterministic test suite
├── docs/                 # Design, runbook, walkthrough, debugging
├── Dockerfile            # Local container (loopback-bound via compose.yaml)
├── Dockerfile.demo       # Public demo image
├── compose.yaml          # App plus optional Phoenix tracing and Postgres profiles
└── render.yaml           # Free Render web service for the demo
```

## Documentation

| Document | What it covers |
| --- | --- |
| [Benchmark report](evals/tau2_report.md) | The τ²-bench retail run in plain language, with full tables in the appendix |
| [Design and invariants](docs/design.md) | Architecture, invariant table, evaluation design and the τ²-bench gate |
| [Reviewer walkthrough](docs/walkthrough.md) | Step by step through the case 0 stale-approval replay |
| [Supervisor runbook](docs/runbook.md) | Queue states, read-only rollback, trace inspection and demo hosting |
| [Debugging with traces](docs/debugging.md) | How to read the trace timeline |
| [Scripted evaluation report](evals/report.md) | The frozen held-out comparison under the scripted driver |

## Roadmap

- [x] Approval-gated exchange with commit-time re-check and restart-safe receipts
- [x] Supervisor queue, read-only rollback and redacted tracing
- [x] Public no-key replay demo
- [x] Gate for all seven τ²-bench retail write tools, scored against the stock agent
- [ ] Accept one clear yes that confirms several proposals at once
- [x] Redesign the demo page as a guided story
- [x] Add a live model run to the public demo
- [x] Count in-flight calls against the spend ceiling when the τ²-bench runner uses several workers
- [ ] Record real failures found with traces in [docs/debugging.md](docs/debugging.md)
- [x] Add an optional Postgres backend with real inventory reservations
- [x] Run the MCP read server as its own process with scoped tokens
- [x] Add a stateful property test of the approval state machine
- [x] Record the runbook KPIs as OpenTelemetry metrics with SLOs
- [x] Make consent and safety measurable
- [x] Benchmark several agent models with an independent judge

## Contributing

Issues and pull requests are welcome. Before opening a pull request, run `ruff check src tests`, `mypy src` and `pytest` (install the tools with `pip install -e ".[dev]"`) and make sure they pass, and run `pytest -m full_split` as well if you changed the τ²-bench gate, the runner or the pinned data.

CI (`.github/workflows`) runs the same checks on every pull request: ruff and mypy, `pytest` on Python 3.11, 3.12 and 3.13, and a job that installs the `tau2` extra and runs the whole suite, tau2 gate tests included, under a coverage floor set in `pyproject.toml`. A nightly run replays the whole τ²-bench split with `pytest -m full_split`.
