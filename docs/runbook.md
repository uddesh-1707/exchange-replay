# Supervisor Runbook (One-Page)

## Queue States

- **Open**: Case initialized; click **Start the agent** to run bounded MCP reads and prepare V1.
- **Awaiting Review**: Customer confirmed exact terms; verify original vs. replacement items, masked payment method, and simulated refund before clicking **Approve V1 as the supervisor** (or V2).
- **Needs New Confirmation**: Server blocked or expired a previously active proposal. Review all proposal versions side by side; obsolete V1 buttons are disabled and rejected server-side. Obtain fresh customer confirmation before approving V2.
- **Manual Handoff**: Customer declined, supervisor rejected, or agent hit step budget. Order remains `delivered` with zero writes; handle manually outside the automated flow.
- **Completed**: Order updated once to `exchange requested` with a committed audit event and unique receipt.

## Rollback to Read-Only (Server-Enforced)

If unexpected blocks or stock drift occur in a pilot:
- **Local Python:** Restart the server with `EXCHANGE_REPLAY_READ_ONLY=1`.
- **Docker Compose:** Set `EXCHANGE_REPLAY_READ_ONLY: "1"` under `services.exchange-replay.environment` in `compose.yaml` and run `docker compose up -d`.

In read-only mode:
1. The store opens an existing SQLite database with `?mode=ro` (a Postgres store opens its sessions with `default_transaction_read_only`, enforced by the server), skips checkpoint writer initialization, and suppresses trace/audit writes so durable state is strictly preserved.
2. All write, approval, start, resume, and demo-fault endpoints return `503 read_only_mode`, and the HTML queue displays the read-only rollback banner.
3. All `GET` endpoints and read-only MCP lookups remain available for audit and trace inspection while open cases are handled manually.

## Audit & Trace Inspection

- View persisted audit events (`proposal_created`, `customer_confirmed`, `supervisor_approved`, `blocked`, `committed`) in the case detail view.
- Export redacted OpenTelemetry traces via `GET /api/cases/{case_id}/trace` (persisted in the store, SQLite or Postgres, across restarts; allowlisted attributes only; payment references masked; email/ZIP/secrets redacted).
- The case detail view shows a **Trace Timeline**: one bar per span with its duration, grouped as reasoning steps (`model.call`), tool calls (`mcp.*`), guard checks (`agent.prepare_proposal`, `server.commit_exchange`, and `api.commit_exchange` for a direct commit) and approvals (the other `api.*` decision spans). The slowest step with no child is tagged `slowest step`; steps that errored, were refused by a guard, returned a tool error or were blocked at commit are tagged in words and red. It reads the same redacted spans from the order store (SQLite or Postgres), so it works without Phoenix.
- Optional Phoenix: from Compose, run `docker compose --profile tracing up --build` with `EXCHANGE_REPLAY_OTLP_ENDPOINT=http://phoenix:6006/v1/traces` set (see the README for PowerShell); Phoenix is at `http://127.0.0.1:6006`, loopback only. For a local Python app, set `EXCHANGE_REPLAY_OTLP_ENDPOINT=http://127.0.0.1:6006/v1/traces` and run `docker compose --profile tracing up phoenix`. Only allowlisted, scrubbed attributes, the status code, ids and a fixed service resource are forwarded; no events, status text or trace state. The endpoint must be a plain `http` URL with a port for numeric loopback (`127.0.0.1` or `::1`); the supplied Compose file also allows its `phoenix` service when `EXCHANGE_REPLAY_OTLP_COMPOSE=1` is set, which it does for the app service. A hosted demo sandbox never exports; anything else is refused at startup, and there is no collector authentication. Ambient `OTEL_EXPORTER_OTLP_*` variables, proxies and redirects are ignored. An unreachable Phoenix is ignored and the order store (SQLite or Postgres) keeps every span.

## What to Measure in a Pilot

- **Stale-block rate**: fraction of approved proposals blocked at commit due to inventory or price drift. Exported as a metric; see Service Level Objectives.
- **Supervisor touches per completed exchange**: baseline 1 touch; 2 touches when a stale-approval recovery occurs.
- **Appropriate escalation rate**: requests that need a human (returns, cancellation reversals, refund routing) sent to `manual_handoff`. The evaluation measures it on three tau2 transfer tasks.
- **Unnecessary escalation rate**: cases sent to `manual_handoff` where valid in-stock alternatives existed.

## Service Level Objectives

`GET /metrics` serves Prometheus text and needs the supervisor token, in `X-Capability-Token` or as `Authorization: Bearer` (what a Prometheus `authorization` block sends). Counts live in the server's memory and restart at zero; Prometheus treats that as a counter reset. `ops/prometheus/prometheus.yml` is a scrape example and `ops/prometheus/alerts.yml` holds the alert rules.

| Metric | Type | Meaning |
| --- | --- | --- |
| `exchange_replay_proposals_approved_total` | counter | Supervisor approvals recorded (the stale-block denominator) |
| `exchange_replay_stale_blocks_total` | counter | Approved proposals blocked at commit with `variant_unavailable`, `variant_price_changed` or `quote_mismatch` |
| `exchange_replay_commit_outcomes_total{outcome,reason}` | counter | Commit attempts: `committed`, `replayed` (idempotent retry), `blocked` or `error`, with the block or guard code |
| `exchange_replay_approval_to_commit_seconds` | histogram | Supervisor approval to successful commit; a retry adds no sample |
| `exchange_replay_model_step_tokens{direction}` | histogram | Input and output tokens of one `model.call`; empty under the no-key driver, which makes no model call |
| `exchange_replay_tool_call_seconds{tool,outcome}` | histogram | Duration of one agent `mcp.*` tool call |

Targets, each alerting from `ops/prometheus/alerts.yml`:

- **Commit latency:** 99 percent of commits land within 60 seconds of the supervisor's approval, over a rolling hour with at least 5 commits (`ExchangeReplayCommitLatencySLOBreach`, ticket after 15 minutes).
- **Stale-block rate:** under 10 percent of approved proposals blocked by drift, over a rolling hour with at least 5 approvals (`ExchangeReplayStaleBlockRateHigh`, ticket after 30 minutes).
- **Commit errors:** none; a guard error means a caller or the store misbehaved (`ExchangeReplayCommitErrors`, page).
- **Tool latency:** 95th percentile of an agent tool call under 1 second (`ExchangeReplayToolLatencyHigh`, ticket after 10 minutes).
- **Scrape health:** `/metrics` answers (`ExchangeReplayMetricsDown`, page after 5 minutes).

These targets are starting points chosen before any pilot data, not measurements. A no-key replay of case 0 (stale V1 blocked, then V2 committed) recorded 2 approvals, 1 stale block (a 50 percent rate on two proposals) and one commit 0.19 seconds after approval. With a person approving, that latency is the person's wait, so tune the 60 second bound from pilot data. Nothing here measures supervisor triage time saved, and no such saving is claimed.

Check the rules with `promtool check rules alerts.yml` and `promtool test rules alerts_test.yml` from `ops/prometheus`. CI runs both; `tests/test_prometheus_rules.py` runs them when `promtool` is on the path or named in `PROMTOOL`.

## Public Demo Hosting

The public link, https://exchange-replay.onrender.com/, serves `exchange_replay.public_demo` from `Dockerfile.demo` on Render's free web service (`render.yaml`). Render builds the public repository's `demo` branch; after a change there, start a manual deploy from the service's page in the Render dashboard.

- **Visitors never reach a model:** every sandbox plays the scripted no-key driver, or, when its proposal matches the story's, the latest saved live run (the Latest run button shows the newest run either way), whatever `EXCHANGE_REPLAY_DRIVER` says, and the image installs no model extras.
- **Live runs (presenter only):** add `NVIDIA_NIM_API_KEY` and `EXCHANGE_REPLAY_LIVE_PASSCODE` to the service's environment in Render (`render.yaml` declares them and sets `EXCHANGE_REPLAY_LIVE_ACCESS=presenter`); the person who owns the account signs in and enters the two secret values, and the rest, including the deploy after they approve it, can be done in a browser session. Without both, **Live** stays off. The presenter signs in on the page and runs case `0`; one run at a time, 30 model calls a minute, 25 runs a day, 3 per visitor. The run counters, the daily pause and the passcode sign-ins live in the server's memory, so a restart resets them; only the saved replays are files, and the free plan's files reset on a restart or redeploy as well. NVIDIA's daily-limit answer pauses live runs until the next UTC day.
- **Visitor address (replay-only preflight):** the image sets `FORWARDED_ALLOW_IPS` to loopback and the private network ranges, so Uvicorn believes forwarded headers only from peers there, and every limit uses the single address Uvicorn reports. Whether Render's proxy connects from such a peer, appends the visitor's address and sets the scheme was not confirmed here, so confirm it before adding the live key or passcode, with the service still replay-only: (1) in a browser session, open the page over https and press a step button, which fails if the scheme or same-origin check is wrong; (2) in the service's logs, read the access lines, whose client address is the one the limits use: it must be the visitor's public address, not a private proxy address. If it is a private address, or the logs show a peer outside the default ranges, set `FORWARDED_ALLOW_IPS` in the service's environment to only the range of that proxy, redeploy and read the logs again. Trust no wider range than the one the logs show.
- **Per-visitor sandboxes:** a visitor's first page view creates their own SQLite files under `EXCHANGE_REPLAY_DATA_DIR` (sandboxes never use `EXCHANGE_REPLAY_DATABASE_URL`). **Reset demo** deletes that sandbox so the next view starts at the beginning. Sandboxes idle for 30 minutes are deleted, and at most 25 exist at once (the oldest goes first).
- **Roles:** the **Customer**, **Supervisor** and **Demo fault** buttons set an `HttpOnly` role cookie on the server. Capability tokens are random on every start and never appear in the page. The demo fault and crash controls only change the visitor's own sandbox.
- **Rate limits (per visitor address, per minute):** 120 requests, 30 form posts and 6 new sandboxes, plus 30 new sandboxes across all visitors. Over a limit, the demo answers `429` with `Retry-After: 60`.
- **Free plan behavior:** the service sleeps after 15 idle minutes and takes about a minute to wake; its files reset on every restart or redeploy.

To run the same host locally:
```bash
export EXCHANGE_REPLAY_DATA_DIR="$(mktemp -d)"
uvicorn exchange_replay.public_demo:create_public_app --factory --host 127.0.0.1 --port 8000
```


## Scoped deployment: agent worker and MCP read server

Which path each deploy uses:

| Deploy | Path | Why |
| --- | --- | --- |
| Public demo on Render's free plan | In process | The free plan runs one service, and every visitor has a private SQLite sandbox no second process could share. The demo ignores `EXCHANGE_REPLAY_AGENT_URL`. |
| Tests and the default `docker compose up` | In process | No second process is needed. |
| Compose with `--profile mcp` (SQLite) or `--profile mcp-postgres` | API, agent worker and MCP server as three processes | The agent holds no database login and no signing secret; the read server holds a read-only login. |

Start the SQLite variant:

1. Set `EXCHANGE_REPLAY_MCP_SECRET` and `EXCHANGE_REPLAY_AGENT_KEY` (16 or more random bytes each, different from each other), `EXCHANGE_REPLAY_AGENT_URL=http://agent:8002`.
2. `docker compose --profile mcp up -d --wait`. The MCP server mounts the data volume read-only and opens the database `mode=ro`; the app keeps the SQLite `-wal` and `-shm` files open (`EXCHANGE_REPLAY_KEEP_WAL=1`) because a reader on a read-only mount cannot open a WAL database without them.

Start the Postgres variant: run the app on Postgres, then provision the reader before the first start of `mcp-postgres` and again after a migration adds a table the tools read:

```
read -rs EXCHANGE_REPLAY_MCP_READER_PASSWORD && export EXCHANGE_REPLAY_MCP_READER_PASSWORD
psql -d exchange -f ops/postgres/mcp_reader.sql
```

`read -s` takes the password from the keyboard without echoing it, so it is in neither the command line, the process list nor shell history; a secrets manager that exports the variable into the shell does the same. psql reads it from the environment, and the script stops at its first error. Set `EXCHANGE_REPLAY_MCP_DATABASE_URL` to the `exchange_mcp_reader` login. `mcp-postgres` has no data mount. Both the app and `mcp-postgres` are given the same non-secret `EXCHANGE_REPLAY_DATABASE_TARGET` (`host:port/database`, default `postgres:5432/exchange`, the Compose database); the app (when scoped) and the reader each refuse to start if their URL points elsewhere, so the reader always serves the database the app writes. The URL may carry only `sslmode`, `connect_timeout` and `application_name` parameters (others, such as `host` or `dbname`, could redirect the connection), and each side also checks the database it actually reached. The reader must log in as `exchange_mcp_reader` itself, hold no table or column write privilege and belong to no other role, or it refuses to start; `ops/postgres/mcp_reader.sql` refuses to reuse a role that does.

Each MCP service is told only its backend (`EXCHANGE_REPLAY_MCP_BACKEND`, `sqlite` or `postgres`) and, through `EXCHANGE_REPLAY_APP_BACKEND`, whether the app is on Postgres. It never receives the app's writer URL. A service for the other backend than the app's refuses to start, a Postgres service refuses any login but `exchange_mcp_reader`, and `/health` (which Compose waits on) reads from the database, so a dead login or an empty mount never reports healthy.

Local **Live** is off in a scoped deployment: it launches its own model driver inside the API process, which holds the write store. Use Live on a standalone local app or the public demo.

Compose starts without any of these settings: the secrets are checked when the scoped services start, not when Compose reads the file. Rotating the secret needs the app and the MCP server restarted; tokens in flight die with it.

### Added latency per tool call

`python ops/measure_mcp_latency.py 200` times the five tools in process and against a server started as its own process on loopback (scratch SQLite, a fresh connection and handshake per call, the first use of each tool excluded). It does not include the extra hop to the agent worker, which is one local HTTP call per run, not per tool. Result on the development machine (Windows 11, Python 3.13, 200 calls per tool, milliseconds):

| | p50 | p95 |
| --- | --- | --- |
| In process | 7.12 | 11.94 |
| Over HTTP | 37.57 | 45.83 |
| Added | 30.5 | 33.9 |

These figures come from a run on a busy machine, straight after the test suite; an earlier run on an idle machine gave an added p95 of about 17 ms (p50 4.58 in process, 21.30 over HTTP). Expect tens of milliseconds added per tool call, mostly the fresh connection and handshake, and measure on the target host. The worker hop is not included.

Keeping one connection open per run would remove most of the HTTP cost and is not done.
