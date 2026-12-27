"""The agent's driver and read loop as their own process, holding no database login and no token-signing secret.

The API (which owns the store and the signing secret) mints a token for one customer and case and posts the run to this
worker. The worker runs the driver and the bounded read loop against the MCP read server with that token, and returns the
loop's verdict and the redacted spans it recorded. It authenticates the API with its own key, which cannot mint tokens
or open the database.
"""

from __future__ import annotations

import hmac
import math
import os
import threading
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from exchange_replay.agent.graph import ModelDriver, run_read_loop
from exchange_replay.domain.models import ReadSourceUnavailable
from exchange_replay.mcp_auth import MAX_TTL_SECONDS, MIN_SECRET_BYTES, check_secret, mint_token
from exchange_replay.mcp_server import ScopedRemoteClient, require_private_http
from exchange_replay.tracing import TraceManager

WORKER_HOSTS = frozenset({"agent"})
# A live model can take a while per step, and a run makes up to a dozen calls.
RUN_TIMEOUT_SECONDS = 300.0


class RunRequest(BaseModel):
    context: dict[str, Any]
    steps: int
    max_steps: int
    token: str


def build_worker_app(*, mcp_url: str, key: str, driver: ModelDriver) -> FastAPI:
    if len(key.encode()) < MIN_SECRET_BYTES:
        raise ValueError(f"The worker key must be at least {MIN_SECRET_BYTES} bytes")
    require_private_http(mcp_url, frozenset({"mcp"}))
    tracer = TraceManager(store=None, otlp_endpoint="")
    attach = getattr(driver, "attach_tracer", None)
    if attach is not None:
        attach(tracer)
    # Drivers keep per-run state in memory, so one run at a time.
    lock = threading.Lock()
    app = FastAPI(title="Exchange Replay agent worker")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/run")
    def run(body: RunRequest, authorization: str = Header(default="")) -> dict[str, Any]:
        scheme, _, presented = authorization.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(presented.encode(), key.encode()):
            raise HTTPException(status_code=401, detail={"code": "unauthorized"})
        with lock:
            try:
                result = run_read_loop(mcp=ScopedRemoteClient(mcp_url, body.token), driver=driver, context=body.context,
                                       steps=body.steps, max_steps=body.max_steps, tracer=tracer)
                tracer.flush()
                return {"result": result, "spans": tracer.exporter.take_all()}
            except ReadSourceUnavailable:
                raise HTTPException(status_code=503, detail={"code": "read_source_unavailable"})
            finally:
                # A failed run must leave nothing for the next run to inherit.
                tracer.exporter.take_all()

    return app


class AgentWorkerClient:
    """The API's side: mints one token per run, posts it to the worker and stores the spans that come back."""

    def __init__(self, url: str, key: str, secret: str, ttl: float = 300.0) -> None:
        self._url = require_private_http(url, WORKER_HOSTS).rstrip("/")
        if len(key.encode()) < MIN_SECRET_BYTES:
            raise ValueError(f"The worker key must be at least {MIN_SECRET_BYTES} bytes")
        if hmac.compare_digest(key.encode(), secret.encode()):
            raise ValueError("The worker key must differ from the token-signing secret, or the worker could mint tokens")
        if not (math.isfinite(ttl) and 0 < ttl <= MAX_TTL_SECONDS):
            raise ValueError(f"The token lifetime must be above 0 and at most {MAX_TTL_SECONDS:g} seconds")
        self._key = key
        self._secret = check_secret(secret)
        self._ttl = ttl

    def run_read_loop(self, *, context: dict[str, Any], steps: int, max_steps: int, tracer: TraceManager, span: Any) -> dict[str, Any]:
        token = mint_token(self._secret, customer_id=context["customer_id"], case_id=context["case_id"], ttl=self._ttl)
        try:
            # trust_env=False: an ambient HTTP_PROXY must not carry the worker key or the run token.
            with httpx.Client(trust_env=False, timeout=RUN_TIMEOUT_SECONDS) as http:
                response = http.post(
                    f"{self._url}/run", headers={"Authorization": f"Bearer {self._key}"},
                    json={"context": context, "steps": steps, "max_steps": max_steps, "token": token})
            if response.status_code != 200:
                raise ReadSourceUnavailable(f"worker_status_{response.status_code}")
            payload = response.json()
            result, spans = payload["result"], payload["spans"]
            if not isinstance(result, dict) or not isinstance(spans, list):
                raise ReadSourceUnavailable("worker_bad_payload")
        except ReadSourceUnavailable:
            raise
        except Exception as exc:
            raise ReadSourceUnavailable(type(exc).__name__) from None
        ctx = span.get_span_context()
        tracer.ingest_remote_spans(spans, case_id=context["case_id"], trace_id=format(ctx.trace_id, "032x"), parent_span_id=format(ctx.span_id, "016x"))
        return result


def worker_client_from_env(env: dict[str, str] | None = None) -> AgentWorkerClient | None:
    """The API's worker client when ``EXCHANGE_REPLAY_AGENT_URL`` is set, else None for the in-process loop."""
    env = dict(os.environ if env is None else env)
    url = env.get("EXCHANGE_REPLAY_AGENT_URL", "").strip()
    if not url:
        return None
    return AgentWorkerClient(url, env.get("EXCHANGE_REPLAY_AGENT_KEY", ""), env.get("EXCHANGE_REPLAY_MCP_SECRET", ""),
                             float(env.get("EXCHANGE_REPLAY_MCP_TOKEN_TTL", "300")))


def serve(env: dict[str, str] | None = None) -> None:
    import uvicorn

    from exchange_replay.agent.live import driver_from_env

    env = dict(os.environ if env is None else env)
    try:
        app = build_worker_app(mcp_url=env.get("EXCHANGE_REPLAY_MCP_URL", ""), key=env.get("EXCHANGE_REPLAY_AGENT_KEY", ""),
                               driver=driver_from_env(env, data_dir=env.get("EXCHANGE_REPLAY_DATA_DIR", ".local_data")))
    except ValueError as exc:
        raise SystemExit(str(exc))
    uvicorn.run(app, host=env.get("EXCHANGE_REPLAY_AGENT_HOST", "127.0.0.1"), port=int(env.get("EXCHANGE_REPLAY_AGENT_PORT", "8002")),
                log_level="warning")


if __name__ == "__main__":
    serve()
