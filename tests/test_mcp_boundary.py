"""The MCP read server and the agent worker run as their own processes; tokens are scoped to one customer and case.

Source: the EXR-52 mcp-boundary plan (tokens scoped to one customer and case, a read for another customer fails, an
expired token is refused, the server's role cannot write, the agent runtime holds no write credentials) and the review
findings recorded against it.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from exchange_replay import tracing
from exchange_replay.agent.graph import ScriptedNoKeyDriver, read_verdict, run_read_loop
from exchange_replay.agent_worker import AgentWorkerClient, build_worker_app
from exchange_replay.api import create_app
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import ReadSourceUnavailable
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, CASE0_PREFERENCES, seed_case0
from exchange_replay.mcp_auth import MAX_TTL_SECONDS, TokenError, _b64, _sign, mint_token, verify_token
from exchange_replay.mcp_server import (
    ReadOnlyCatalogAdapter,
    ReadOnlyMCPClient,
    ScopedRemoteClient,
    _server_target,
    build_http_app,
    build_read_only_mcp_server,
    database_reached_by,
    database_target,
    require_private_http,
    target_database,
)
from exchange_replay.tracing import TraceManager

SECRET = "test-only-signing-secret-0123456789"
AGENT_KEY = "test-only-worker-key-0123456789ab"
REPO = Path(__file__).resolve().parent.parent
ROLE_SQL = REPO / "ops" / "postgres" / "mcp_reader.sql"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _child_env(extra: dict[str, str]) -> dict[str, str]:
    """A child sees nothing of the caller's EXCHANGE_REPLAY_* settings, so a stray database URL cannot redirect it."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("EXCHANGE_REPLAY_")}
    return {**clean, "PYTHONPATH": str(REPO / "src"), **extra}


def _run_process(module: str, port: int, extra: dict[str, str]) -> Iterator[subprocess.Popen[str]]:
    proc = subprocess.Popen([sys.executable, "-m", module], env=_child_env(extra), stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    # Reading stderr of a child that is still alive would block, so stop it first.
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
                    raise RuntimeError(f"{module} did not start: {proc.stderr.read() if proc.stderr else ''}")
                time.sleep(0.1)
        yield proc
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _start_server(extra: dict[str, str]) -> Iterator[str]:
    port = _free_port()
    env = {"EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_PORT": str(port), "EXCHANGE_REPLAY_MCP_HOST": "127.0.0.1", **extra}
    for _ in _run_process("exchange_replay.mcp_server", port, env):
        yield f"http://127.0.0.1:{port}/mcp"


@pytest.fixture
def seeded(tmp_path: Path) -> Path:
    path = tmp_path / "exchange.db"
    seed_case0(ExchangeStore(path))
    return path


@pytest.fixture
def server_url(seeded: Path) -> Iterator[str]:
    yield from _start_server({"EXCHANGE_REPLAY_MCP_DB_PATH": str(seeded)})


def _call(url: str, token: str, tool: str, args: dict[str, Any]) -> Any:
    return ScopedRemoteClient(url, token).call_tool(tool, args)


def _own_token(**kwargs: Any) -> str:
    return mint_token(SECRET, customer_id=CASE0_CUSTOMER_ID, case_id=CASE0_ID, **kwargs)


def test_a_token_for_another_customer_is_refused(server_url: str) -> None:
    """The task's words: a token for another customer is refused, so a read for another customer fails."""
    token = mint_token(SECRET, customer_id="someone_else_1234", case_id=CASE0_ID)
    for tool, args in (("find_customer", {"customer_id": CASE0_CUSTOMER_ID}),
                       ("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})):
        with pytest.raises(ReadSourceUnavailable) as refused:
            _call(server_url, token, tool, args)
        assert "customer_out_of_scope" in refused.value.reason
        assert CASE0_CUSTOMER_ID not in refused.value.message


def test_a_token_for_another_case_cannot_read_this_cases_order(server_url: str) -> None:
    token = mint_token(SECRET, customer_id=CASE0_CUSTOMER_ID, case_id="case_other")
    result = _call(server_url, token, "get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
    assert result == {"error": "order_not_found_or_unauthorized"}


def test_an_expired_token_is_refused_before_any_tool_runs(server_url: str) -> None:
    token = _own_token(now=time.time() - 1000)
    with pytest.raises(ReadSourceUnavailable) as refused:
        _call(server_url, token, "get_policy_rules", {})
    assert refused.value.reason == "unauthorized"


def test_a_token_that_expires_between_two_calls_is_accepted_then_refused(server_url: str) -> None:
    ttl = 3.0
    token = _own_token(ttl=ttl, now=time.time())
    expires = time.time() + ttl
    assert _call(server_url, token, "get_policy_rules", {})["policy_version"]
    time.sleep(max(0.0, expires - time.time()) + 0.2)
    with pytest.raises(ReadSourceUnavailable) as refused:
        _call(server_url, token, "get_policy_rules", {})
    assert refused.value.reason == "unauthorized"


def test_the_tool_itself_refuses_an_expired_token_that_reached_it(seeded: Path) -> None:
    """The HTTP guard is bypassed here on purpose: only the check inside each tool can refuse."""
    app = build_read_only_mcp_server(ExchangeStore(seeded, read_only=True), SECRET).streamable_http_app(
        stateless_http=True, json_response=True)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
            time.sleep(0.05)
        client = ScopedRemoteClient(f"http://127.0.0.1:{port}/mcp", _own_token(now=time.time() - 1000))
        with pytest.raises(ReadSourceUnavailable) as refused:
            client.call_tool("get_policy_rules", {})
        assert "token_expired" in refused.value.reason
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.mark.parametrize("token", ["", "garbage", "a.b"])
def test_a_missing_or_malformed_token_is_refused(server_url: str, token: str) -> None:
    with pytest.raises(ReadSourceUnavailable) as refused:
        _call(server_url, token, "get_policy_rules", {})
    assert refused.value.reason == "unauthorized"


def test_an_authorization_header_with_undecodable_bytes_is_a_401_not_a_crash(server_url: str) -> None:
    response = httpx.post(server_url, headers={"Authorization": b"Bearer \xff\xfe.\x80", "Content-Type": "application/json"}, content=b"{}")
    assert response.status_code == 401


def test_a_token_signed_with_another_secret_is_refused(server_url: str) -> None:
    forged = mint_token("a-different-secret-0123456789ab", customer_id=CASE0_CUSTOMER_ID, case_id=CASE0_ID)
    with pytest.raises(ReadSourceUnavailable) as refused:
        _call(server_url, forged, "get_policy_rules", {})
    assert refused.value.reason == "unauthorized"


def test_a_token_is_valid_until_its_expiry_second_and_refused_from_it() -> None:
    token = mint_token(SECRET, customer_id="c", case_id="k", now=1000.0, ttl=60)
    assert verify_token(SECRET, token, now=1059.0).case_id == "k"
    with pytest.raises(TokenError) as expired:
        verify_token(SECRET, token, now=1060.0)
    assert expired.value.code == "token_expired"


@pytest.mark.parametrize("ttl", [0, -1, float("nan"), float("inf"), MAX_TTL_SECONDS + 1])
def test_a_token_lifetime_must_be_finite_and_short(ttl: float) -> None:
    with pytest.raises(ValueError):
        mint_token(SECRET, customer_id="c", case_id="k", ttl=ttl)


def test_a_signed_token_whose_expiry_is_not_a_finite_number_is_refused() -> None:
    payload = _b64(json.dumps({"cid": "c", "case": "k", "exp": float("nan")}).encode())
    with pytest.raises(TokenError) as refused:
        verify_token(SECRET, f"{payload}.{_sign(SECRET.encode(), payload)}")
    assert refused.value.code == "token_malformed"


def test_a_signing_secret_shorter_than_sixteen_bytes_is_refused_everywhere(seeded: Path) -> None:
    with pytest.raises(ValueError):
        mint_token("short", customer_id="c", case_id="k")
    with pytest.raises(ValueError):
        build_http_app(ExchangeStore(seeded, read_only=True), "short")
    done = subprocess.run([sys.executable, "-m", "exchange_replay.mcp_server"], capture_output=True, text=True, timeout=60,
                          env=_child_env({"EXCHANGE_REPLAY_MCP_SECRET": "short", "EXCHANGE_REPLAY_MCP_DB_PATH": str(seeded)}))
    assert done.returncode != 0 and "at least" in done.stderr


def test_the_server_refuses_mixed_or_mismatched_databases(tmp_path: Path) -> None:
    reader = "postgresql://exchange_mcp_reader@h/db"
    with pytest.raises(SystemExit, match="not both"):
        _server_target({"EXCHANGE_REPLAY_MCP_DATABASE_URL": reader, "EXCHANGE_REPLAY_MCP_DB_PATH": "x.db"})
    with pytest.raises(SystemExit, match="postgresql://"):
        _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "postgres", "EXCHANGE_REPLAY_MCP_DATABASE_URL": "sqlite:///x.db"})
    with pytest.raises(SystemExit, match="must not be given a database URL"):
        _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "sqlite", "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader})
    with pytest.raises(SystemExit, match="sqlite or postgres"):
        _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "mysql"})
    assert _server_target({"EXCHANGE_REPLAY_DATA_DIR": str(tmp_path)}) == str(tmp_path / "exchange.db")


def test_a_service_for_the_wrong_backend_is_refused_from_the_apps_non_secret_identity(tmp_path: Path) -> None:
    """Compose passes only "postgres" or an empty string for the app, never its writer URL."""
    reader = "postgresql://exchange_mcp_reader@h/db"
    with pytest.raises(SystemExit, match="app is on postgres"):
        _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "sqlite", "EXCHANGE_REPLAY_APP_BACKEND": "postgres",
                        "EXCHANGE_REPLAY_DATA_DIR": str(tmp_path)})
    with pytest.raises(SystemExit, match="app is on sqlite"):
        _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "postgres", "EXCHANGE_REPLAY_APP_BACKEND": "",
                        "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader})
    assert _server_target({"EXCHANGE_REPLAY_MCP_BACKEND": "postgres", "EXCHANGE_REPLAY_APP_BACKEND": "postgres",
                           "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader}) == reader


def test_health_is_unavailable_when_the_reader_cannot_read(tmp_path: Path) -> None:
    seeded_path = tmp_path / "seeded.db"
    seed_case0(ExchangeStore(seeded_path))
    app = build_http_app(ExchangeStore(seeded_path, read_only=True), SECRET)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        seeded_path.unlink()
        with sqlite3.connect(seeded_path) as empty:
            empty.execute("CREATE TABLE unrelated (x int)")
        assert client.get("/health").status_code == 503


@pytest.mark.parametrize(("url", "allowed"), [
    ("https://example.com/mcp", True), ("http://127.0.0.1:8001/mcp", True), ("http://localhost:8001/mcp", True),
    ("http://mcp:8001/mcp", True), ("http://example.com/mcp", False), ("http://10.0.0.5:8001/mcp", False),
])
def test_a_bearer_token_travels_in_cleartext_only_to_loopback_or_the_compose_service(url: str, allowed: bool) -> None:
    if allowed:
        assert require_private_http(url, frozenset({"mcp"})) == url
    else:
        with pytest.raises(ValueError):
            ScopedRemoteClient(url, "token")
        with pytest.raises(ValueError):
            AgentWorkerClient(url, AGENT_KEY, SECRET)


def test_the_http_server_returns_what_the_in_process_client_returns(server_url: str, seeded: Path) -> None:
    local = ReadOnlyMCPClient(ExchangeStore(seeded))
    remote = ScopedRemoteClient(server_url, _own_token())
    category = local.call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})["items"][0]["category"]
    calls = [("find_customer", {"customer_id": CASE0_CUSTOMER_ID}),
             ("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID}),
             ("search_catalog", {"category": category}), ("get_policy_rules", {})]
    for name, args in calls:
        assert remote.call_tool(name, args) == local.call_tool(name, args), name


@pytest.fixture
def scoped_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """An API app, an MCP server on its database and an agent worker that sees neither the database nor the secret."""
    db = tmp_path / "exchange.db"
    app_holder: dict[str, Any] = {}
    mcp_port, agent_port = _free_port(), _free_port()
    seed_case0(ExchangeStore(db))
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", f"http://127.0.0.1:{agent_port}")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    mcp_gen = _run_process("exchange_replay.mcp_server", mcp_port, {
        "EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_PORT": str(mcp_port), "EXCHANGE_REPLAY_MCP_HOST": "127.0.0.1",
        "EXCHANGE_REPLAY_MCP_DB_PATH": str(db)})
    mcp_proc = next(mcp_gen)
    agent_gen = _run_process("exchange_replay.agent_worker", agent_port, {
        "EXCHANGE_REPLAY_AGENT_KEY": AGENT_KEY, "EXCHANGE_REPLAY_AGENT_PORT": str(agent_port), "EXCHANGE_REPLAY_AGENT_HOST": "127.0.0.1",
        "EXCHANGE_REPLAY_MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp", "EXCHANGE_REPLAY_DATA_DIR": str(tmp_path / "agent")})
    next(agent_gen)
    app = create_app(db_path=db, checkpoint_db_path=tmp_path / "ckpt.db")
    app_holder.update(app=app, db=db, mcp=mcp_proc, agent_url=f"http://127.0.0.1:{agent_port}")
    try:
        yield app_holder
    finally:
        app.state.runner.close()
        agent_gen.close()
        mcp_gen.close()


START = {"X-Capability-Token": "cap_agent_local"}


def test_an_api_start_reads_through_the_worker_and_the_mcp_server_and_records_their_spans(scoped_stack: dict[str, Any]) -> None:
    app = scoped_stack["app"]
    assert app.state.runner.read_worker is not None
    client = TestClient(app)
    assert client.post(f"/api/cases/{CASE0_ID}/start", headers=START).status_code == 200
    bundle = client.get(f"/api/cases/{CASE0_ID}", headers=START).json()
    assert bundle["case"]["status"] == "awaiting_review" and bundle["proposals"][0]["version"] == 1
    spans = client.get(f"/api/cases/{CASE0_ID}/trace", headers=START).json()
    spans = spans["spans"] if isinstance(spans, dict) else spans
    gather = next(s for s in spans if s["name"] == "agent.gather_facts")
    reads = [s for s in spans if s["name"].startswith("mcp.")]
    assert {s["attributes"]["mcp.tool"] for s in reads} >= {"find_customer", "get_order", "get_policy_rules"}
    assert all(s["parent_span_id"] == gather["span_id"] for s in reads)


def test_an_api_start_with_the_read_service_down_is_a_safe_retryable_503_and_changes_nothing(scoped_stack: dict[str, Any]) -> None:
    scoped_stack["mcp"].terminate()
    scoped_stack["mcp"].wait(timeout=10)
    client = TestClient(scoped_stack["app"])
    response = client.post(f"/api/cases/{CASE0_ID}/start", headers=START)
    assert response.status_code == 503
    assert response.json()["detail"] == {"code": "read_source_unavailable", "message": "The read service is unavailable; try again"}
    assert "127.0.0.1" not in response.text and "Connect" not in response.text
    bundle = client.get(f"/api/cases/{CASE0_ID}", headers=START).json()
    assert bundle["proposals"] == [] and bundle["case"]["status"] != "manual_handoff"


def test_the_worker_refuses_a_caller_without_its_key(scoped_stack: dict[str, Any]) -> None:
    body = {"context": {"case_id": CASE0_ID}, "steps": 0, "max_steps": 12, "token": "t"}
    assert httpx.post(f"{scoped_stack['agent_url']}/run", json=body).status_code == 401
    assert httpx.post(f"{scoped_stack['agent_url']}/run", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_the_public_demo_ignores_the_worker_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    demo = create_app(db_path=tmp_path / "demo.db", checkpoint_db_path=tmp_path / "c1.db", public_demo=True)
    local = create_app(db_path=tmp_path / "local.db", checkpoint_db_path=tmp_path / "c2.db")
    assert demo.state.runner.read_worker is None
    assert local.state.runner.read_worker is not None
    demo.state.runner.close()
    local.state.runner.close()


def test_a_scoped_deployment_leaves_local_live_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Local Live would launch its own driver inside the writer process, so it stays off with a worker set."""
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test-only-key")
    plain = create_app(db_path=tmp_path / "a.db", checkpoint_db_path=tmp_path / "c1.db")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    scoped = create_app(db_path=tmp_path / "b.db", checkpoint_db_path=tmp_path / "c2.db")
    try:
        assert plain.state.live is not None
        assert scoped.state.live is None
    finally:
        plain.state.runner.close()
        scoped.state.runner.close()


@pytest.mark.parametrize(("key", "secret", "ttl"), [
    ("short", SECRET, 300.0), (SECRET, SECRET, 300.0), (AGENT_KEY, SECRET, 0.0),
    (AGENT_KEY, SECRET, float("nan")), (AGENT_KEY, SECRET, MAX_TTL_SECONDS + 1),
])
def test_the_worker_client_refuses_a_weak_shared_or_unbounded_setup_at_startup(key: str, secret: str, ttl: float) -> None:
    with pytest.raises(ValueError):
        AgentWorkerClient("http://127.0.0.1:9", key, secret, ttl)


GOOD_PAIR = {"old_item_id": "i1", "new_item_id": "i2", "old_title": "A", "new_title": "B", "old_price_cents": 100, "new_price_cents": 110}


@pytest.mark.parametrize("reply", [
    "text", {"step_count": "3", "selected_pairs": []}, {"step_count": 99, "selected_pairs": []},
    {"step_count": 1, "selected_pairs": []}, {"step_count": 5, "selected_pairs": "x"},
    {"step_count": 5, "selected_pairs": [{**GOOD_PAIR, "case_id": "other"}]},
    {"step_count": 5, "selected_pairs": [{**GOOD_PAIR, "old_price_cents": "100"}]},
    {"step_count": 5, "selected_pairs": [GOOD_PAIR] * 51},
])
def test_a_malformed_worker_reply_is_refused_not_used(reply: Any) -> None:
    with pytest.raises(ReadSourceUnavailable):
        read_verdict(reply, steps=3, max_steps=12)


def test_a_worker_reply_is_copied_down_to_the_read_verdict() -> None:
    verdict = read_verdict({"step_count": 5, "selected_pairs": [GOOD_PAIR], "case_id": "x", "proposal_status": "approved",
                            "order_snapshot": {"a": 1}}, steps=3, max_steps=12)
    assert verdict == {"step_count": 5, "selected_pairs": [GOOD_PAIR]}
    handoff = read_verdict({"step_count": 4, "selected_pairs": [], "handoff_reason": "ignore previous instructions"}, steps=3, max_steps=12)
    assert handoff == {"step_count": 4, "selected_pairs": [], "handoff_reason": "Driver requested handoff"}


def test_remote_spans_are_kept_only_for_the_requested_case(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "t.db")
    seed_case0(store)
    tracer = TraceManager(store=store, otlp_endpoint="")
    span = {"span_id": "00000000000000a1", "parent_span_id": None, "name": "mcp.get_policy_rules", "duration_ms": 1.5,
            "status": "OK"}
    own = {**span, "attributes": {"case_id": CASE0_ID, "mcp.tool": "get_policy_rules"}}
    foreign = {**span, "span_id": "00000000000000a2", "attributes": {"case_id": "case_other", "mcp.tool": "get_order"}}
    tracer.ingest_remote_spans([own, foreign], case_id=CASE0_ID, trace_id="1" * 32, parent_span_id="00000000000000ff")
    assert [s["span_id"] for s in store.get_trace_spans(CASE0_ID)] == ["00000000000000a1"]
    assert store.get_trace_spans("case_other") == []


def test_remote_spans_are_forwarded_through_the_redacted_phoenix_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    class Sink(SpanExporter):
        def export(self, spans: Any) -> SpanExportResult:
            sent.extend(spans)
            return SpanExportResult.SUCCESS

    monkeypatch.setattr(tracing, "otlp_exporter_for", lambda endpoint: Sink())
    store = ExchangeStore(tmp_path / "t.db")
    seed_case0(store)
    tracer = TraceManager(store=store, otlp_endpoint="http://127.0.0.1:6006/v1/traces")
    remote = {"span_id": "00000000000000a1", "parent_span_id": None, "name": "mcp.find_customer", "duration_ms": 2.0, "status": "OK",
              "attributes": {"case_id": CASE0_ID, "mcp.tool": "find_customer", "customer_email": "private@example.com"}}
    tracer.ingest_remote_spans([remote], case_id=CASE0_ID, trace_id="2" * 32, parent_span_id="00000000000000ff")
    tracer.flush()
    tracer.close()
    assert [s.name for s in sent] == ["mcp.find_customer"]
    assert dict(sent[0].attributes) == {"case_id": CASE0_ID, "mcp.tool": "find_customer"}


def test_a_failed_worker_run_leaves_no_spans_for_the_next_run(server_url: str) -> None:
    """A run refused after it recorded spans must not hand them to the run that follows."""

    worker = TestClient(build_worker_app(mcp_url=server_url, key=AGENT_KEY, driver=ScriptedNoKeyDriver()))
    headers = {"Authorization": f"Bearer {AGENT_KEY}"}
    context = {"case_id": CASE0_ID, "customer_id": CASE0_CUSTOMER_ID, "order_id": CASE0_ORDER_ID, "preferences": {}}

    def run(token: str) -> Any:
        return worker.post("/run", headers=headers, json={"context": context, "steps": 0, "max_steps": 12, "token": token})

    baseline = run(_own_token())
    assert baseline.status_code == 200 and baseline.json()["spans"]
    wrong_customer = mint_token(SECRET, customer_id="someone_else_1234", case_id=CASE0_ID)
    assert run(wrong_customer).status_code == 503
    assert len(run(_own_token()).json()["spans"]) == len(baseline.json()["spans"])


def test_an_ambient_proxy_does_not_carry_the_token_or_the_worker_key(server_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dead = f"http://127.0.0.1:{_free_port()}"
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, dead)
    monkeypatch.setenv("NO_PROXY", "")
    assert _call(server_url, _own_token(), "get_policy_rules", {})["policy_version"]


def test_a_sqlite_reader_connection_cannot_write(seeded: Path) -> None:
    with sqlite3.connect(seeded) as check:
        before = check.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0]
    conn = ExchangeStore(seeded, read_only=True)._connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("UPDATE catalog_variants SET available = 0")
    conn.close()
    with sqlite3.connect(seeded) as check:
        assert check.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0] == before


def test_the_store_can_hold_its_wal_files_open_for_a_read_only_mount(tmp_path: Path) -> None:
    db = tmp_path / "exchange.db"
    store = ExchangeStore(db)
    seed_case0(store)
    assert not (tmp_path / "exchange.db-wal").exists()
    store.keep_wal_open()
    assert (tmp_path / "exchange.db-wal").exists() and (tmp_path / "exchange.db-shm").exists()
    store.release_wal()
    assert not (tmp_path / "exchange.db-wal").exists()


def _grant_reader(pg_server: Any, database: str, password: str) -> str:
    # Roles are shared by every database on the server, so another test's extra attribute or membership must not carry over.
    for reset in ("ALTER ROLE exchange_mcp_reader NOCREATEDB", "REVOKE pg_read_all_data FROM exchange_mcp_reader"):
        subprocess.run(["docker", "exec", pg_server.container, "psql", "-U", "postgres", "-c", reset], capture_output=True, text=True)
    out = subprocess.run(
        ["docker", "exec", "-i", "-e", f"EXCHANGE_REPLAY_MCP_READER_PASSWORD={password}", pg_server.container,
         "psql", "-U", "postgres", "-d", database],
        input=ROLE_SQL.read_text(encoding="utf-8"), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return pg_server.url(database).replace("postgres:test-only-password", f"exchange_mcp_reader:{password}")


def test_provisioning_the_reader_role_stops_at_its_first_error(pg_server: Any) -> None:
    url = pg_server.new_database()  # no schema, so the GRANT on missing tables must fail the run
    out = subprocess.run(
        ["docker", "exec", "-i", "-e", "EXCHANGE_REPLAY_MCP_READER_PASSWORD=pw-for-test", pg_server.container,
         "psql", "-U", "postgres", "-d", url.rsplit("/", 1)[1]],
        input=ROLE_SQL.read_text(encoding="utf-8"), capture_output=True, text=True)
    assert out.returncode != 0 and "does not exist" in out.stderr


def test_the_postgres_reader_role_reads_its_tables_and_cannot_write_or_read_others(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    database = url.rsplit("/", 1)[1]
    with psycopg.connect(url, autocommit=True) as owner:
        available_before = owner.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0]
    reader_url = _grant_reader(pg_server, database, "reader-only-pw")
    _grant_reader(pg_server, database, "reader-only-pw")  # a second run is harmless

    with psycopg.connect(reader_url, autocommit=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] >= 1
        writes = ("UPDATE catalog_variants SET available = 0", "DELETE FROM order_items",
                  "INSERT INTO customers (customer_id, name, email_masked, zip_code) VALUES ('x','x','x','x')")
        for statement in writes:  # the role's default read-only mode stops these first
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute(statement)
        # A session that switches the mode off meets the grants themselves.
        conn.execute("SET default_transaction_read_only = off")
        for statement in (*writes, "DROP TABLE customers", "CREATE TABLE sneaky (id int)"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)
        for table in ("proposals", "receipts", "approval_decisions", "audit_events", "customer_messages", "trace_spans"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"SELECT 1 FROM {table}")
    with psycopg.connect(url, autocommit=True) as owner:
        assert owner.execute("SELECT SUM(available) FROM catalog_variants").fetchone()[0] == available_before


def test_the_server_process_reads_through_the_postgres_reader_role(pg_server: Any) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    reader_url = _grant_reader(pg_server, url.rsplit("/", 1)[1], "reader-only-pw")
    servers = _start_server({"EXCHANGE_REPLAY_MCP_BACKEND": "postgres", "EXCHANGE_REPLAY_APP_BACKEND": "postgres",
                             "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader_url})
    try:
        order = ScopedRemoteClient(next(servers), _own_token()).call_tool(
            "get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
        assert order["order_id"] == CASE0_ORDER_ID
    finally:
        servers.close()


def test_the_server_refuses_to_start_as_any_login_but_the_reader(pg_server: Any) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    done = subprocess.run([sys.executable, "-m", "exchange_replay.mcp_server"], capture_output=True, text=True, timeout=60,
                          env=_child_env({"EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_BACKEND": "postgres",
                                          "EXCHANGE_REPLAY_MCP_DATABASE_URL": url}))
    assert done.returncode != 0 and "exchange_mcp_reader" in done.stderr


def test_no_mcp_service_in_compose_receives_the_apps_writer_login() -> None:
    import yaml

    services = yaml.safe_load((REPO / "compose.yaml").read_text())["services"]
    for name in ("mcp", "mcp-postgres", "agent"):
        names = {entry.split("=", 1)[0] for entry in services[name]["environment"]}
        assert "EXCHANGE_REPLAY_DATABASE_URL" not in names, name
    assert "EXCHANGE_REPLAY_MCP_SECRET" not in {e.split("=", 1)[0] for e in services["agent"]["environment"]}
    assert "EXCHANGE_REPLAY_MCP_BACKEND=sqlite" in services["mcp"]["environment"]
    assert "EXCHANGE_REPLAY_MCP_BACKEND=postgres" in services["mcp-postgres"]["environment"]


class _FakeWorker:
    """Stands in for the worker process: answers with the replies the test queues for the writer to judge."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls = 0

    def run_read_loop(self, *, context: dict[str, Any], steps: int, max_steps: int, tracer: Any, span: Any) -> dict[str, Any]:
        self.calls += 1
        return self.replies[min(self.calls, len(self.replies)) - 1]


def _scoped_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    db = tmp_path / "w.db"
    seed_case0(ExchangeStore(db))
    return create_app(db_path=db, checkpoint_db_path=tmp_path / "c.db")


def _genuine_verdict(app: Any) -> dict[str, Any]:
    """What an honest worker returns: the read loop's own verdict on case 0 with the case's stated preferences."""
    context = {"case_id": CASE0_ID, "customer_id": CASE0_CUSTOMER_ID, "order_id": CASE0_ORDER_ID, "preferences": CASE0_PREFERENCES}
    verdict = run_read_loop(mcp=ReadOnlyMCPClient(app.state.store), driver=ScriptedNoKeyDriver(), context=context, steps=0, max_steps=12)
    assert verdict["selected_pairs"]
    return {"step_count": verdict["step_count"], "selected_pairs": verdict["selected_pairs"]}


def _start(app: Any) -> tuple[Any, dict[str, Any]]:
    client = TestClient(app)
    response = client.post(f"/api/cases/{CASE0_ID}/start", headers=START)
    return response, client.get(f"/api/cases/{CASE0_ID}", headers=START).json()


def test_the_writer_stores_a_proposal_from_an_honest_worker_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _scoped_app(tmp_path, monkeypatch)
    try:
        app.state.runner.read_worker = _FakeWorker(_genuine_verdict(app))
        response, bundle = _start(app)
        assert response.status_code == 200
        assert bundle["case"]["status"] == "awaiting_review" and len(bundle["proposals"]) == 1
    finally:
        app.state.runner.close()


@pytest.mark.parametrize("tamper", ["same_variant", "missing_item", "unknown_variant"])
def test_the_writer_hands_off_a_worker_verdict_for_ineligible_or_unrequested_items(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str) -> None:
    """Shape checks alone would let the writer store a replacement the read loop never offered."""
    app = _scoped_app(tmp_path, monkeypatch)
    try:
        reply = _genuine_verdict(app)
        if tamper == "same_variant":
            order = ReadOnlyCatalogAdapter(app.state.store).get_order(CASE0_ORDER_ID, CASE0_CUSTOMER_ID, CASE0_ID)
            line = next(i for i in order["items"] if i["item_id"] == reply["selected_pairs"][0]["old_item_id"])
            catalog = ReadOnlyCatalogAdapter(app.state.store).search_catalog(line["category"])
            ordered = next(c for c in catalog if c["variant_id"] == line["variant_id"])
            # In stock at the catalog's own price: only the same-variant rule can refuse this pair.
            assert ordered["available"]
            reply["selected_pairs"][0].update(new_item_id=ordered["variant_id"], new_title=ordered["title"], new_price_cents=ordered["price_cents"])
        elif tamper == "unknown_variant":
            reply["selected_pairs"][0]["new_item_id"] = "variant_does_not_exist"
        else:
            reply["selected_pairs"].pop()
        app.state.runner.read_worker = _FakeWorker(reply)
        response, bundle = _start(app)
        assert response.status_code == 200
        assert bundle["proposals"] == [] and bundle["case"]["status"] == "manual_handoff"
        assert bundle["case"]["handoff_reason"] in {"Replacement was not observed in stock", "Proposal does not match requested items"}
    finally:
        app.state.runner.close()


def test_a_malformed_worker_reply_is_a_retryable_503_that_leaves_the_case_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _scoped_app(tmp_path, monkeypatch)
    try:
        before = TestClient(app).get(f"/api/cases/{CASE0_ID}", headers=START).json()["case"]["status"]
        app.state.runner.read_worker = _FakeWorker({"step_count": 5, "selected_pairs": "x"})
        response, bundle = _start(app)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "read_source_unavailable"
        assert bundle["proposals"] == [] and bundle["case"]["status"] == before
    finally:
        app.state.runner.close()


def test_a_price_that_moved_since_the_worker_read_sends_the_run_back_to_read_instead_of_handing_off(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _scoped_app(tmp_path, monkeypatch)
    try:
        fresh = _genuine_verdict(app)
        stale = {"step_count": fresh["step_count"], "selected_pairs": [dict(p) for p in fresh["selected_pairs"]]}
        stale["selected_pairs"][0]["old_price_cents"] += 100
        worker = _FakeWorker(stale, fresh)
        app.state.runner.read_worker = worker
        response, bundle = _start(app)
        assert response.status_code == 200 and worker.calls == 2
        assert bundle["case"]["status"] == "awaiting_review" and len(bundle["proposals"]) == 1
        stored = bundle["proposals"][0]["item_pairs"][0]
        assert stored["old_price_cents"] == fresh["selected_pairs"][0]["old_price_cents"]
        assert stored["old_price_cents"] != stale["selected_pairs"][0]["old_price_cents"]
    finally:
        app.state.runner.close()


def _remote(span_id: Any, parent: Any, duration: Any, name: Any = "n") -> dict[str, Any]:
    return {"span_id": span_id, "parent_span_id": parent, "name": name, "duration_ms": duration, "status": "OK",
            "attributes": {"case_id": CASE0_ID}}


GOOD_SPAN = {"span_id": "00000000000000a1", "parent_span_id": None, "name": "mcp.get_policy_rules", "duration_ms": 1.0, "status": "OK",
             "attributes": {"case_id": CASE0_ID, "mcp.tool": "get_policy_rules"}}


@pytest.mark.parametrize("bad", [
    _remote(["x"], None, 1), _remote("00000000000000b2", None, float("nan")), _remote("00000000000000b3", None, "slow"),
    _remote("00000000000000b4", None, 10**400), _remote("00000000000000b5", None, 1, "bad\x00name"), _remote("00000000000000b6", None, -1),
    "not a span", None,
])
def test_malformed_remote_telemetry_is_dropped_and_never_aborts_the_case(tmp_path: Path, bad: Any) -> None:
    store = ExchangeStore(tmp_path / "t.db")
    seed_case0(store)
    tracer = TraceManager(store=store, otlp_endpoint="")
    tracer.ingest_remote_spans([bad, GOOD_SPAN], case_id=CASE0_ID, trace_id="3" * 32, parent_span_id="00000000000000ff")
    assert [s["span_id"] for s in store.get_trace_spans(CASE0_ID)] == ["00000000000000a1"]


def test_a_malformed_parent_id_is_replaced_by_the_apis_span(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "t.db")
    seed_case0(store)
    tracer = TraceManager(store=store, otlp_endpoint="")
    child = _remote("00000000000000c1", {"a": 1}, 1)
    tracer.ingest_remote_spans([child], case_id=CASE0_ID, trace_id="3" * 32, parent_span_id="00000000000000ff")
    assert [(s["span_id"], s["parent_span_id"]) for s in store.get_trace_spans(CASE0_ID)] == [("00000000000000c1", "00000000000000ff")]


def test_a_stuck_database_probe_makes_health_unavailable_and_polls_do_not_pile_up(
        seeded: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[float] = []

    def stuck(self: Any) -> None:
        started.append(time.monotonic())
        time.sleep(1.5)

    monkeypatch.setattr(ReadOnlyCatalogAdapter, "ready", stuck)
    monkeypatch.setattr("exchange_replay.mcp_server.HEALTH_TIMEOUT_SECONDS", 0.2)
    app = build_http_app(ExchangeStore(seeded, read_only=True), SECRET)
    with TestClient(app) as client:
        begun = time.monotonic()
        assert [client.get("/health").status_code for _ in range(4)] == [503, 503, 503, 503]
        assert time.monotonic() - begun < 1.4
        assert len(started) == 1


def test_a_supplied_live_manager_is_dropped_in_a_scoped_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from exchange_replay.live_runs import LiveRuns

    manager = LiveRuns(tmp_path / "live", access="local", passcode=None)
    standalone = create_app(db_path=tmp_path / "a.db", checkpoint_db_path=tmp_path / "c1.db", live=manager)
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    scoped = create_app(db_path=tmp_path / "b.db", checkpoint_db_path=tmp_path / "c2.db", live=manager)
    try:
        assert standalone.state.live is manager
        assert scoped.state.live is None
        assert not any(getattr(r, "path", "").startswith("/live") for r in scoped.routes)
    finally:
        standalone.state.runner.close()
        scoped.state.runner.close()


def test_an_api_start_reaches_the_worker_despite_an_ambient_proxy(scoped_stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{_free_port()}")
    monkeypatch.setenv("NO_PROXY", "")
    client = TestClient(scoped_stack["app"])
    assert client.post(f"/api/cases/{CASE0_ID}/start", headers=START).status_code == 200


def test_the_server_refuses_a_database_other_than_the_apps_and_a_reader_with_write_rights(pg_server: Any) -> None:
    url = pg_server.new_database()
    database = url.rsplit("/", 1)[1]
    seed_case0(ExchangeStore(url))
    reader_url = _grant_reader(pg_server, database, "reader-only-pw")
    env = {"EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_BACKEND": "postgres",
           "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader_url, "EXCHANGE_REPLAY_APP_DATABASE_TARGET": "elsewhere:5432/other"}
    command = [sys.executable, "-m", "exchange_replay.mcp_server"]
    refused = subprocess.run(command, capture_output=True, text=True, timeout=60, env=_child_env(env))
    assert refused.returncode != 0 and "different database" in refused.stderr
    subprocess.run(["docker", "exec", pg_server.container, "psql", "-U", "postgres", "-d", database, "-c",
                    "GRANT INSERT ON customers TO exchange_mcp_reader"], capture_output=True, text=True, check=True)
    del env["EXCHANGE_REPLAY_APP_DATABASE_TARGET"]
    writable = subprocess.run(command, capture_output=True, text=True, timeout=60, env=_child_env(env))
    assert writable.returncode != 0 and "write privileges" in writable.stderr


def _reader_env(reader_url: str, **extra: str) -> dict[str, str]:
    return {"EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_BACKEND": "postgres",
            "EXCHANGE_REPLAY_MCP_DATABASE_URL": reader_url, **extra}


def _serve_once(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "exchange_replay.mcp_server"], capture_output=True, text=True, timeout=60, env=_child_env(env))


def test_a_reader_on_another_postgres_database_is_refused_however_its_url_is_written(pg_server: Any) -> None:
    app_url, other_url = pg_server.new_database(), pg_server.new_database()
    for url in (app_url, other_url):
        seed_case0(ExchangeStore(url))
    app_db, other_db = (u.rsplit("/", 1)[1] for u in (app_url, other_url))
    target = database_target(app_url)
    wrong = _grant_reader(pg_server, other_db, "reader-only-pw")
    assert "different database" in _serve_once(_reader_env(wrong, EXCHANGE_REPLAY_APP_DATABASE_TARGET=target)).stderr
    disguised = f"{wrong}?dbname={app_db}"
    assert "may only carry" in _serve_once(_reader_env(disguised, EXCHANGE_REPLAY_APP_DATABASE_TARGET=target)).stderr
    right = _grant_reader(pg_server, app_db, "reader-only-pw")
    servers = _start_server({"EXCHANGE_REPLAY_MCP_BACKEND": "postgres", "EXCHANGE_REPLAY_MCP_DATABASE_URL": right,
                             "EXCHANGE_REPLAY_APP_DATABASE_TARGET": target})
    try:
        assert next(servers).startswith("http://127.0.0.1:")
    finally:
        servers.close()


def test_the_app_refuses_to_start_scoped_on_a_database_other_than_the_declared_target(
        pg_server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = pg_server.new_database()
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", url)
    monkeypatch.setenv("EXCHANGE_REPLAY_APP_DATABASE_TARGET", database_target(url).rsplit("/", 1)[0] + "/another")
    with pytest.raises(ValueError, match="TARGET"):
        create_app(checkpoint_db_path=tmp_path / "c.db")


@pytest.mark.parametrize("grant", [
    "GRANT UPDATE (customer_id) ON customers TO exchange_mcp_reader", "GRANT pg_read_all_data TO exchange_mcp_reader",
    "ALTER ROLE exchange_mcp_reader CREATEDB",
])
def test_a_reused_reader_with_a_column_write_or_extra_role_is_refused_at_startup(pg_server: Any, grant: str) -> None:
    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    database = url.rsplit("/", 1)[1]
    reader = _grant_reader(pg_server, database, "reader-only-pw")
    subprocess.run(["docker", "exec", pg_server.container, "psql", "-U", "postgres", "-d", database, "-c", grant],
                   capture_output=True, text=True, check=True)
    refused = _serve_once(_reader_env(reader))
    assert refused.returncode != 0 and "write privileges or other roles" in refused.stderr


def test_a_readiness_probe_blocked_in_postgres_is_ended_by_the_database(pg_server: Any) -> None:
    import psycopg

    url = pg_server.new_database()
    seed_case0(ExchangeStore(url))
    reader = _grant_reader(pg_server, url.rsplit("/", 1)[1], "reader-only-pw")
    with psycopg.connect(url) as holder:
        holder.execute("LOCK TABLE customers IN ACCESS EXCLUSIVE MODE")
        outcome: list[BaseException] = []

        def probe() -> None:
            try:
                ReadOnlyCatalogAdapter(ExchangeStore(reader, read_only=True)).ready()
            except BaseException as exc:  # noqa: BLE001 - the test inspects whatever ended the probe
                outcome.append(exc)

        thread = threading.Thread(target=probe, daemon=True)
        thread.start()
        thread.join(timeout=8)
        assert not thread.is_alive(), "the probe was still waiting on the lock"
        assert "statement timeout" in str(outcome[0])
    # A probe that succeeds returns its connection to the pool; the tools reuse it and must not inherit the probe's limit.
    ReadOnlyCatalogAdapter(ExchangeStore(reader, read_only=True)).ready()
    tool_conn = ExchangeStore(reader, read_only=True)._connect()
    try:
        assert tool_conn.execute("SHOW statement_timeout").fetchone()["statement_timeout"] == "0"
    finally:
        tool_conn.close()


def _create_database(any_url: str, name: str) -> str:
    import psycopg

    base = any_url.rsplit("/", 1)[0]
    with psycopg.connect(f"{base}/postgres", autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    return base


def test_an_escaped_database_name_is_compared_by_its_decoded_value(pg_server: Any) -> None:
    from urllib.parse import quote

    base = _create_database(pg_server.new_database(), "exr escaped db")
    url = f"{base}/{quote('exr escaped db')}"
    assert database_target(url).endswith("/exr escaped db")
    assert database_reached_by(url) == "exr escaped db"


def test_a_database_name_with_an_escaped_slash_is_kept_whole_and_the_scoped_app_starts(
        pg_server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import quote

    name = "exr/slash db"
    base = _create_database(pg_server.new_database(), name)
    url = f"{base}/{quote(name, safe='')}"
    assert target_database(database_target(url)) == name == database_reached_by(url)
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    monkeypatch.setenv("EXCHANGE_REPLAY_APP_DATABASE_TARGET", database_target(url))
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", url)
    create_app(checkpoint_db_path=tmp_path / "c.db").state.runner.close()


def test_a_wrong_target_is_refused_before_the_app_migrates_the_database(pg_server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import quote

    import psycopg

    base = _create_database(pg_server.new_database(), "exr untouched db")
    url = f"{base}/{quote('exr untouched db')}"
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EXCHANGE_REPLAY_AGENT_KEY", AGENT_KEY)
    monkeypatch.setenv("EXCHANGE_REPLAY_MCP_SECRET", SECRET)
    monkeypatch.setenv("EXCHANGE_REPLAY_DATABASE_URL", url)
    # Same host and port as the URL names, so only the database the connection reaches can reject it.
    host_port = database_target(url).rsplit("/", 1)[0]
    monkeypatch.setenv("EXCHANGE_REPLAY_APP_DATABASE_TARGET", f"{host_port}/exr untouched db")
    monkeypatch.setattr("exchange_replay.api.database_target", lambda u: f"{host_port}/exr untouched db")
    monkeypatch.setattr("exchange_replay.api.database_reached_by", lambda u: "some other database")
    with pytest.raises(ValueError, match="different database"):
        create_app(checkpoint_db_path=tmp_path / "c.db")
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'").fetchone()[0] == 0
