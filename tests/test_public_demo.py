"""Hosted public demo: scripted replay only, per-visitor reset, separate roles and rate limits.

Source for every test here: the request to host the no-key replay on a free public link with customer
and supervisor demo roles, reset-to-start data, basic rate limits and fault controls safe for the public.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from exchange_replay.agent.graph import ScriptedNoKeyDriver
from exchange_replay.fixtures.case0 import CASE0_ID
from exchange_replay.public_demo import SANDBOX_COOKIE, DemoLimits, PublicDemoApp, create_public_app

ORIGIN = {"Origin": "http://testserver"}
CASE = f"/ui/cases/{CASE0_ID}"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _visitor(app) -> TestClient:
    client = TestClient(app, follow_redirects=False)
    assert client.get(f"/?case_id={CASE0_ID}").status_code == 200
    return client


def _act(client: TestClient, role: str, path: str, data: dict | None = None) -> None:
    assert client.post("/demo/role", data={"role": role}, headers=ORIGIN).status_code == 303
    assert client.post(path, data=data or {}, headers=ORIGIN).status_code == 303


def _case(client: TestClient) -> dict:
    return client.get(f"/api/cases/{CASE0_ID}").json()


def _terms(proposal: dict) -> dict:
    return {"proposal_id": proposal["proposal_id"], "proposal_version": proposal["version"], "terms_hash": proposal["terms_hash"]}


def test_role_buttons_drive_the_whole_replay_with_no_token_on_the_page(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = _visitor(app)
    page = client.get("/").text
    assert "Scripted no-key replay" in page
    assert 'name="cap_token"' not in page
    assert all(token not in page for token in app.tokens.values())

    _act(client, "supervisor", CASE + "/start")
    v1 = _case(client)["proposals"][0]
    assert v1["refund_cents"] == 1663
    _act(client, "customer", CASE + "/customer-confirm", _terms(v1))
    _act(client, "supervisor", CASE + "/supervisor-approve", _terms(v1))
    _act(client, "fault", "/ui/demo/stock-fault", {"case_id": CASE0_ID})
    _act(client, "supervisor", CASE + "/commit")
    after_block = _case(client)
    assert after_block["order"]["status"] == "delivered"
    assert after_block["proposals"][0]["status"] == "blocked"
    v2 = after_block["proposals"][1]
    assert v2["refund_cents"] == 4088
    _act(client, "customer", CASE + "/customer-confirm", _terms(v2))
    _act(client, "supervisor", CASE + "/supervisor-approve", _terms(v2))
    _act(client, "supervisor", CASE + "/commit")
    done = _case(client)
    assert done["order"]["status"] == "exchange requested"
    assert done["receipt"]["refund_cents"] == 4088
    app.pool.close_all()


def test_customer_role_cannot_approve_and_fault_role_cannot_commit(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = _visitor(app)
    _act(client, "supervisor", CASE + "/start")
    v1 = _case(client)["proposals"][0]
    _act(client, "customer", CASE + "/customer-confirm", _terms(v1))
    assert client.post(CASE + "/supervisor-approve", data=_terms(v1), headers=ORIGIN).status_code == 403
    assert client.post("/demo/role", data={"role": "fault"}, headers=ORIGIN).status_code == 303
    assert client.post(CASE + "/commit", headers=ORIGIN).status_code == 403
    assert _case(client)["proposals"][0]["status"] == "awaiting_supervisor"
    assert client.post("/demo/role", data={"role": "agent"}, headers=ORIGIN).status_code == 400
    app.pool.close_all()


def test_each_visitor_has_a_sandbox_and_reset_returns_it_to_the_start(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    first, second = _visitor(app), _visitor(app)
    assert first.cookies[SANDBOX_COOKIE] != second.cookies[SANDBOX_COOKIE]
    _act(first, "supervisor", CASE + "/start")
    _act(first, "fault", "/ui/demo/stock-fault", {"case_id": CASE0_ID})
    assert _case(first)["case"]["status"] == "awaiting_review"
    assert second.post("/demo/role", data={"role": "supervisor"}, headers=ORIGIN).status_code == 303
    assert _case(second)["case"]["status"] == "open"
    assert _case(second)["proposals"] == []

    assert first.post("/demo/reset", headers=ORIGIN).status_code == 303
    fresh = _case(first)
    assert fresh["case"]["status"] == "open"
    assert fresh["proposals"] == []
    assert [e for e in fresh["audit_events"] if e["event_type"] == "demo_stock_changed"] == []
    app.pool.close_all()


def test_demo_controls_need_the_page_origin(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = _visitor(app)
    _act(client, "supervisor", CASE + "/start")
    assert client.post("/demo/reset").status_code == 403
    assert client.post("/demo/reset", headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert client.post("/demo/role", data={"role": "customer"}, headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert _case(client)["case"]["status"] == "awaiting_review"
    app.pool.close_all()


def test_sandboxes_run_the_scripted_driver_even_when_the_environment_asks_for_a_live_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXCHANGE_REPLAY_DRIVER", "live")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "claude-sonnet-5-6")
    app = create_public_app(tmp_path)
    client = _visitor(app)
    (sandbox,) = app.pool._sandboxes.values()
    assert isinstance(sandbox.app.state.runner.driver, ScriptedNoKeyDriver)
    _act(client, "supervisor", CASE + "/start")
    assert _case(client)["proposals"][0]["refund_cents"] == 1663
    app.pool.close_all()


def test_sandboxes_never_export_traces_and_discarding_one_closes_its_tracer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from exchange_replay import tracing

    built: list[str] = []
    monkeypatch.setattr(tracing, "otlp_exporter_for", lambda endpoint: built.append(endpoint))
    monkeypatch.setenv("EXCHANGE_REPLAY_OTLP_ENDPOINT", "http://127.0.0.1:6006/v1/traces")
    app = create_public_app(tmp_path)
    _visitor(app)
    (sandbox,) = app.pool._sandboxes.values()
    tracer = sandbox.app.state.tracer
    assert built == []
    app.pool.close_all()
    assert tracer._owns_provider is False


def test_the_hosted_entry_point_starts_with_a_malformed_inherited_tracing_endpoint() -> None:
    env = {**os.environ, "EXCHANGE_REPLAY_OTLP_ENDPOINT": "http://[::1url-secret-9"}
    done = subprocess.run([sys.executable, "-c", "import exchange_replay.public_demo"], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "url-secret-9" not in done.stdout + done.stderr


def test_writes_and_new_sandboxes_are_rate_limited_per_address(tmp_path: Path) -> None:
    clock = FakeClock()
    app = PublicDemoApp(tmp_path, DemoLimits(writes_per_minute=3, new_sandboxes_per_ip_per_minute=2), clock=clock)
    client = _visitor(app)
    for _ in range(3):
        assert client.post("/demo/role", data={"role": "customer"}, headers=ORIGIN).status_code == 303
    limited = client.post("/demo/role", data={"role": "customer"}, headers=ORIGIN)
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"

    assert TestClient(app).get("/").status_code == 200
    assert TestClient(app).get("/").status_code == 429
    # A caller choosing its own forwarded address does not escape the limit on the address it connects from.
    assert TestClient(app, headers={"X-Forwarded-For": "203.0.113.50"}).get("/").status_code == 429
    assert TestClient(app, client=("198.51.100.5", 50000)).get("/").status_code == 200

    clock.now += 60
    assert client.post("/demo/role", data={"role": "customer"}, headers=ORIGIN).status_code == 303
    assert TestClient(app).get("/").status_code == 200
    app.pool.close_all()


def test_idle_and_oldest_sandboxes_are_cleared(tmp_path: Path) -> None:
    clock = FakeClock()
    app = PublicDemoApp(tmp_path, DemoLimits(max_sandboxes=2, idle_seconds=600), clock=clock)
    first, second = _visitor(app), _visitor(app)
    _visitor(app)
    assert len(app.pool) == 2
    assert first.cookies[SANDBOX_COOKIE] not in app.pool._sandboxes
    assert not (tmp_path / first.cookies[SANDBOX_COOKIE]).exists()
    clock.now += 600
    assert app.pool.get(second.cookies[SANDBOX_COOKIE]) is None
    assert len(app.pool) == 0
    app.pool.close_all()


def test_sandbox_create_and_discard_run_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-44 review: building or deleting a sandbox is blocking file work and must not stall the event loop."""
    import asyncio
    import threading

    import httpx

    from exchange_replay.public_demo import SandboxPool

    clock = FakeClock()
    app = PublicDemoApp(tmp_path, DemoLimits(max_sandboxes=1, idle_seconds=600), clock=clock)
    seen: dict[str, int] = {}
    for name in ("create", "discard"):
        original = getattr(SandboxPool, name)

        def wrapper(self, *args, _original=original, _name=name, **kwargs):
            seen[_name] = threading.get_ident()
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(SandboxPool, name, wrapper)

    async def visit() -> int:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            assert (await client.get(f"/?case_id={CASE0_ID}")).status_code == 200
            clock.now += 600
            assert (await client.get("/health")).status_code == 200
            assert (await client.get(f"/?case_id={CASE0_ID}")).status_code == 200
        return threading.get_ident()

    loop_thread = asyncio.run(visit())
    assert seen["create"] != loop_thread
    assert seen["discard"] != loop_thread
    app.pool.close_all()
