"""EXR-44 principal review: fail-closed capability tokens, authenticated reads without PII, no demo routes outside the demo."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.domain.models import Role
from exchange_replay.fixtures.case0 import CASE0_ID

SUP = "sup-token-" + "s" * 24
CUST = "cust-token-" + "c" * 24
CASE_PATH = f"/api/cases/{CASE0_ID}"
ORIGIN = {"Origin": "http://testserver"}
SUP_LOCAL = {"X-Capability-Token": "cap_supervisor_local"}
CUST_LOCAL = {"X-Capability-Token": "cap_customer_local"}
FAULT_LOCAL = {"X-Capability-Token": "cap_demo_fault_local"}


def _client(tmp_path: Path, **kwargs) -> TestClient:
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ck.db", **kwargs)
    return TestClient(app)


def _clear_token_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CUSTOMER", "SUPERVISOR", "FAULT", "AGENT"):
        monkeypatch.delenv(f"EXCHANGE_REPLAY_{name}_TOKEN")


def test_unset_environment_tokens_leave_no_guessable_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-44: hard-coded default capability tokens must fail closed."""
    _clear_token_env(monkeypatch)
    client = _client(tmp_path)
    for guess in ("cap_supervisor_local", "cap_customer_local", "cap_demo_fault_local", "cap_agent_local", ""):
        headers = {"X-Capability-Token": guess} if guess else {}
        assert client.get("/api/cases", headers=headers).status_code == 401
        assert client.post(f"{CASE_PATH}/start", headers=headers).status_code == 401
    assert client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=ORIGIN).status_code == 401


def test_configured_token_matches_exactly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-44: tokens compare with hmac.compare_digest, so only an exact match is a principal."""
    _clear_token_env(monkeypatch)
    client = _client(tmp_path, principal_tokens={Role.SUPERVISOR: SUP, Role.CUSTOMER: CUST})
    assert client.get("/api/cases", headers={"X-Capability-Token": SUP}).status_code == 200
    assert client.get("/api/cases", headers={"X-Capability-Token": SUP[:-1]}).status_code == 401
    assert client.get("/api/cases", headers={"X-Capability-Token": SUP + "x"}).status_code == 401
    assert client.get("/api/cases", headers={"X-Capability-Token": SUP.upper()}).status_code == 401


@pytest.mark.parametrize("path", ["/api/cases", CASE_PATH, f"{CASE_PATH}/trace"])
def test_api_reads_require_a_principal(tmp_path: Path, path: str) -> None:
    """EXR-44: every /api read requires a principal."""
    client = _client(tmp_path)
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-Capability-Token": "cap_wrong"}).status_code == 401
    assert client.get(path, headers=SUP_LOCAL).status_code == 200


def test_case_bundle_omits_customer_pii(tmp_path: Path) -> None:
    """EXR-44: the case bundle served over the API carries no customer name, email or zip code."""
    client = _client(tmp_path)
    stored = client.app.state.store.get_case_bundle(CASE0_ID)["customer"]
    assert stored["name"] and stored["zip_code"] and stored["email_masked"]

    response = client.get(CASE_PATH, headers=SUP_LOCAL)
    assert set(response.json()["customer"]) == {"customer_id"}
    for value in (stored["name"], stored["zip_code"]):
        assert value not in response.text


def test_customer_reads_only_their_own_cases(tmp_path: Path) -> None:
    """EXR-44: a customer principal sees only cases it owns."""
    client = _client(tmp_path)
    assert [c["case_id"] for c in client.get("/api/cases", headers=CUST_LOCAL).json()] == [CASE0_ID]
    conn = client.app.state.store._connect()
    try:
        conn.execute("INSERT INTO customers VALUES ('cust_other', 'Other Person', 'o***@example.com', '00000')")
        conn.execute("UPDATE cases SET customer_id = 'cust_other' WHERE case_id = ?", (CASE0_ID,))
        conn.commit()
    finally:
        conn.close()
    assert client.get("/api/cases", headers=CUST_LOCAL).json() == []
    assert client.get(CASE_PATH, headers=CUST_LOCAL).status_code == 403
    assert client.get(f"{CASE_PATH}/trace", headers=CUST_LOCAL).status_code == 403
    assert client.get(CASE_PATH, headers=SUP_LOCAL).status_code == 200


def test_browser_session_cookie_can_follow_the_trace_link(tmp_path: Path) -> None:
    """The queue page links to the trace; a browser session holds its token in a cookie, not a header."""
    client = _client(tmp_path)
    assert client.get(f"{CASE_PATH}/trace").status_code == 401
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=ORIGIN)
    assert client.get(f"{CASE_PATH}/trace").status_code == 200


def test_non_demo_app_has_no_fault_or_crash_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-44: simulate_post_commit_crash and the stock-fault routes stay out of the non-demo app."""
    monkeypatch.delenv("EXCHANGE_REPLAY_DEMO_ROUTES")
    client = _client(tmp_path)
    assert client.post("/api/demo/stock-fault", headers=FAULT_LOCAL, json={}).status_code == 404
    assert client.post("/ui/demo/stock-fault", headers=ORIGIN, data={}).status_code == 404
    assert client.post(f"{CASE_PATH}/resume?simulate_post_commit_crash=true", headers=FAULT_LOCAL).status_code == 404
    assert "stock-fault" not in client.get("/openapi.json").text


def test_demo_app_keeps_the_fault_route(tmp_path: Path) -> None:
    """The demo opt-in mounts the stock-fault route, still limited to the fault role."""
    client = _client(tmp_path, demo_routes=True)
    assert client.post("/api/demo/stock-fault", headers=SUP_LOCAL, json={}).status_code == 403
    assert client.post("/api/demo/stock-fault", headers=FAULT_LOCAL, json={}).status_code == 200
