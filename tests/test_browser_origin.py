"""Browser form boundary for the local queue."""

from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_ID


def test_browser_forms_require_same_origin(tmp_path: Path) -> None:
    """SCR-45: session and case forms require the queue's origin and retain role switching."""
    app = create_app(db_path=tmp_path / "exchange.db", checkpoint_db_path=tmp_path / "checkpoint.db")
    client = TestClient(app, follow_redirects=False)
    before = app.state.store.get_case_bundle(CASE0_ID)
    session = {"cap_token": "cap_supervisor_local", "case_id": CASE0_ID}
    assert client.post("/ui/session", data=session).status_code == 403
    assert client.post("/ui/session", data=session, headers={"Origin": "http://other.local"}).status_code == 403
    assert client.post("/ui/session", data=session, headers={"Origin": "http://testserver"}).status_code == 303
    assert client.post(f"/ui/cases/{CASE0_ID}/start").status_code == 403
    assert client.post(f"/ui/cases/{CASE0_ID}/start", headers={"Origin": "http://other.local"}).status_code == 403
    assert app.state.store.get_case_bundle(CASE0_ID) == before
    assert client.post(f"/ui/cases/{CASE0_ID}/start", headers={"Origin": "http://testserver"}).status_code == 303
    before = app.state.store.get_case_bundle(CASE0_ID)
    proposal = before["proposals"][0]
    terms = {"proposal_id": proposal["proposal_id"], "proposal_version": proposal["version"], "terms_hash": proposal["terms_hash"]}
    checkpoint_before = (tmp_path / "checkpoint.db").read_bytes()
    trace_before = app.state.store.get_trace_spans(CASE0_ID)
    confirm = f"/ui/cases/{CASE0_ID}/customer-confirm"
    assert client.post(confirm, data=terms, headers={"Origin": "http://testserver"}).status_code == 403
    assert client.post(confirm, data=terms, headers={"Origin": "http://other.local"}).status_code == 403
    assert app.state.store.get_case_bundle(CASE0_ID) == before
    assert app.state.store.get_trace_spans(CASE0_ID) == trace_before
    assert (tmp_path / "checkpoint.db").read_bytes() == checkpoint_before
    assert client.post("/ui/session", data={"cap_token": "cap_customer_local"}, headers={"Origin": "http://testserver"}).status_code == 303
    assert client.post(confirm, data=terms, headers={"Origin": "http://testserver"}).status_code == 303
    assert app.state.store.get_case_bundle(CASE0_ID)["proposals"][0]["status"] == "awaiting_supervisor"
    app.state.runner.close()
