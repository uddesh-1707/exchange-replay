"""Approval and commit spans keep request text out of traces (EXR-4 part trace-debugging; review of the span repairs)."""

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_ID

ORIGIN = {"Origin": "http://testserver"}
HOSTILE = "attacker-text jane.doe@example.com"


def _client(tmp_path: Path):
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    return app, TestClient(app, follow_redirects=False, raise_server_exceptions=False)


def _span_rows(tmp_path: Path) -> list[tuple[str, str, str]]:
    conn = sqlite3.connect(tmp_path / "ex.db")
    try:
        return conn.execute("SELECT name, status, attributes_json FROM trace_spans WHERE name LIKE 'api.%'").fetchall()
    finally:
        conn.close()


def test_rejected_decision_keeps_failure_code_but_not_request_identifiers(tmp_path: Path) -> None:
    app, client = _client(tmp_path)
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=ORIGIN)
    client.post(f"/ui/cases/{CASE0_ID}/start", headers=ORIGIN)
    body = {"proposal_id": HOSTILE, "proposal_version": 7, "terms_hash": HOSTILE, "actor_id": "sup_local"}
    resp = client.post(f"/api/cases/{CASE0_ID}/supervisor-approve", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    assert resp.status_code >= 400
    rows = _span_rows(tmp_path)
    assert len(rows) == 1
    attrs = rows[0][2]
    assert '"guard.outcome"' in attrs and f'"case_id": "{CASE0_ID}"' in attrs
    assert "attacker" not in attrs and "proposal_id" not in attrs and "proposal_version" not in attrs


def test_unknown_case_leaves_no_decision_span(tmp_path: Path) -> None:
    app, client = _client(tmp_path)
    body = {"proposal_id": HOSTILE, "proposal_version": 1, "terms_hash": HOSTILE, "actor_id": "sup_local"}
    client.post(f"/api/cases/{HOSTILE.split()[0]}/supervisor-approve", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    client.post(f"/api/cases/{HOSTILE.split()[0]}/commit", json={**body, "idempotency_key": HOSTILE},
                headers={"X-Capability-Token": "cap_supervisor_local"})
    assert not [r for r in _span_rows(tmp_path) if "attacker" in r[2]]


def test_rejected_commit_keeps_failure_code_but_not_request_identifiers(tmp_path: Path) -> None:
    app, client = _client(tmp_path)
    body = {"proposal_id": HOSTILE, "proposal_version": 1, "terms_hash": HOSTILE, "idempotency_key": "k"}
    resp = client.post(f"/api/cases/{CASE0_ID}/commit", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    assert resp.status_code == 404
    (row,) = _span_rows(tmp_path)
    assert row[0] == "api.commit_exchange" and "proposal_not_found" in row[2] and "attacker" not in row[2]


def test_unexpected_store_error_marks_the_span_without_its_text(tmp_path: Path, monkeypatch) -> None:
    app, client = _client(tmp_path)

    def boom(**kwargs):
        raise RuntimeError("secret-store-text jane.doe@example.com")

    monkeypatch.setattr(app.state.store, "record_decision", boom)
    monkeypatch.setattr(app.state.store, "commit_exchange", boom)
    client.post(f"/api/cases/{CASE0_ID}/supervisor-approve", headers={"X-Capability-Token": "cap_supervisor_local"},
                json={"proposal_id": "p", "proposal_version": 1, "terms_hash": "h", "actor_id": "sup_local"})
    client.post(f"/api/cases/{CASE0_ID}/commit", headers={"X-Capability-Token": "cap_supervisor_local"},
                json={"proposal_id": "p", "proposal_version": 1, "terms_hash": "h", "idempotency_key": "k"})
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=ORIGIN)
    client.post(f"/ui/cases/{CASE0_ID}/supervisor-approve", headers=ORIGIN,
                data={"proposal_id": "p", "proposal_version": 1, "terms_hash": "h"})
    rows = _span_rows(tmp_path)
    assert len(rows) == 3 and all(r[1] == "ERROR" for r in rows)
    assert not [r for r in rows if "secret-store-text" in r[2]]


def test_original_error_surfaces_when_failure_tracing_itself_fails(tmp_path: Path, monkeypatch, caplog) -> None:
    """Review of f2391c4: a second store error while tracing a failure never replaces the original error."""
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    client = TestClient(app, follow_redirects=False, raise_server_exceptions=False)

    def broken_lookup(case_id):
        raise sqlite3.OperationalError("tracing-lookup-failure")

    monkeypatch.setattr(app.state.store, "case_exists", broken_lookup)
    body = {"proposal_id": "p", "proposal_version": 1, "terms_hash": "h", "idempotency_key": "k"}
    caplog.set_level("WARNING")
    resp = client.post(f"/api/cases/{CASE0_ID}/commit", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    assert resp.status_code == 404 and resp.json()["detail"]["code"] == "proposal_not_found"
    resp = client.post(f"/api/cases/{CASE0_ID}/supervisor-approve", headers={"X-Capability-Token": "cap_supervisor_local"},
                       json={**body, "actor_id": "sup_local"})
    assert resp.status_code == 404 and resp.json()["detail"]["code"] == "proposal_not_found"
    skipped = [r.getMessage() for r in caplog.records if "failure tracing skipped" in r.getMessage()]
    assert skipped == ["failure tracing skipped: OperationalError"] * 2  # class name only, recorded apart from the error
    assert "tracing-lookup-failure" not in caplog.text

    def boom(**kwargs):
        raise RuntimeError("original-store-failure")

    monkeypatch.setattr(app.state.store, "commit_exchange", boom)
    strict = TestClient(app, follow_redirects=False)
    try:
        strict.post(f"/api/cases/{CASE0_ID}/commit", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    except RuntimeError as exc:
        assert str(exc) == "original-store-failure"
    else:
        raise AssertionError("the original RuntimeError must surface")


def test_stale_direct_commit_span_omits_the_unverified_proposal_version(tmp_path: Path) -> None:
    """Review of 8dae847 and df77200: a blocked stale commit returns a result, so its span must not echo the caller's version."""
    app, client = _client(tmp_path)
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=ORIGIN)
    client.post(f"/ui/cases/{CASE0_ID}/start", headers=ORIGIN)
    prop = app.state.store.get_case_bundle(CASE0_ID)["proposals"][0]
    body = {"proposal_id": prop["proposal_id"], "proposal_version": 987654, "terms_hash": prop["terms_hash"], "idempotency_key": "k"}
    resp = client.post(f"/api/cases/{CASE0_ID}/commit", json=body, headers={"X-Capability-Token": "cap_supervisor_local"})
    assert resp.status_code == 409 and resp.json()["committed"] is False  # a blocked result, not a raised guard error
    (row,) = _span_rows(tmp_path)
    assert row[0] == "api.commit_exchange" and "987654" not in row[2] and "proposal_version" not in row[2]
