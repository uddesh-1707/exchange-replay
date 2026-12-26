"""End-to-end no-key replay, HTTP capability, V2 decline, terminal checkpoint, and trace continuity tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, KBD_NO_BACKLIGHT
from exchange_replay.mcp_server import build_read_only_mcp_server

CUST_TOK = "cap_customer_local"
SUP_TOK = "cap_supervisor_local"
FAULT_TOK = "cap_demo_fault_local"
READ = {"X-Capability-Token": SUP_TOK}


def test_read_only_mcp_server_has_no_write_or_approve_tools(tmp_path: Path) -> None:
    """SCR-45: Read-only MCP server exposes only read tools, never write or approval tools."""
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    mcp = build_read_only_mcp_server(app.state.store)
    tool_names = set(mcp._tool_manager._tools.keys())
    assert tool_names == {
        "find_customer",
        "get_order",
        "search_catalog",
        "get_variant_availability",
        "get_policy_rules",
    }
    app.state.runner.close()


def test_http_capability_boundary_v2_decline_and_read_only_mode(tmp_path: Path) -> None:
    """Verify public HTML hides tokens, HTTP capability enforcement (401/403), isolated V2 decline, and 503 RO mode."""
    db_path = tmp_path / "ex.db"
    ckpt_path = tmp_path / "ckpt.db"
    app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path)
    client = TestClient(app)

    # Public queue HTML must never embed capability tokens.
    public_html = client.get(f"/?case_id={CASE0_ID}").text
    assert CUST_TOK not in public_html
    assert SUP_TOK not in public_html
    assert FAULT_TOK not in public_html

    # Missing token -> 401
    assert client.post(f"/api/cases/{CASE0_ID}/start").status_code == 401

    assert (
        client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 200
    )
    v1 = client.get(f"/api/cases/{CASE0_ID}", headers=READ).json()["proposals"][0]

    # Wrong role / actor_id mismatch / fault token on ordinary resume -> 403
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": SUP_TOK},
            json={"proposal_id": v1["proposal_id"], "proposal_version": 1, "terms_hash": v1["terms_hash"]},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": "spoofed_actor",
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/resume",
            headers={"X-Capability-Token": FAULT_TOK},
        ).status_code
        == 403
    )

    v1_terms = {"proposal_id": v1["proposal_id"], "proposal_version": 1, "terms_hash": v1["terms_hash"]}
    assert client.post(f"/api/cases/{CASE0_ID}/customer-confirm", headers={"X-Capability-Token": CUST_TOK}, json=v1_terms).status_code == 200
    assert client.post(f"/api/cases/{CASE0_ID}/supervisor-approve", headers={"X-Capability-Token": SUP_TOK}, json=v1_terms).status_code == 200
    assert client.post("/api/demo/stock-fault", headers={"X-Capability-Token": FAULT_TOK}, json={"case_id": CASE0_ID}).status_code == 200
    assert client.post(f"/api/cases/{CASE0_ID}/resume", headers={"X-Capability-Token": SUP_TOK}).status_code == 200
    v2 = client.get(f"/api/cases/{CASE0_ID}", headers=READ).json()["proposals"][1]
    dec_resp = client.post(
        f"/api/cases/{CASE0_ID}/customer-decline",
        headers={"X-Capability-Token": CUST_TOK},
        json={
            "proposal_id": v2["proposal_id"],
            "proposal_version": 2,
            "terms_hash": v2["terms_hash"],
            "reason": "Customer declined V2",
        },
    )
    assert dec_resp.status_code == 200
    bundle = client.get(f"/api/cases/{CASE0_ID}", headers=READ).json()
    assert bundle["case"]["status"] == "manual_handoff"
    assert bundle["order"]["status"] == "delivered"
    assert bundle["order"]["version"] == 1
    assert not [event for event in bundle["audit_events"] if event["event_type"] == "committed"]
    app.state.runner.close()

    db_before, checkpoint_before = db_path.read_bytes(), ckpt_path.read_bytes()
    ro_app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False, read_only=True)
    ro_client = TestClient(ro_app)
    assert ro_client.get(f"/api/cases/{CASE0_ID}", headers=READ).status_code == 200
    assert ro_client.get("/api/cases/nonexistent_case/trace", headers=READ).status_code == 404
    assert "READ-ONLY ROLLBACK ACTIVE" in ro_client.get(f"/?case_id={CASE0_ID}").text
    ro_before = ro_client.get(f"/api/cases/{CASE0_ID}", headers=READ).json()
    trace_before = ro_client.get(f"/api/cases/{CASE0_ID}/trace", headers=READ).json()["spans"]
    assert ro_client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 503
    ro_terms = {"proposal_id": v2["proposal_id"], "proposal_version": 2, "terms_hash": v2["terms_hash"]}
    assert ro_client.post(f"/api/cases/{CASE0_ID}/customer-confirm", headers={"X-Capability-Token": CUST_TOK}, json=ro_terms).status_code == 503
    assert ro_client.post(f"/api/cases/{CASE0_ID}/commit", headers={"X-Capability-Token": SUP_TOK}, json={**ro_terms, "idempotency_key": "read-only-check"}).status_code == 503
    assert ro_client.post("/ui/session", data={"cap_token": SUP_TOK}, headers={"Origin": "http://testserver"}).status_code == 200
    assert ro_client.post(f"/ui/cases/{CASE0_ID}/commit", headers={"Origin": "http://testserver"}).status_code == 503
    assert ro_client.get(f"/api/cases/{CASE0_ID}", headers=READ).json() == ro_before
    assert ro_client.get(f"/api/cases/{CASE0_ID}/trace", headers=READ).json()["spans"] == trace_before
    ro_app.state.runner.close()
    assert db_path.read_bytes() == db_before
    assert ckpt_path.read_bytes() == checkpoint_before


def test_full_case0_no_key_replay_restart_awaiting_and_post_commit_recovery(tmp_path: Path) -> None:
    """SCR-45 E2E: V1 ($16.63) blocked -> restart awaiting V2 -> pre-restart receipt -> terminal checkpoint & trace."""
    db_path = tmp_path / "ex.db"
    ckpt_path = tmp_path / "ckpt.db"
    app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path)
    client = TestClient(app)

    assert (
        client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 200
    )
    v1 = client.get(f"/api/cases/{CASE0_ID}", headers=READ).json()["proposals"][0]
    assert v1["version"] == 1
    assert v1["refund_cents"] == 1663

    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={"proposal_id": v1["proposal_id"], "proposal_version": 1, "terms_hash": v1["terms_hash"]},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Capability-Token": SUP_TOK},
            json={"proposal_id": v1["proposal_id"], "proposal_version": 1, "terms_hash": v1["terms_hash"]},
        ).status_code
        == 200
    )

    assert (
        client.post(
            "/api/demo/stock-fault",
            headers={"X-Capability-Token": FAULT_TOK},
            json={"variant_id": KBD_NO_BACKLIGHT, "available": False, "case_id": CASE0_ID},
        ).status_code
        == 200
    )

    res_block = client.post(f"/api/cases/{CASE0_ID}/resume", headers={"X-Capability-Token": SUP_TOK}).json()
    assert res_block["outcome"] != "committed"

    # Restart process while awaiting human approval on V2.
    app.state.runner.close()
    app_mid = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False)
    client_mid = TestClient(app_mid)

    case_v2 = client_mid.get(f"/api/cases/{CASE0_ID}", headers=READ).json()
    assert case_v2["order"]["status"] == "delivered"
    assert len(case_v2["proposals"]) == 2
    v2 = case_v2["proposals"][1]
    assert v2["version"] == 2
    assert v2["refund_cents"] == 4088

    # Stale V1 approval rejected by server.
    assert (
        client_mid.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Capability-Token": SUP_TOK},
            json={"proposal_id": v1["proposal_id"], "proposal_version": 1, "terms_hash": v1["terms_hash"]},
        ).status_code
        == 409
    )

    assert (
        client_mid.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={"proposal_id": v2["proposal_id"], "proposal_version": 2, "terms_hash": v2["terms_hash"]},
        ).status_code
        == 200
    )
    assert (
        client_mid.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Capability-Token": SUP_TOK},
            json={"proposal_id": v2["proposal_id"], "proposal_version": 2, "terms_hash": v2["terms_hash"]},
        ).status_code
        == 200
    )

    with pytest.raises(RuntimeError, match="Simulated crash"):
        client_mid.post(
            f"/api/cases/{CASE0_ID}/resume?simulate_post_commit_crash=true",
            headers={"X-Capability-Token": FAULT_TOK},
        )

    pre_restart_bundle = client_mid.get(f"/api/cases/{CASE0_ID}", headers=READ).json()
    assert pre_restart_bundle["order"]["status"] == "exchange requested"
    pre_receipt_id = pre_restart_bundle["receipt"]["receipt_id"]
    assert len([e for e in pre_restart_bundle["audit_events"] if e["event_type"] == "committed"]) == 1
    original_trace = client_mid.get(f"/api/cases/{CASE0_ID}/trace", headers=READ).json()
    assert any(s["name"] == "server.commit_exchange" and s["attributes"].get("commit.committed") is True
               and s["attributes"].get("commit.idempotent_replay") is False
               and s["attributes"].get("receipt_id") == pre_receipt_id for s in original_trace["spans"])

    # Restart after crash -> resume reconciles pending LangGraph checkpoint to END and returns exact receipt.
    app_mid.state.runner.close()
    app2 = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False)
    client2 = TestClient(app2)

    res_retry = client2.post(f"/api/cases/{CASE0_ID}/resume", headers={"X-Capability-Token": SUP_TOK}).json()
    assert res_retry["outcome"] == "committed"
    assert res_retry["receipt_id"] == pre_receipt_id
    assert app2.state.runner.graph.get_state({"configurable": {"thread_id": CASE0_ID}}).next == ()

    # Exact V2 HTTP commit duplicate returns idempotent_replay=True with same receipt.
    dup_commit = client2.post(
        f"/api/cases/{CASE0_ID}/commit",
        headers={"X-Capability-Token": SUP_TOK},
        json={
            "proposal_id": v2["proposal_id"],
            "proposal_version": 2,
            "terms_hash": v2["terms_hash"],
            "idempotency_key": "http_dup_v2",
        },
    )
    assert dup_commit.status_code == 200
    assert dup_commit.json()["idempotent_replay"] is True
    assert dup_commit.json()["receipt"]["receipt_id"] == pre_receipt_id

    final_bundle = client2.get(f"/api/cases/{CASE0_ID}", headers=READ).json()
    assert final_bundle["order"]["version"] == 2
    assert len([e for e in final_bundle["audit_events"] if e["event_type"] == "committed"]) == 1

    # UI checks: renders V1 and V2, offers no action on the obsolete V1, shows receipt.
    html_page = client2.get(f"/?case_id={CASE0_ID}").text
    assert "$16.63" in html_page
    assert "$40.88" in html_page
    assert pre_receipt_id in html_page
    # Pinned upstream options tell the V1 and V2 keyboards apart; the card is the upstream Mastercard ending 2478.
    assert "Mechanical Keyboard (none, full size, clicky)" in html_page
    assert "Mechanical Keyboard (white, full size, clicky)" in html_page
    assert "Mastercard \u2022\u2022\u2022\u2022 2478" in html_page
    assert "Simulated payment" not in html_page
    assert "Approve V1" not in html_page

    # Trace continuity across restarts: both blocked and committed outcomes persisted and redacted.
    trace_data = json.loads(client2.get(f"/api/cases/{CASE0_ID}/trace", headers=READ).text)
    commit_spans = [s for s in trace_data["spans"] if s["name"] in ("server.commit_exchange", "api.commit_exchange")]
    assert any(s["attributes"].get("commit.committed") is False for s in commit_spans)
    assert any(
        s["attributes"].get("commit.committed") is True and s["attributes"].get("receipt_id") == pre_receipt_id
        for s in commit_spans
    )
    assert "94107" not in json.dumps(trace_data)
    app2.state.runner.close()
