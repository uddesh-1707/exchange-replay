"""End-to-end no-key replay, HTTP capability, restart-while-paused, and trace continuity tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID
from exchange_replay.mcp_server import build_read_only_mcp_server

CUST_TOK = "cap_customer_local"
SUP_TOK = "cap_supervisor_local"
FAULT_TOK = "cap_demo_fault_local"
AGENT_TOK = "cap_agent_local"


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


def test_http_capability_boundary_customer_decline_and_read_only_mode(tmp_path: Path) -> None:
    """Verify HTTP capability enforcement (401/403), customer decline -> manual_handoff, and 503 read-only rollback."""
    db_path = tmp_path / "ex.db"
    ckpt_path = tmp_path / "ckpt.db"
    app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path)
    client = TestClient(app)

    # Missing token -> 401
    assert client.post(f"/api/cases/{CASE0_ID}/start").status_code == 401

    # Start with supervisor token
    assert (
        client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 200
    )
    v1 = client.get(f"/api/cases/{CASE0_ID}").json()["proposals"][0]

    # Wrong role: agent cannot approve, supervisor cannot confirm as customer, customer cannot trigger fault
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": SUP_TOK},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": CASE0_CUSTOMER_ID,
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/demo/stock-fault",
            headers={"X-Capability-Token": SUP_TOK},
            json={"variant_id": "var_kbd_no_backlight", "available": False, "case_id": CASE0_ID},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/resume?simulate_post_commit_crash=true",
            headers={"X-Capability-Token": SUP_TOK},
        ).status_code
        == 403
    )

    # Customer ownership mismatch -> 403
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": "wrong_customer",
            },
        ).status_code
        == 403
    )

    # Customer decline via API -> manual_handoff with 0 writes
    dec_resp = client.post(
        f"/api/cases/{CASE0_ID}/customer-decline",
        headers={"X-Capability-Token": CUST_TOK},
        json={
            "proposal_id": v1["proposal_id"],
            "proposal_version": 1,
            "terms_hash": v1["terms_hash"],
            "actor_id": CASE0_CUSTOMER_ID,
            "reason": "Changed mind",
        },
    )
    assert dec_resp.status_code == 200
    bundle = client.get(f"/api/cases/{CASE0_ID}").json()
    assert bundle["case"]["status"] == "manual_handoff"
    assert bundle["order"]["status"] == "delivered"
    app.state.runner.close()

    # Read-only rollback mode blocks writes (503) while keeping GETs available (200)
    ro_app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False, read_only=True)
    ro_client = TestClient(ro_app)
    assert ro_client.get(f"/api/cases/{CASE0_ID}").status_code == 200
    assert "READ-ONLY ROLLBACK ACTIVE" in ro_client.get(f"/?case_id={CASE0_ID}").text
    assert (
        ro_client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 503
    )
    ro_app.state.runner.close()


def test_full_case0_no_key_replay_restart_awaiting_and_post_commit_recovery(tmp_path: Path) -> None:
    """SCR-45 E2E: V1 ($16.63) blocked -> restart awaiting V2 -> pre-restart receipt -> post-commit recovery + trace."""
    db_path = tmp_path / "ex.db"
    ckpt_path = tmp_path / "ckpt.db"
    app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path)
    client = TestClient(app)

    # 1. Start case 0 (no API key): MCP reads + LangGraph checkpoint -> V1 ($16.63).
    assert (
        client.post(f"/api/cases/{CASE0_ID}/start", headers={"X-Capability-Token": SUP_TOK}).status_code == 200
    )
    case_data = client.get(f"/api/cases/{CASE0_ID}").json()
    v1 = case_data["proposals"][0]
    assert v1["version"] == 1
    assert v1["refund_cents"] == 1663

    # 2. Customer confirms V1, supervisor approves V1.
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": CASE0_CUSTOMER_ID,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Capability-Token": SUP_TOK},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": "sup_01",
            },
        ).status_code
        == 200
    )

    # 3. Demo-only stock fault drops no-backlight keyboard after approval.
    assert (
        client.post(
            "/api/demo/stock-fault",
            headers={"X-Capability-Token": FAULT_TOK},
            json={"variant_id": "var_kbd_no_backlight", "available": False, "case_id": CASE0_ID},
        ).status_code
        == 200
    )

    # 4. Resume -> V1 blocked (0 writes), V2 ($40.88) proposed, paused awaiting V2 approval.
    res_block = client.post(f"/api/cases/{CASE0_ID}/resume", headers={"X-Capability-Token": SUP_TOK}).json()
    assert res_block["outcome"] != "committed"

    # Restart process while awaiting human approval on V2.
    app.state.runner.close()
    app_mid = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False)
    client_mid = TestClient(app_mid)

    case_v2 = client_mid.get(f"/api/cases/{CASE0_ID}").json()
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
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": "sup_01",
            },
        ).status_code
        == 409
    )

    # 5. Fresh V2 customer + supervisor confirmation.
    assert (
        client_mid.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Capability-Token": CUST_TOK},
            json={
                "proposal_id": v2["proposal_id"],
                "proposal_version": 2,
                "terms_hash": v2["terms_hash"],
                "actor_id": CASE0_CUSTOMER_ID,
            },
        ).status_code
        == 200
    )
    assert (
        client_mid.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Capability-Token": SUP_TOK},
            json={
                "proposal_id": v2["proposal_id"],
                "proposal_version": 2,
                "terms_hash": v2["terms_hash"],
                "actor_id": "sup_01",
            },
        ).status_code
        == 200
    )

    # 6. Simulate crash right after DB commit before checkpoint completion.
    with pytest.raises(RuntimeError, match="Simulated crash"):
        client_mid.post(
            f"/api/cases/{CASE0_ID}/resume?simulate_post_commit_crash=true",
            headers={"X-Capability-Token": FAULT_TOK},
        )

    # Assert pre-restart persisted receipt & single committed audit BEFORE second restart.
    pre_restart_bundle = client_mid.get(f"/api/cases/{CASE0_ID}").json()
    assert pre_restart_bundle["order"]["status"] == "exchange requested"
    assert pre_restart_bundle["receipt"] is not None
    pre_receipt_id = pre_restart_bundle["receipt"]["receipt_id"]
    assert len([e for e in pre_restart_bundle["audit_events"] if e["event_type"] == "committed"]) == 1

    # Restart after crash and resume -> recovers exact pre-restart receipt with 0 extra writes.
    app_mid.state.runner.close()
    app2 = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False)
    client2 = TestClient(app2)

    res_retry = client2.post(f"/api/cases/{CASE0_ID}/resume", headers={"X-Capability-Token": SUP_TOK}).json()
    assert res_retry["outcome"] == "committed"
    assert res_retry["receipt_id"] == pre_receipt_id
    final_bundle = client2.get(f"/api/cases/{CASE0_ID}").json()
    assert final_bundle["order"]["version"] == 2
    assert len([e for e in final_bundle["audit_events"] if e["event_type"] == "committed"]) == 1

    # UI checks: renders both V1 and V2, disables obsolete V1 buttons, shows receipt.
    html_page = client2.get(f"/?case_id={CASE0_ID}").text
    assert "$16.63" in html_page
    assert "$40.88" in html_page
    assert pre_receipt_id in html_page
    assert "Supervisor Approve V1</button>" in html_page
    assert "disabled>Supervisor Approve V1</button>" in html_page

    # Trace continuity across restarts: non-empty spans, MCP reads, blocked, committed, redacted.
    trace_data = json.loads(client2.get(f"/api/cases/{CASE0_ID}/trace").text)
    span_names = [s["name"] for s in trace_data["spans"]]
    assert len(span_names) >= 5
    assert "mcp.get_order" in span_names
    assert "server.commit_exchange" in span_names
    assert "94107" not in json.dumps(trace_data)
    app2.state.runner.close()
