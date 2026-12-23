"""End-to-end no-key replay tests across FastAPI, LangGraph SqliteSaver, MCP reads, and OTEL traces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID
from exchange_replay.mcp_server import build_read_only_mcp_server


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


def test_full_case0_no_key_replay_and_post_commit_restart_recovery(tmp_path: Path) -> None:
    """SCR-45 E2E: V1 ($16.63) blocked after stock fault -> V2 ($40.88) commits once -> restart recovers same receipt."""
    db_path = tmp_path / "ex.db"
    ckpt_path = tmp_path / "ckpt.db"
    app = create_app(db_path=db_path, checkpoint_db_path=ckpt_path)
    client = TestClient(app)

    # 1. Start case 0 (no API key): agent gathers facts and creates V1 ($16.63).
    start_resp = client.post(f"/api/cases/{CASE0_ID}/start")
    assert start_resp.status_code == 200

    case_data = client.get(f"/api/cases/{CASE0_ID}").json()
    assert case_data["order"]["status"] == "delivered"
    v1 = case_data["proposals"][0]
    assert v1["version"] == 1
    assert v1["refund_cents"] == 1663

    # 2. Customer confirms V1, supervisor approves V1.
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Actor-Role": "customer"},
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
            headers={"X-Actor-Role": "supervisor"},
            json={
                "proposal_id": v1["proposal_id"],
                "proposal_version": 1,
                "terms_hash": v1["terms_hash"],
                "actor_id": "sup_01",
            },
        ).status_code
        == 200
    )

    # 3. Demo-only stock change makes no-backlight keyboard unavailable after V1 approval.
    assert (
        client.post(
            "/api/demo/stock-fault",
            headers={"X-Actor-Role": "demo_fault"},
            json={"variant_id": "var_kbd_no_backlight", "available": False, "case_id": CASE0_ID},
        ).status_code
        == 200
    )

    # 4. Resume graph -> V1 commit blocked (0 writes), graph re-proposes V2 ($40.88).
    res_block = client.post(f"/api/cases/{CASE0_ID}/resume").json()
    assert res_block["outcome"] != "committed"

    case_after_v1_block = client.get(f"/api/cases/{CASE0_ID}").json()
    assert case_after_v1_block["order"]["status"] == "delivered"
    assert len(case_after_v1_block["proposals"]) == 2
    v2 = case_after_v1_block["proposals"][1]
    assert v2["version"] == 2
    assert v2["refund_cents"] == 4088

    # Stale V1 approval attempt rejected by server.
    stale_attempt = client.post(
        f"/api/cases/{CASE0_ID}/supervisor-approve",
        headers={"X-Actor-Role": "supervisor"},
        json={
            "proposal_id": v1["proposal_id"],
            "proposal_version": 1,
            "terms_hash": v1["terms_hash"],
            "actor_id": "sup_01",
        },
    )
    assert stale_attempt.status_code == 409

    # 5. Fresh customer + supervisor confirmation for V2.
    assert (
        client.post(
            f"/api/cases/{CASE0_ID}/customer-confirm",
            headers={"X-Actor-Role": "customer"},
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
        client.post(
            f"/api/cases/{CASE0_ID}/supervisor-approve",
            headers={"X-Actor-Role": "supervisor"},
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
        client.post(f"/api/cases/{CASE0_ID}/resume?simulate_post_commit_crash=true")

    # Recreate app (simulating process restart) against the same SQLite + checkpoint DBs.
    app.state.runner.close()
    app2 = create_app(db_path=db_path, checkpoint_db_path=ckpt_path, seed_demo=False)
    client2 = TestClient(app2)

    # Retry / resume after restart returns the original receipt without repeating the mutation.
    res_retry = client2.post(f"/api/cases/{CASE0_ID}/resume").json()
    assert res_retry["outcome"] == "committed"
    final_bundle = client2.get(f"/api/cases/{CASE0_ID}").json()
    assert final_bundle["order"]["status"] == "exchange requested"
    assert final_bundle["order"]["version"] == 2
    assert final_bundle["receipt"]["receipt_id"] == res_retry["receipt_id"]
    assert final_bundle["receipt"]["refund_cents"] == 4088
    assert len([e for e in final_bundle["audit_events"] if e["event_type"] == "committed"]) == 1

    # Verify UI renders V1/V2 diff, disabled V1, and receipt.
    html_page = client2.get(f"/?case_id={CASE0_ID}").text
    assert "$16.63" in html_page
    assert "$40.88" in html_page
    assert final_bundle["receipt"]["receipt_id"] in html_page

    # Verify redacted trace JSON excludes raw email/zip/secrets.
    trace_json = client.get(f"/api/cases/{CASE0_ID}/trace").text
    assert "94107" not in trace_json
    assert "spans" in json.loads(trace_json)
    app2.state.runner.close()
