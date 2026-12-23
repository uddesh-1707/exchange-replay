"""Queue trace timeline (EXR-4 part trace-debugging, goal b): bars with durations, slowest and blocked steps flagged."""

from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_ID
from exchange_replay.timeline import build_timeline, render_timeline


def _span(name, ms, sid, parent=None, status="UNSET", **attrs):
    return {"name": name, "span_id": sid, "parent_span_id": parent, "duration_ms": ms,
            "status": status, "attributes": {"case_id": "c", **attrs}}


SPANS = [
    _span("model.call", 900.0, "a", parent="p", **{"model.step": 1, "mcp.tool": "get_order"}),
    _span("mcp.get_order", 3.0, "b", parent="p", **{"mcp.tool": "get_order", "mcp.outcome": "ok"}),
    _span("model.call", 40.0, "c", parent="p", **{"model.step": 2, "model.action_type": "refused", "guard.outcome": "refused"}),
    _span("agent.gather_facts", 960.0, "p"),
    _span("api.supervisor_approve", 5.0, "d", decision="approve"),
    _span("server.commit_exchange", 8.0, "e", **{"commit.blocked_reason": "stock_changed"}),
]


def test_timeline_classifies_and_flags_slowest_and_blocked() -> None:
    rows = {r["label"]: r for r in build_timeline(SPANS)}
    assert rows["model step 1: get_order"]["kind"] == "reasoning"
    assert rows["mcp.get_order"]["kind"] == "tool"
    assert rows["api.supervisor_approve (approve)"]["kind"] == "approval"
    assert rows["server.commit_exchange"]["kind"] == "guard"
    assert rows["model step 1: get_order"]["slowest"]
    assert not rows["agent.gather_facts"]["slowest"]  # a container is never the slowest step
    assert rows["model step 2: refused"]["problem"] == "guard: refused"
    assert rows["server.commit_exchange"]["problem"] == "blocked: stock_changed"
    assert rows["mcp.get_order"]["depth"] == 1


def test_render_shows_durations_and_text_flags_and_escapes() -> None:
    html = render_timeline(SPANS + [_span("<script>x</script>", 1.0, "z")])
    assert "900.0 ms" in html and "slowest step" in html and "blocked: stock_changed" in html
    assert "<script>" not in html
    assert "No spans recorded" in render_timeline([])


def test_queue_page_shows_timeline_for_replayed_case(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    client = TestClient(app, follow_redirects=False)
    origin = {"Origin": "http://testserver"}
    assert "No spans recorded" in client.get(f"/?case_id={CASE0_ID}").text
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin)
    client.post(f"/ui/cases/{CASE0_ID}/start", headers=origin)
    page = client.get(f"/?case_id={CASE0_ID}").text
    assert "Trace Timeline" in page and "mcp.get_order" in page and "slowest step" in page
    assert "Tool call" in page and "Guard check" in page
