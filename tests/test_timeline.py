"""Queue trace timeline: bars with durations, with the slowest and blocked steps flagged."""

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


def test_children_are_listed_after_their_parent_in_stored_order() -> None:
    """SQLite stores a child before its parent; the page shows the parent first so nesting reads true."""
    spans = [_span("mcp.get_order", 3.0, "b", parent="p"), _span("mcp.find_customer", 2.0, "c", parent="p"),
             _span("agent.gather_facts", 9.0, "p"), _span("server.commit_exchange", 4.0, "q")]
    assert [(r["label"], r["depth"]) for r in build_timeline(spans)] == [
        ("agent.gather_facts", 0), ("mcp.get_order", 1), ("mcp.find_customer", 1), ("server.commit_exchange", 0)]


def test_equal_durations_draw_equal_bars_whatever_the_row_flags_or_depth() -> None:
    spans = [_span("mcp.a", 10.0, "a", parent="p", **{"mcp.outcome": "ok"}),
             _span("mcp.b", 10.0, "b", parent="p", **{"mcp.outcome": "missing"}),
             _span("agent.gather_facts", 10.0, "p")]
    html = render_timeline(spans)
    assert html.count('style="width:100.0%"') == 3
    assert "padding-left" not in html.split('class="tl-row')[2].split('<span class="tl-label"')[0]


def test_model_call_span_covers_the_provider_call(tmp_path: Path) -> None:
    """Model latency is the span duration, so the slowest-step flag is right."""
    import time

    from langchain_core.messages import AIMessage

    from exchange_replay.agent.live import LiveToolCallingDriver
    from exchange_replay.domain.db import ExchangeStore
    from exchange_replay.tracing import TraceManager

    class SlowModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            time.sleep(0.2)
            return AIMessage(content="", tool_calls=[{"name": "get_policy_rules", "args": {}, "id": "x"}])

    store = ExchangeStore(tmp_path / "ex.db")
    tracer = TraceManager(store=store)
    driver = LiveToolCallingDriver(SlowModel(), model_label="t/m", tracer=tracer)
    driver.next_action({"case_id": "c1", "customer_id": "u", "order_id": "o"}, [])
    (span,) = store.get_trace_spans("c1")
    assert span["duration_ms"] >= 190
    tracer.close()


def test_queue_form_approvals_and_blocked_attempts_appear_as_approval_bars(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    client = TestClient(app, follow_redirects=False)
    origin = {"Origin": "http://testserver"}
    base = f"/ui/cases/{CASE0_ID}"
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin)
    client.post(base + "/start", headers=origin)
    prop = app.state.store.get_case_bundle(CASE0_ID)["proposals"][0]
    form = {"proposal_id": prop["proposal_id"], "proposal_version": prop["version"], "terms_hash": prop["terms_hash"]}
    client.post("/ui/session", data={"cap_token": "cap_customer_local"}, headers=origin)
    client.post(base + "/customer-confirm", data=form, headers=origin)
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin)
    client.post(base + "/supervisor-approve", data={**form, "terms_hash": "0" * 64}, headers=origin)  # stale terms
    client.post(base + "/supervisor-approve", data=form, headers=origin)
    rows = build_timeline(app.state.store.get_trace_spans(CASE0_ID))
    approvals = [r for r in rows if r["kind"] == "approval"]
    assert [r["label"].split(" ", 1)[1] for r in approvals] == ["(customer_confirm)", "(supervisor_approve)", "(supervisor_approve)"]
    assert [bool(r["problem"]) for r in approvals] == [False, True, False]


def test_queue_shows_a_stored_model_span_with_its_duration_and_slowest_flag(tmp_path: Path) -> None:
    """A case driven by a timed provider stand-in stores real model.call spans; the queue draws them with the tool bars."""
    import time

    from langchain_core.messages import AIMessage

    from exchange_replay.agent.live import LiveToolCallingDriver
    from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID

    class SlowModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            time.sleep(0.15)
            return AIMessage(content="", tool_calls=[{"name": "find_customer", "args": {"customer_id": CASE0_CUSTOMER_ID}, "id": "x"}])

    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db",
                     driver=LiveToolCallingDriver(SlowModel(), model_label="t/m"))
    client = TestClient(app, follow_redirects=False)
    origin = {"Origin": "http://testserver"}
    client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin)
    client.post(f"/ui/cases/{CASE0_ID}/start", headers=origin)
    rows = build_timeline(app.state.store.get_trace_spans(CASE0_ID))
    model_rows = [r for r in rows if r["kind"] == "reasoning"]
    assert model_rows and all(r["duration_ms"] >= 140 for r in model_rows)
    # Which leaf is slowest depends on real tool time, which varies with machine load; the flag must follow the longest leaf.
    leaves = [r for r in rows if r["leaf"]]
    flagged = [r for r in rows if r["slowest"]]
    assert len(flagged) == 1 and flagged[0]["duration_ms"] == max(r["duration_ms"] for r in leaves)
    page = client.get(f"/?case_id={CASE0_ID}").text
    assert "Reasoning step" in page and "model step 1: find_customer" in page and "slowest step" in page
