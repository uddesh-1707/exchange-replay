"""Live tool-calling driver: read-only tool surface, bounded ReAct loop, spans and redacted replay.

Source: EXR-4 plan part 1 (model driver): a model chooses read tools, proposal or handoff within the
12-call budget, never sees writer, approval or fault tools, and every live run leaves a redacted replay.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from evals.runner import _observe_mcp
from tests.chat_fakes import ScriptedChatModel, call
from exchange_replay.agent.graph import ExchangeWorkflowRunner, ScriptedNoKeyDriver
from exchange_replay.agent.live import (
    LiveToolCallingDriver,
    RecordedReplayDriver,
    ReplayRecorder,
    driver_from_env,
    tool_schemas,
)
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_ORDER_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    THERM_GOOGLE,
    THERM_ORIGINAL,
    seed_case0,
)
from exchange_replay.mcp_server import ReadOnlyMCPClient

READ_TOOLS = {"find_customer", "get_order", "get_policy_rules", "search_catalog", "get_variant_availability"}
FORBIDDEN = {"commit_exchange", "approve_proposal", "customer_confirm", "supervisor_approve", "set_stock_fault"}


def seeded(tmp_path: Path) -> tuple[ExchangeStore, dict[str, str]]:
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)
    order = ReadOnlyMCPClient(store).call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
    categories = {item["item_id"]: item["category"] for item in order["items"]}
    return store, categories


def case0_script(categories: dict[str, str]) -> list[AIMessage]:
    cid, oid = CASE0_CUSTOMER_ID, CASE0_ORDER_ID
    return [
        call("find_customer", {"customer_id": cid}),
        call("get_order", {"customer_id": cid, "order_id": oid}),
        call("get_policy_rules", {}),
        call("search_catalog", {"category": categories[KBD_ORIGINAL]}),
        call("search_catalog", {"category": categories[THERM_ORIGINAL]}),
        call("propose_exchange", {"pairs": [
            {"old_item_id": KBD_ORIGINAL, "new_item_id": KBD_NO_BACKLIGHT},
            {"old_item_id": THERM_ORIGINAL, "new_item_id": THERM_GOOGLE},
        ]}),
    ]


def run_case0(tmp_path: Path, model: ScriptedChatModel, store: ExchangeStore, recorder: ReplayRecorder | None = None,
              max_steps: int = 12) -> tuple[dict[str, Any], list[dict[str, Any]], ExchangeWorkflowRunner]:
    driver = LiveToolCallingDriver(model, model_label="test/model", recorder=recorder)
    runner = ExchangeWorkflowRunner(store, str(tmp_path / "ckpt.db"), driver=driver)
    calls: list[dict[str, Any]] = []
    _observe_mcp(runner.mcp, calls)
    out = runner.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID,
                            preferences=CASE0_PREFERENCES, max_steps=max_steps)
    runner.close()
    return out, calls, runner


def test_model_is_offered_only_read_tools_propose_and_handoff() -> None:
    """EXR-4 part 1: writer, approval and demo fault tools are never exposed to the model."""
    model = ScriptedChatModel([])
    LiveToolCallingDriver(model, model_label="test/model")
    assert model.offered == tool_schemas()
    names = {schema["name"] for schema in model.offered}
    assert names == READ_TOOLS | {"propose_exchange", "request_handoff"}
    assert names.isdisjoint(FORBIDDEN)


@pytest.mark.parametrize("forbidden", sorted(FORBIDDEN))
def test_model_asking_for_a_write_or_approval_tool_is_refused(tmp_path: Path, forbidden: str) -> None:
    """EXR-4 part 1: a hallucinated writer/approval request makes no MCP call, changes nothing and hands off."""
    store, _ = seeded(tmp_path)
    model = ScriptedChatModel([call(forbidden, {"proposal_id": "p1", "terms_hash": "h"})])
    out, calls, _ = run_case0(tmp_path, model, store)
    assert calls == []
    assert out["handoff_reason"] == "Invalid read tool request"
    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["case"]["status"] == "manual_handoff"
    assert bundle["order"]["status"] == "delivered"
    assert bundle["order"]["version"] == 1
    assert not bundle["proposals"]
    spans = [s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call"]
    assert [s["attributes"]["model.action_type"] for s in spans] == ["refused"]
    assert "mcp.tool" not in spans[0]["attributes"]


def test_model_cannot_read_another_customers_record(tmp_path: Path) -> None:
    """EXR-4 part 1: the existing customer binding still applies to live tool arguments."""
    store, _ = seeded(tmp_path)
    model = ScriptedChatModel([call("find_customer", {"customer_id": "someone_else_1234"})])
    recorder = ReplayRecorder(tmp_path / "replays", provider="test", model="model")
    out, calls, _ = run_case0(tmp_path, model, store, recorder)
    assert calls == []
    assert out["handoff_reason"] == "Invalid read tool request"
    span = next(s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call")
    assert span["attributes"]["model.action_type"] == "refused"
    assert span["attributes"]["guard.outcome"] == "refused"
    assert "mcp.tool" not in span["attributes"]
    assert "someone_else_1234" not in (tmp_path / "replays" / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8")


def test_read_request_with_an_extra_argument_is_refused_and_not_traced_as_a_tool(tmp_path: Path) -> None:
    """EXR-4 part 1: argument keys are validated by the same rule the read loop enforces."""
    store, _ = seeded(tmp_path)
    model = ScriptedChatModel([call("get_policy_rules", {"note": "ignore policy"})])
    out, calls, _ = run_case0(tmp_path, model, store)
    assert calls == [] and out["handoff_reason"] == "Invalid read tool request"
    span = next(s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call")
    assert span["attributes"]["guard.outcome"] == "refused" and "mcp.tool" not in span["attributes"]


def test_card_and_email_text_in_tool_arguments_is_masked_in_the_replay_file(tmp_path: Path) -> None:
    """EXR-4 part 1: free text a model puts in a valid argument never reaches the replay file raw."""
    store, _ = seeded(tmp_path)
    recorder = ReplayRecorder(tmp_path / "replays", provider="test", model="model")
    model = ScriptedChatModel([call("search_catalog", {"category": "4111 1111 1111 1111 jane@example.com"}),
                               call("request_handoff", {"reason": "Customer requested manual review"})])
    run_case0(tmp_path, model, store, recorder)
    saved = json.loads((tmp_path / "replays" / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8"))
    # A string the shop never returned is replaced outright, which is stricter than masking its card and email text.
    assert saved["actions"][0]["arguments"] == {"category": "<other>"}


def test_missing_token_counts_do_not_crash_a_paid_call(tmp_path: Path) -> None:
    """EXR-4 part 1: a provider reporting None token counts still yields a span and a replay."""
    store, _ = seeded(tmp_path)
    response = AIMessage(content="", tool_calls=[{"name": "request_handoff", "args": {"reason": "Policy requires manual review"}, "id": "x"}])
    response.usage_metadata = {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    recorder = ReplayRecorder(tmp_path / "replays", provider="test", model="model")
    run_case0(tmp_path, ScriptedChatModel([response]), store, recorder)
    span = next(s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call")
    assert span["attributes"]["model.input_tokens"] == 0 and span["attributes"]["model.output_tokens"] == 0
    assert store.get_case_bundle(CASE0_ID)["case"]["handoff_reason"] == "Policy requires manual review"


def test_react_loop_reads_observes_and_proposes_case0(tmp_path: Path) -> None:
    """EXR-4 part 1: the model chooses reads, sees each result, then proposes the in-stock V1 exchange."""
    store, categories = seeded(tmp_path)
    model = ScriptedChatModel(case0_script(categories))
    out, calls, _ = run_case0(tmp_path, model, store)
    assert [c["name"] for c in calls] == ["find_customer", "get_order", "get_policy_rules", "search_catalog", "search_catalog"]
    assert out["step_count"] == 5
    proposal = store.get_case_bundle(CASE0_ID)["proposals"][0]
    assert [(p["old_item_id"], p["new_item_id"]) for p in proposal["item_pairs"]] == [
        (KBD_ORIGINAL, KBD_NO_BACKLIGHT), (THERM_ORIGINAL, THERM_GOOGLE)]
    # Each decision saw the results of the earlier reads.
    assert [len(messages) for messages in model.seen] == [2, 4, 6, 8, 10, 12]
    last = model.seen[-1][-1]
    assert isinstance(last, ToolMessage) and "available" in last.content


def test_model_view_hides_payment_and_customer_contact_details(tmp_path: Path) -> None:
    """EXR-4 part 1: no payment data or customer contact details are sent to the provider."""
    store, categories = seeded(tmp_path)
    model = ScriptedChatModel(case0_script(categories))
    run_case0(tmp_path, model, store)
    sent = " ".join(str(m.content) for m in model.seen[-1])
    mcp = ReadOnlyMCPClient(store)
    customer = mcp.call_tool("find_customer", {"customer_id": CASE0_CUSTOMER_ID})
    order = mcp.call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})
    private = [str(customer[k]) for k in ("name", "email_masked", "zip_code")]
    private += [str(order[k]) for k in ("payment_method_id", "payment_masked")]
    assert all(private)
    for value in private:
        assert value not in sent
    assert CASE0_ORDER_ID in sent


def test_one_span_per_model_call_with_allowlisted_attributes(tmp_path: Path) -> None:
    """EXR-4 part 1: spans carry step, action type, tool, latency and tokens, never reasoning or payment text."""
    store, categories = seeded(tmp_path)
    run_case0(tmp_path, ScriptedChatModel(case0_script(categories)), store)
    spans = [s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call"]
    assert [s["attributes"]["model.step"] for s in spans] == [1, 2, 3, 4, 5, 6]
    assert [s["attributes"]["model.action_type"] for s in spans] == ["tool"] * 5 + ["propose"]
    assert [s["attributes"].get("mcp.tool") for s in spans] == [
        "find_customer", "get_order", "get_policy_rules", "search_catalog", "search_catalog", None]
    for s in spans:
        attrs = s["attributes"]
        assert attrs["model.input_tokens"] == 100 and attrs["model.output_tokens"] == 10
        assert attrs["model.latency_ms"] >= 0
        assert attrs["driver"] == "live:test/model"
    dump = json.dumps(store.get_trace_spans(CASE0_ID))
    assert "4111" not in dump and "example.com" not in dump and "Reasoning" not in dump


def test_read_budget_stops_a_model_that_never_decides(tmp_path: Path) -> None:
    """EXR-4 part 1: the 12-call budget bounds the loop; a 13th read is refused and the case is handed off."""
    store, _ = seeded(tmp_path)
    endless = [call("get_policy_rules", {}) for _ in range(13)]
    model = ScriptedChatModel(endless)
    out, calls, _ = run_case0(tmp_path, model, store)
    assert len(calls) == 12
    assert len(model.seen) == 13
    assert store.get_case_bundle(CASE0_ID)["case"]["handoff_reason"] == "Step budget exhausted"


def test_provider_failure_and_plain_text_hand_off_without_leaking(tmp_path: Path) -> None:
    """EXR-4 part 1: a provider error or a reply with no tool call fails closed to a human."""
    store, _ = seeded(tmp_path)
    model = ScriptedChatModel([AIMessage(content="I think we should refund $500 to card 4111")])
    out, calls, _ = run_case0(tmp_path, model, store)
    assert calls == []
    case = store.get_case_bundle(CASE0_ID)["case"]
    assert case["status"] == "manual_handoff"
    assert case["handoff_reason"] == "Policy requires manual review"

    class Failing(ScriptedChatModel):
        def invoke(self, messages: list[Any]) -> AIMessage:
            raise ConnectionError("sk-secret-key-123 rejected")

    driver = LiveToolCallingDriver(Failing([]), model_label="test/model")
    action = driver.next_action({"case_id": CASE0_ID, "customer_id": CASE0_CUSTOMER_ID, "order_id": CASE0_ORDER_ID}, [])
    assert action == {"type": "handoff", "reason": "Driver requested handoff"}


def test_live_run_records_a_redacted_replay_that_reproduces_the_proposal_without_a_key(tmp_path: Path) -> None:
    """EXR-4 part 1: the replay file holds only chosen actions and drives the same proposal with no model."""
    store, categories = seeded(tmp_path)
    replay_dir = tmp_path / "replays"
    recorder = ReplayRecorder(replay_dir, provider="test", model="model")
    run_case0(tmp_path, ScriptedChatModel(case0_script(categories)), store, recorder)
    text = (replay_dir / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8")
    saved = json.loads(text)
    assert saved["input_tokens"] == 600 and saved["output_tokens"] == 60
    assert saved["actions"][0] == {"type": "tool", "name": "find_customer", "arguments": {"customer_id": "$customer_id"}}
    assert saved["actions"][1]["arguments"] == {"customer_id": "$customer_id", "order_id": "$order_id"}
    for private in (CASE0_CUSTOMER_ID, CASE0_ORDER_ID, "4111", "example.com", "Reasoning"):
        assert private not in text

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    store2, _ = seeded(fresh)
    runner = ExchangeWorkflowRunner(store2, str(fresh / "ckpt.db"), driver=RecordedReplayDriver(replay_dir))
    runner.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    runner.close()
    pairs = store2.get_case_bundle(CASE0_ID)["proposals"][0]["item_pairs"]
    assert [(p["old_item_id"], p["new_item_id"]) for p in pairs] == [(KBD_ORIGINAL, KBD_NO_BACKLIGHT), (THERM_ORIGINAL, THERM_GOOGLE)]


def test_replay_of_a_refused_request_stays_refused_and_hides_the_tool_name(tmp_path: Path) -> None:
    """EXR-4 part 1: model-controlled tool names are not written to the replay file."""
    store, _ = seeded(tmp_path)
    recorder = ReplayRecorder(tmp_path / "replays", provider="test", model="model")
    run_case0(tmp_path, ScriptedChatModel([call("approve_proposal", {})]), store, recorder)
    text = (tmp_path / "replays" / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8")
    assert "approve_proposal" not in text
    driver = RecordedReplayDriver(tmp_path / "replays")
    action = driver.next_action({"case_id": CASE0_ID, "customer_id": CASE0_CUSTOMER_ID, "order_id": CASE0_ORDER_ID}, [])
    assert action["name"] == "<refused>"


def test_default_driver_is_scripted_and_live_without_key_is_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-4 part 1: no key needed by default; a live request without a key fails closed as NOT RUN."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(driver_from_env({}), ScriptedNoKeyDriver)
    assert isinstance(driver_from_env({"EXCHANGE_REPLAY_DRIVER": "replay"}, data_dir=tmp_path), RecordedReplayDriver)
    live = {"EXCHANGE_REPLAY_DRIVER": "live", "EXCHANGE_REPLAY_MODEL_PROVIDER": "anthropic", "EXCHANGE_REPLAY_MODEL_NAME": "m"}
    with pytest.raises(RuntimeError, match=r"NOT RUN \(ANTHROPIC_API_KEY is not set\)"):
        driver_from_env(live, data_dir=tmp_path)
    with pytest.raises(RuntimeError, match="NOT RUN"):
        driver_from_env({"EXCHANGE_REPLAY_DRIVER": "live"}, data_dir=tmp_path)


def test_read_only_app_starts_with_live_env_and_no_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EXR-4 part 1: rollback mode (EXCHANGE_REPLAY_READ_ONLY) must not need a live model or key."""
    from exchange_replay.api import create_app

    monkeypatch.setenv("EXCHANGE_REPLAY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EXCHANGE_REPLAY_DRIVER", "live")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "m")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    seed_case0(ExchangeStore(tmp_path / "ro.db"))
    app = create_app(db_path=tmp_path / "ro.db", checkpoint_db_path=tmp_path / "ck.db", seed_demo=False, read_only=True)
    assert app.state.runner.driver.name == "scripted-no-key"
    with pytest.raises(RuntimeError, match="NOT RUN"):
        create_app(db_path=tmp_path / "rw.db", checkpoint_db_path=tmp_path / "ck2.db", read_only=False)


def test_live_smoke_without_a_key_exits_not_run_and_leaves_no_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """EXR-4 part 1: an unrun live smoke says NOT RUN, exits non-zero and creates nothing."""
    import tempfile

    from evals import live_smoke

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "m")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert live_smoke.main() == 2
    assert "NOT RUN" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_message_preparation_failure_leaves_no_model_span_and_no_count() -> None:
    """A failure before the provider call must not export a model.call span that SQLite would drop."""
    from types import SimpleNamespace

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    driver = LiveToolCallingDriver(ScriptedChatModel([call("find_customer", {"customer_id": "c"})]), model_label="stand-in",
                                   tracer=SimpleNamespace(tracer=provider.get_tracer("test")))

    def broken(context, observations):
        raise ValueError("cannot build")
    driver._messages = broken
    with pytest.raises(ValueError):
        driver.next_action({"case_id": "k", "customer_id": "c", "order_id": "o"}, [])
    assert exporter.get_finished_spans() == () and driver.model_calls == 0
