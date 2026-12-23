"""OTLP export to a local collector (EXR-4 part trace-debugging, goal a): redacted spans leave, SQLite keeps its copy."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.tracing import TraceManager


class _Collector:
    def __init__(self) -> None:
        self.bodies: list[bytes] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                outer.bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}/v1/traces"

    def spans(self):
        out = []
        for body in self.bodies:
            req = ExportTraceServiceRequest()
            req.ParseFromString(body)
            for rs in req.resource_spans:
                for ss in rs.scope_spans:
                    out.extend(ss.spans)
        return out

    def close(self) -> None:
        self.server.shutdown()


def _emit(manager: TraceManager) -> None:
    with manager.tracer.start_as_current_span("agent.manual_handoff") as span:
        span.set_attribute("case_id", "case_0")
        span.set_attribute("handoff_reason", "Mail jane.doe@example.com card 4111 1111 1111 1111")
        span.set_attribute("customer_email", "jane.doe@example.com")  # not on the allowlist
        span.add_event("exception", {"exception.message": "jane.doe@example.com"})


def test_otlp_receives_only_redacted_spans_and_sqlite_keeps_copy(tmp_path: Path) -> None:
    collector = _Collector()
    try:
        store = ExchangeStore(tmp_path / "ex.db")
        manager = TraceManager(store=store, otlp_endpoint=collector.endpoint)
        _emit(manager)
        manager.flush()
        spans = collector.spans()
        assert [s.name for s in spans] == ["agent.manual_handoff"]
        sent = {kv.key: kv.value.string_value for kv in spans[0].attributes}
        assert set(sent) == {"case_id", "handoff_reason"}
        assert sent["handoff_reason"] == "Mail [REDACTED_EMAIL] card \u2022\u2022\u2022\u2022 1111"
        assert not spans[0].events
        assert b"jane.doe" not in b"".join(collector.bodies)
        assert [s["name"] for s in store.get_trace_spans("case_0")] == ["agent.manual_handoff"]
    finally:
        collector.close()


def test_unreachable_collector_does_not_break_sqlite_tracing(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "ex.db")
    manager = TraceManager(store=store, otlp_endpoint="http://127.0.0.1:9/v1/traces")
    _emit(manager)
    manager.flush()
    assert [s["name"] for s in store.get_trace_spans("case_0")] == ["agent.manual_handoff"]


def test_no_endpoint_means_no_forwarding(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("EXCHANGE_REPLAY_OTLP_ENDPOINT", raising=False)
    manager = TraceManager(store=ExchangeStore(tmp_path / "ex.db"))
    assert manager.forward_exporter is None
    assert len(manager.provider._active_span_processor._span_processors) == 1
