"""OTLP export to a local collector (EXR-4 part trace-debugging, goal a): redacted spans leave, SQLite keeps its copy."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import NonRecordingSpan, SpanContext, Status, StatusCode, TraceFlags, TraceState, set_span_in_context

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.tracing import OTLP_ENDPOINT_ENV, TraceManager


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


def _batch_workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "OtelBatchSpanRecordProcessor"]


def _emit(manager: TraceManager) -> None:
    secret_parent = NonRecordingSpan(SpanContext(
        trace_id=0xABCDEF, span_id=0x1234, is_remote=True, trace_flags=TraceFlags(1),
        trace_state=TraceState([("vendor", "tracestate-secret")])))
    with manager.tracer.start_as_current_span("agent.manual_handoff", context=set_span_in_context(secret_parent)) as span:
        span.set_attribute("case_id", "case_0")
        span.set_attribute("handoff_reason", "Mail jane.doe@example.com card 4111 1111 1111 1111")
        span.set_attribute("customer_email", "jane.doe@example.com")  # not on the allowlist
        span.add_event("exception", {"exception.message": "event-secret"})
        span.set_status(Status(StatusCode.ERROR, "status-secret jane.doe@example.com"))


def test_otlp_receives_only_redacted_spans_and_sqlite_keeps_copy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "host.name=resource-secret")
    collector = _Collector()
    manager = TraceManager(store=ExchangeStore(tmp_path / "ex.db"), otlp_endpoint=collector.endpoint)
    try:
        _emit(manager)
        manager.flush()
        spans = collector.spans()
        assert [s.name for s in spans] == ["agent.manual_handoff"]
        sent = {kv.key: kv.value.string_value for kv in spans[0].attributes}
        assert sent == {"case_id": "case_0", "handoff_reason": "Mail [REDACTED_EMAIL] card \u2022\u2022\u2022\u2022 1111"}
        assert spans[0].status.code == StatusCode.ERROR.value and spans[0].status.message == ""
        assert not spans[0].events and not spans[0].trace_state and not spans[0].links
        resource = ExportTraceServiceRequest.FromString(collector.bodies[0]).resource_spans[0].resource
        assert {kv.key for kv in resource.attributes} == {"service.name", "openinference.project.name"}
        everything = b"".join(collector.bodies)
        for secret in (b"jane.doe", b"4111", b"event-secret", b"status-secret", b"resource-secret", b"tracestate-secret"):
            assert secret not in everything
        assert [s["name"] for s in manager.store.get_trace_spans("case_0")] == ["agent.manual_handoff"]
    finally:
        manager.close()
        collector.close()


def test_unreachable_collector_does_not_break_sqlite_tracing(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "ex.db")
    manager = TraceManager(store=store, otlp_endpoint="http://127.0.0.1:9/v1/traces")
    try:
        _emit(manager)
        manager.flush()
        assert [s["name"] for s in store.get_trace_spans("case_0")] == ["agent.manual_handoff"]
    finally:
        manager.close()


def test_environment_variable_turns_export_on_and_its_absence_keeps_spans_local(tmp_path: Path, monkeypatch) -> None:
    collector = _Collector()
    try:
        monkeypatch.delenv(OTLP_ENDPOINT_ENV, raising=False)
        workers = len(_batch_workers())
        off = TraceManager(store=ExchangeStore(tmp_path / "off.db"))
        assert len(_batch_workers()) == workers  # no forwarding pipeline without an endpoint
        _emit(off)
        off.flush()
        off.close()
        assert collector.bodies == []
        monkeypatch.setenv(OTLP_ENDPOINT_ENV, collector.endpoint)
        on = TraceManager(store=ExchangeStore(tmp_path / "on.db"))
        _emit(on)
        on.flush()
        on.close()
        assert len(collector.spans()) == 1
    finally:
        collector.close()


def test_close_stops_the_batch_worker_only_for_a_provider_the_manager_created(tmp_path: Path) -> None:
    before = len(_batch_workers())
    store = ExchangeStore(tmp_path / "ex.db")
    owned = TraceManager(store=store, otlp_endpoint="http://127.0.0.1:9/v1/traces")
    assert len(_batch_workers()) == before + 1
    owned.close()
    assert len(_batch_workers()) == before

    injected = TracerProvider()
    shared = TraceManager(store=store, provider=injected, otlp_endpoint="http://127.0.0.1:9/v1/traces")
    shared.close()
    assert len(_batch_workers()) == before + 1  # still running: the injected provider belongs to its creator
    injected.shutdown()
    assert len(_batch_workers()) == before
