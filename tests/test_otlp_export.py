"""OTLP export to a local collector (EXR-4 part trace-debugging, goal a): redacted spans leave, SQLite keeps its copy."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import NonRecordingSpan, SpanContext, Status, StatusCode, TraceFlags, TraceState, set_span_in_context

from exchange_replay.domain.db import ExchangeStore
from exchange_replay import tracing
from exchange_replay.tracing import OTLP_ENDPOINT_ENV, RedactingForwardExporter, TraceManager


class _Collector:
    def __init__(self) -> None:
        self.bodies: list[bytes] = []
        self.headers: list[dict[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                outer.headers.append({k.lower(): v for k, v in self.headers.items()})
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


def test_a_failing_forward_target_reports_failure_instead_of_raising() -> None:
    class Broken(SpanExporter):
        def export(self, spans):
            raise RuntimeError("collector exploded")

    manager = TraceManager(otlp_endpoint=None, provider=TracerProvider())
    with manager.tracer.start_as_current_span("agent.manual_handoff"):
        pass
    assert RedactingForwardExporter(Broken()).export(list(_finished_spans(manager))) == SpanExportResult.FAILURE


def _finished_spans(manager: TraceManager):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    manager.provider.add_span_processor(SimpleSpanProcessor(memory))
    with manager.tracer.start_as_current_span("agent.manual_handoff"):
        pass
    return memory.get_finished_spans()


def test_environment_variable_turns_export_on_and_its_absence_keeps_spans_local(tmp_path: Path, monkeypatch) -> None:
    collector = _Collector()
    try:
        monkeypatch.delenv(OTLP_ENDPOINT_ENV, raising=False)
        built: list[str] = []
        real_factory = tracing.otlp_exporter_for
        monkeypatch.setattr(tracing, "otlp_exporter_for", lambda endpoint, headers=None: built.append(endpoint) or real_factory(endpoint, headers))
        off = TraceManager(store=ExchangeStore(tmp_path / "off.db"))
        assert built == []  # no exporter is even built without an endpoint
        _emit(off)
        off.flush()
        off.close()
        assert collector.bodies == []
        monkeypatch.setenv(OTLP_ENDPOINT_ENV, collector.endpoint)
        on = TraceManager(store=ExchangeStore(tmp_path / "on.db"))
        assert built == [collector.endpoint]
        _emit(on)
        on.flush()
        on.close()
        assert len(collector.spans()) == 1
    finally:
        collector.close()


def test_export_request_carries_no_ambient_otlp_credentials(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer generic-marker")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-api-key=traces-marker")
    collector = _Collector()
    manager = TraceManager(store=ExchangeStore(tmp_path / "ex.db"), otlp_endpoint=collector.endpoint)
    try:
        _emit(manager)
        manager.flush()
        assert len(collector.headers) == 1
        sent = " ".join(f"{k}={v}" for k, v in collector.headers[0].items())
        assert "marker" not in sent and "authorization" not in collector.headers[0] and "x-api-key" not in collector.headers[0]
    finally:
        manager.close()
        collector.close()


def test_read_only_rollback_forwards_nothing(tmp_path: Path, monkeypatch) -> None:
    ExchangeStore(tmp_path / "ex.db")
    collector = _Collector()
    built: list[str] = []
    monkeypatch.setattr(tracing, "otlp_exporter_for", lambda endpoint, headers=None: built.append(endpoint))
    try:
        manager = TraceManager(store=ExchangeStore(tmp_path / "ex.db", read_only=True), otlp_endpoint=collector.endpoint)
        assert built == []
        _emit(manager)
        manager.flush()
        manager.close()
        assert collector.bodies == []
    finally:
        collector.close()


def test_close_shuts_down_the_exporter_only_for_a_provider_the_manager_created(tmp_path: Path, monkeypatch) -> None:
    class Recording(SpanExporter):
        shutdowns = 0

        def export(self, spans):
            return SpanExportResult.SUCCESS

        def shutdown(self):
            Recording.shutdowns += 1

    monkeypatch.setattr(tracing, "otlp_exporter_for", lambda endpoint, headers=None: Recording())
    store = ExchangeStore(tmp_path / "ex.db")
    TraceManager(store=store, otlp_endpoint="http://x/v1/traces").close()
    assert Recording.shutdowns == 1
    injected = TracerProvider()
    TraceManager(store=store, provider=injected, otlp_endpoint="http://x/v1/traces").close()
    assert Recording.shutdowns == 1  # the injected provider belongs to its creator
    injected.shutdown()
    assert Recording.shutdowns == 2


def test_collector_credentials_reach_only_the_exporter_request(tmp_path: Path, monkeypatch, caplog) -> None:
    """Review of f2391c4: credentials for the collector go to its HTTP request and nowhere else."""
    monkeypatch.setenv(tracing.OTLP_HEADERS_ENV, "authorization=Bearer collector-secret-7")
    collector = _Collector()
    store = ExchangeStore(tmp_path / "ex.db")
    manager = TraceManager(store=store, otlp_endpoint=collector.endpoint)
    try:
        with caplog.at_level("DEBUG"):
            _emit(manager)
            manager.flush()
            down = TraceManager(store=store, otlp_endpoint="http://127.0.0.1:9/v1/traces")
            _emit(down)
            down.flush()
            down.close()
        assert collector.headers[0]["authorization"] == "Bearer collector-secret-7"
        assert "collector-secret-7" not in repr(manager) + repr(down)
        assert "collector-secret-7" not in caplog.text
        assert "collector-secret-7" not in " ".join(r.getMessage() for r in caplog.records)
        assert "collector-secret-7" not in b"".join(collector.bodies).decode("latin-1")
        on_disk = b"".join(p.read_bytes() for p in tmp_path.glob("ex.db*"))
        assert b"collector-secret-7" not in on_disk
    finally:
        manager.close()
        collector.close()


def test_endpoint_with_embedded_credentials_is_refused_without_echoing_them(tmp_path: Path) -> None:
    try:
        TraceManager(store=ExchangeStore(tmp_path / "ex.db"), otlp_endpoint="http://user:url-secret-9@127.0.0.1:6006/v1/traces")
    except RuntimeError as exc:
        assert "url-secret-9" not in str(exc) and tracing.OTLP_HEADERS_ENV in str(exc)
    else:
        raise AssertionError("an endpoint embedding credentials must be refused")


def test_malformed_collector_headers_do_not_break_sqlite_only_or_read_only_startup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(tracing.OTLP_HEADERS_ENV, "not-a-header")
    monkeypatch.delenv(OTLP_ENDPOINT_ENV, raising=False)
    TraceManager(store=ExchangeStore(tmp_path / "a.db")).close()
    ExchangeStore(tmp_path / "b.db")
    TraceManager(store=ExchangeStore(tmp_path / "b.db", read_only=True), otlp_endpoint="http://127.0.0.1:9/v1/traces").close()
    try:
        TraceManager(store=ExchangeStore(tmp_path / "c.db"), otlp_endpoint="http://127.0.0.1:9/v1/traces")
    except RuntimeError as exc:
        assert tracing.OTLP_HEADERS_ENV in str(exc)
    else:
        raise AssertionError("malformed headers must be refused once forwarding is on")
