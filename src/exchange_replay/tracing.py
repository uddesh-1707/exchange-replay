"""Local OpenTelemetry tracing with allowlisted redaction and SQLite persistence."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status, StatusCode, TraceFlags

from exchange_replay.metrics import Metrics

OTLP_ENDPOINT_ENV = "EXCHANGE_REPLAY_OTLP_ENDPOINT"
PHOENIX_PROJECT = "exchange-replay"
MAX_REMOTE_SPANS = 200
_HEX16 = re.compile(r"[0-9a-f]{16}")
_SPAN_NAME = re.compile(r"[A-Za-z0-9_.:\- ]{1,80}")

_ALLOWED_ATTRS = {
    "case_id",
    "proposal_id",
    "proposal_version",
    "actor_role",
    "mcp.tool",
    "mcp.outcome",
    "commit.committed",
    "commit.idempotent_replay",
    "commit.blocked_reason",
    "receipt_id",
    "guard.outcome",
    "policy.version",
    "step_count",
    "driver",
    "handoff_reason",
    "decision",
    "model.step",
    "model.action_type",
    "model.latency_ms",
    "model.input_tokens",
    "model.output_tokens",
    "trace.error",
}
_CARD_RE = re.compile(r"\b(\d{4})[- ]?(\d{4})[- ]?(\d{4})[- ]?(\d{4})\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def scrub_text(value: str) -> str:
    """Mask card numbers (keeping the last four digits) and email addresses."""
    value = _CARD_RE.sub(lambda m: f"•••• {m.group(4)}", value)
    return _EMAIL_RE.sub("[REDACTED_EMAIL]", value)


def sanitize_attributes(raw_attrs: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only allowlisted attributes and scrub any card/email patterns."""
    cleaned: dict[str, Any] = {}
    for k, v in (raw_attrs or {}).items():
        if k not in _ALLOWED_ATTRS:
            continue
        if isinstance(v, str):
            v = scrub_text(v)
        cleaned[k] = v
    return cleaned


class PersistentRedactedExporter(SpanExporter):
    """Persists redacted spans into ExchangeStore without keeping a duplicate memory list."""

    def __init__(self, store: Any | None = None) -> None:
        self.store = store
        self.metrics = getattr(store, "metrics", None) or Metrics()
        self._memory_spans: list[dict[str, Any]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        batch: list[dict[str, Any]] = []
        for span in spans:
            ctx = span.get_span_context()
            assert ctx is not None  # a finished span always has its own context
            parent = span.parent
            attrs = sanitize_attributes(dict(span.attributes or {}))
            record: dict[str, Any] = {
                "name": span.name,
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "parent_span_id": format(parent.span_id, "016x") if parent else None,
                "duration_ms": round(((span.end_time or 0) - (span.start_time or 0)) / 1_000_000, 3),
                "attributes": attrs,
                "status": span.status.status_code.name,
            }
            self.metrics.span_finished(span.name, attrs, record["duration_ms"], record["status"])
            case_id = attrs.get("case_id")
            if self.store is not None:
                if isinstance(case_id, str):
                    batch.append(dict(
                        span_id=record["span_id"],
                        case_id=case_id,
                        trace_id=record["trace_id"],
                        parent_span_id=record["parent_span_id"],
                        name=record["name"],
                        duration_ms=record["duration_ms"],
                        attributes_json=json.dumps(attrs, sort_keys=True),
                        status=record["status"],
                        created_at=datetime.now(UTC).isoformat(),
                    ))
            else:
                self._memory_spans.append(record)
        if batch and self.store is not None:
            self.store.record_trace_spans(batch)
        return SpanExportResult.SUCCESS

    def take_all(self) -> list[dict[str, Any]]:
        """Remove and return every in-memory span (a store-less exporter's only copy)."""
        taken, self._memory_spans = self._memory_spans, []
        return taken

    def for_case(self, case_id: str) -> list[dict[str, Any]]:
        if self.store is not None:
            return self.store.get_trace_spans(case_id)
        return [s for s in self._memory_spans if s["attributes"].get("case_id") == case_id]


class RedactingForwardExporter(SpanExporter):
    """Forwards spans to another exporter (OTLP) carrying only what the SQLite copy also holds.

    Rebuilt from scratch: allowlisted, scrubbed attributes; the status code without its description
    (exception text); the span and trace ids without trace state; a fixed resource, so environment
    attributes such as OTEL_RESOURCE_ATTRIBUTES stay local; no events or links. A failing endpoint
    reports FAILURE and never raises, so a stopped Phoenix cannot break a case.
    """

    def __init__(self, inner: SpanExporter) -> None:
        self.inner = inner

    @staticmethod
    def _bare(ctx: SpanContext) -> SpanContext:
        return SpanContext(ctx.trace_id, ctx.span_id, ctx.is_remote, ctx.trace_flags)

    def export(self, spans: Any) -> SpanExportResult:
        resource = Resource({"service.name": "exchange-replay", "openinference.project.name": PHOENIX_PROJECT})
        clean = [
            ReadableSpan(
                name=s.name,
                context=self._bare(s.get_span_context()),
                parent=self._bare(s.parent) if s.parent else None,
                resource=resource,
                attributes=sanitize_attributes(dict(s.attributes or {})),
                kind=s.kind,
                status=Status(s.status.status_code),
                start_time=s.start_time,
                end_time=s.end_time,
                instrumentation_scope=InstrumentationScope("exchange_replay"),
            )
            for s in spans
        ]
        try:
            return self.inner.export(clean)
        except Exception:  # noqa: BLE001 - tracing must never break a case
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.inner.force_flush(timeout_millis)


# Numeric loopback only: a name such as "localhost" goes through DNS and could resolve off-machine. The supplied
# Compose file sets COMPOSE_FLAG to opt in to its one fixed Phoenix service name; no other name is ever accepted.
LOOPBACK_HOSTS = {"127.0.0.1", "::1"}
COMPOSE_PHOENIX_HOST = "phoenix"
COMPOSE_FLAG_ENV = "EXCHANGE_REPLAY_OTLP_COMPOSE"
_BAD_ENDPOINT = f"{OTLP_ENDPOINT_ENV} must be a plain http URL with a port for a local Phoenix (127.0.0.1 or the Compose service)"


class LocalPhoenixExporter(SpanExporter):
    """Posts OTLP/HTTP protobuf to a local Phoenix and nothing else.

    It does not use the SDK's HTTP exporter, which reads OTEL_EXPORTER_OTLP_* variables (headers, client
    certificates, compression) and would need process-wide environment edits to ignore them. This sends a fixed
    content type only, over a session that ignores proxy, netrc and CA-bundle variables and refuses redirects.
    """

    def __init__(self, endpoint: str) -> None:
        import requests

        try:
            parts = urlsplit(endpoint)
            host, port = parts.hostname, parts.port
        except ValueError:
            raise RuntimeError(_BAD_ENDPOINT) from None  # the parser's own message can quote the input
        local = host in LOOPBACK_HOSTS or (host == COMPOSE_PHOENIX_HOST and os.environ.get(COMPOSE_FLAG_ENV) == "1")
        if parts.scheme != "http" or not local or port is None or parts.username or parts.password or parts.query:
            raise RuntimeError(_BAD_ENDPOINT)
        self._endpoint = endpoint
        self._session = requests.Session()
        self._session.trust_env = False

    def export(self, spans: Any) -> SpanExportResult:
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

        try:
            response = self._session.post(
                self._endpoint, data=encode_spans(spans).SerializeToString(),
                headers={"Content-Type": "application/x-protobuf"}, timeout=3, allow_redirects=False)
        except Exception:  # noqa: BLE001 - a stopped Phoenix must not break a case
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS if response.status_code == 200 else SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._session.close()


def otlp_exporter_for(endpoint: str) -> SpanExporter:
    return LocalPhoenixExporter(endpoint)


@dataclass
class TraceManager:
    """Owns the span pipeline; ``close`` stops the OTLP batch worker only for a provider this manager created."""

    store: Any | None = None
    provider: TracerProvider | None = None
    otlp_endpoint: str | None = field(default=None, repr=False)
    exporter: PersistentRedactedExporter = field(init=False)

    def __post_init__(self) -> None:
        self._owns_provider = self.provider is None
        self._forwarder: BatchSpanProcessor | None = None
        if self.provider is None:
            self.provider = TracerProvider(
                resource=Resource({"service.name": "exchange-replay", "openinference.project.name": PHOENIX_PROJECT}))
        self.exporter = PersistentRedactedExporter(store=self.store)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        endpoint = self.otlp_endpoint if self.otlp_endpoint is not None else os.environ.get(OTLP_ENDPOINT_ENV, "")
        # Read-only rollback must not write anywhere new, so it forwards nothing; existing traces stay readable.
        if endpoint and not getattr(self.store, "read_only", False):
            # Batched so a slow or stopped collector never delays a case.
            self._forwarder = BatchSpanProcessor(RedactingForwardExporter(otlp_exporter_for(endpoint)), schedule_delay_millis=500)
            self.provider.add_span_processor(self._forwarder)
        self.tracer = self.provider.get_tracer("exchange_replay")

    def ingest_remote_spans(self, spans: list[dict[str, Any]], *, case_id: str, trace_id: str, parent_span_id: str) -> None:
        """Store and forward spans another process recorded for ``case_id``, hung under this process's current span.

        The worker's own roots become children of ``parent_span_id`` in this trace, so the timeline reads as if the
        read loop had run here. Attributes are cleaned again, and a span for any other case is dropped: nothing from
        another process is trusted to be redacted or to name its own case.
        """
        valid = [r for r in (self._remote_record(s, case_id) for s in spans[:MAX_REMOTE_SPANS]) if r is not None]
        ids = {r["span_id"] for r in valid}
        batch = []
        for rec in valid:
            parent = rec["parent"] if rec["parent"] in ids else parent_span_id
            attrs = rec["attrs"]
            self.exporter.metrics.span_finished(rec["name"], attrs, rec["duration"], rec["status"])
            batch.append(dict(
                span_id=rec["span_id"], case_id=case_id, trace_id=trace_id, parent_span_id=parent, name=rec["name"],
                duration_ms=rec["duration"], attributes_json=json.dumps(attrs, sort_keys=True), status=rec["status"],
                created_at=datetime.now(UTC).isoformat(),
            ))
            if self._forwarder is not None:
                self._forwarder.on_end(self._readable(rec["name"], rec["span_id"], parent, trace_id, attrs, rec["duration"], rec["status"]))
        if batch and self.store is not None:
            self.store.record_trace_spans(batch)

    @staticmethod
    def _remote_record(span: Any, case_id: str) -> dict[str, Any] | None:
        """One bounded, well-formed record from a remote span, or None: bad telemetry is dropped, never raised."""
        try:
            attrs = sanitize_attributes(span.get("attributes"))
            span_id, parent = span["span_id"], span.get("parent_span_id")
            raw_duration, name = span["duration_ms"], span["name"]
            # Type-checked before any numeric conversion: float() of a huge int raises OverflowError, and a name with
            # control characters would be rejected by the database write that stores the whole batch.
            if type(raw_duration) not in (int, float) or not isinstance(name, str) or not _SPAN_NAME.fullmatch(name):
                return None
            duration = float(raw_duration)
            if attrs.get("case_id") != case_id or not isinstance(span_id, str) or not _HEX16.fullmatch(span_id):
                return None
            if parent is not None and not (isinstance(parent, str) and _HEX16.fullmatch(parent)):
                parent = None
            if not 0 <= duration < 86_400_000 or span["status"] not in ("OK", "ERROR", "UNSET"):
                return None
            return {"attrs": attrs, "span_id": span_id, "parent": parent, "duration": duration,
                    "name": name, "status": span["status"]}
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            return None

    @staticmethod
    def _readable(name: str, span_id: str, parent: str, trace_id: str, attrs: dict[str, Any], duration_ms: float,
                  status: str) -> ReadableSpan:
        flags = TraceFlags(TraceFlags.SAMPLED)  # the batch processor drops unsampled spans
        end = time.time_ns()
        return ReadableSpan(
            name=name, context=SpanContext(int(trace_id, 16), int(span_id, 16), False, flags),
            parent=SpanContext(int(trace_id, 16), int(parent, 16), False, flags), attributes=attrs,
            status=Status(StatusCode.ERROR if status == "ERROR" else StatusCode.OK),
            start_time=end - int(duration_ms * 1_000_000), end_time=end)

    def flush(self) -> None:
        assert self.provider is not None  # __post_init__ always sets it
        self.provider.force_flush(5000)

    def close(self) -> None:
        if self._owns_provider:
            assert self.provider is not None  # __post_init__ always sets it
            self.provider.shutdown()
            self._owns_provider = False

    def export_case_json(self, case_id: str) -> str:
        payload = {
            "exported_at": datetime.now(UTC).isoformat(),
            "case_id": case_id,
            "redacted": True,
            "spans": self.exporter.for_case(case_id),
        }
        return json.dumps(payload, indent=2)
