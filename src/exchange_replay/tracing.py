"""Local OpenTelemetry tracing with allowlisted redaction and SQLite persistence."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

OTLP_ENDPOINT_ENV = "EXCHANGE_REPLAY_OTLP_ENDPOINT"
OTLP_HEADERS_ENV = "EXCHANGE_REPLAY_OTLP_HEADERS"
PHOENIX_PROJECT = "exchange-replay"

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
        self._memory_spans: list[dict[str, Any]] = []

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:  # type: ignore[override]
        for span in spans:
            ctx = span.get_span_context()
            parent = span.parent
            attrs = sanitize_attributes(dict(span.attributes or {}))
            record = {
                "name": span.name,
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "parent_span_id": format(parent.span_id, "016x") if parent else None,
                "duration_ms": round(((span.end_time or 0) - (span.start_time or 0)) / 1_000_000, 3),
                "attributes": attrs,
                "status": span.status.status_code.name,
            }
            case_id = attrs.get("case_id")
            if self.store is not None:
                if isinstance(case_id, str):
                    self.store.record_trace_span(
                        span_id=record["span_id"],
                        case_id=case_id,
                        trace_id=record["trace_id"],
                        parent_span_id=record["parent_span_id"],
                        name=record["name"],
                        duration_ms=record["duration_ms"],
                        attributes_json=json.dumps(attrs, sort_keys=True),
                        status=record["status"],
                        created_at=datetime.now(timezone.utc).isoformat(),
                    )
            else:
                self._memory_spans.append(record)
        return SpanExportResult.SUCCESS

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

    def export(self, spans: Any) -> SpanExportResult:  # type: ignore[override]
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


def _collector_headers(raw: str) -> dict[str, str]:
    """Parse ``name=value,name2=value2``; values may hold credentials, so errors never quote them."""
    headers: dict[str, str] = {}
    for part in filter(None, (p.strip() for p in raw.split(","))):
        name, sep, value = part.partition("=")
        if not sep or not name.strip():
            raise RuntimeError(f"{OTLP_HEADERS_ENV} must look like name=value,name2=value2")
        headers[name.strip()] = value.strip()
    return headers


def otlp_exporter_for(endpoint: str, headers: dict[str, str] | None = None) -> SpanExporter:
    """OTLP/HTTP exporter for a collector such as Phoenix (``http://127.0.0.1:6006/v1/traces``).

    Collector credentials belong in ``headers`` (from EXCHANGE_REPLAY_OTLP_HEADERS), which only this
    exporter receives; an endpoint that embeds them is refused, without echoing it, because the URL
    ends up in SDK log lines.
    """
    import requests
    from urllib.parse import urlsplit
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    parts = urlsplit(endpoint)
    if parts.username or parts.password or parts.query:
        raise RuntimeError(f"{OTLP_ENDPOINT_ENV} must not embed credentials or a query; use {OTLP_HEADERS_ENV}")
    # The SDK reads OTEL_EXPORTER_OTLP_[TRACES_]HEADERS at construction and, depending on its version, merges
    # them into explicit headers. Those variables may hold credentials meant for another collector, so they
    # are hidden while the exporter is built. trust_env=False also stops requests attaching netrc credentials.
    session = requests.Session()
    session.trust_env = False
    hidden = {k: os.environ.pop(k) for k in list(os.environ) if k.upper().startswith("OTEL_EXPORTER_OTLP") and k.upper().endswith("HEADERS")}
    try:
        return OTLPSpanExporter(endpoint=endpoint, headers=headers or None, timeout=3, session=session)
    finally:
        os.environ.update(hidden)


@dataclass
class TraceManager:
    """Owns the span pipeline; ``close`` stops the OTLP batch worker only for a provider this manager created."""

    store: Any | None = None
    provider: TracerProvider | None = None
    otlp_endpoint: str | None = field(default=None, repr=False)
    otlp_headers: dict[str, str] | None = field(default=None, repr=False)
    exporter: PersistentRedactedExporter = field(init=False)

    def __post_init__(self) -> None:
        self._owns_provider = self.provider is None
        if self.provider is None:
            self.provider = TracerProvider(
                resource=Resource({"service.name": "exchange-replay", "openinference.project.name": PHOENIX_PROJECT}))
        self.exporter = PersistentRedactedExporter(store=self.store)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        endpoint = self.otlp_endpoint if self.otlp_endpoint is not None else os.environ.get(OTLP_ENDPOINT_ENV, "")
        # Read-only rollback must not write anywhere new, so it forwards nothing; existing traces stay readable.
        # Collector settings are not even parsed unless forwarding is on, so SQLite-only startup cannot fail on them.
        if endpoint and not getattr(self.store, "read_only", False):
            headers = self.otlp_headers if self.otlp_headers is not None else _collector_headers(os.environ.get(OTLP_HEADERS_ENV, ""))
            # Batched so a slow or stopped collector never delays a case.
            self.provider.add_span_processor(
                BatchSpanProcessor(RedactingForwardExporter(otlp_exporter_for(endpoint, headers)), schedule_delay_millis=500))
        self.tracer = self.provider.get_tracer("exchange_replay")

    def flush(self) -> None:
        self.provider.force_flush(5000)

    def close(self) -> None:
        if self._owns_provider:
            self.provider.shutdown()
            self._owns_provider = False

    def export_case_json(self, case_id: str) -> str:
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "redacted": True,
            "spans": self.exporter.for_case(case_id),
        }
        return json.dumps(payload, indent=2)
