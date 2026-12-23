"""Local OpenTelemetry tracing with redaction and SQLite persistence across restarts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

_SENSITIVE_KEYS = {"email", "zip", "zip_code", "secret", "token", "api_key", "password", "reasoning"}
_CARD_RE = re.compile(r"\b(\d{4})[- ]?(\d{4})[- ]?(\d{4})[- ]?(\d{4})\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def redact_value(key: str, value: Any) -> Any:
    """Redact sensitive attributes, payment numbers, emails, and private reasoning."""
    lower_key = key.lower()
    if any(sk in lower_key for sk in _SENSITIVE_KEYS):
        return "[REDACTED]"
    if isinstance(value, str):
        value = _CARD_RE.sub(lambda m: f"•••• {m.group(4)}", value)
        value = _EMAIL_RE.sub("[REDACTED_EMAIL]", value)
        return value
    return value


class PersistentRedactedExporter(SpanExporter):
    """Persists redacted spans into ExchangeStore so traces survive process restarts."""

    def __init__(self, store: Any | None = None) -> None:
        self.store = store
        self.spans: list[dict[str, Any]] = []

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:  # type: ignore[override]
        for span in spans:
            ctx = span.get_span_context()
            parent = span.parent
            attrs = {k: redact_value(k, v) for k, v in (span.attributes or {}).items()}
            record = {
                "name": span.name,
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
                "parent_span_id": format(parent.span_id, "016x") if parent else None,
                "duration_ms": round(((span.end_time or 0) - (span.start_time or 0)) / 1_000_000, 3),
                "attributes": attrs,
                "status": span.status.status_code.name,
            }
            self.spans.append(record)
            case_id = attrs.get("case_id")
            if self.store is not None and isinstance(case_id, str):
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
        return SpanExportResult.SUCCESS

    def for_case(self, case_id: str) -> list[dict[str, Any]]:
        if self.store is not None:
            return self.store.get_trace_spans(case_id)
        return [s for s in self.spans if s["attributes"].get("case_id") == case_id]


@dataclass
class TraceManager:
    store: Any | None = None
    provider: TracerProvider = field(default_factory=TracerProvider)
    exporter: PersistentRedactedExporter = field(init=False)

    def __post_init__(self) -> None:
        self.exporter = PersistentRedactedExporter(store=self.store)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("exchange_replay")

    def export_case_json(self, case_id: str) -> str:
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "redacted": True,
            "spans": self.exporter.for_case(case_id),
        }
        return json.dumps(payload, indent=2)
