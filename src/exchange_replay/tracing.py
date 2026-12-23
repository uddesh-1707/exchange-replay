"""Local OpenTelemetry tracing with redaction for Exchange Replay."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace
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


@dataclass
class RedactedSpanRecord:
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_time_ns: int
    end_time_ns: int
    attributes: dict[str, Any]
    status: str


class InMemoryRedactedExporter(SpanExporter):
    """Collects redacted spans in memory for case-level trace inspection and JSON export."""

    def __init__(self) -> None:
        self.spans: list[RedactedSpanRecord] = []

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:  # type: ignore[override]
        for span in spans:
            ctx = span.get_span_context()
            parent = span.parent
            attrs = {
                k: redact_value(k, v)
                for k, v in (span.attributes or {}).items()
            }
            self.spans.append(
                RedactedSpanRecord(
                    name=span.name,
                    trace_id=format(ctx.trace_id, "032x"),
                    span_id=format(ctx.span_id, "016x"),
                    parent_span_id=format(parent.span_id, "016x") if parent else None,
                    start_time_ns=span.start_time or 0,
                    end_time_ns=span.end_time or 0,
                    attributes=attrs,
                    status=span.status.status_code.name,
                )
            )
        return SpanExportResult.SUCCESS

    def for_case(self, case_id: str) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "trace_id": s.trace_id,
                "span_id": s.span_id,
                "parent_span_id": s.parent_span_id,
                "duration_ms": round((s.end_time_ns - s.start_time_ns) / 1_000_000, 3),
                "attributes": s.attributes,
                "status": s.status,
            }
            for s in self.spans
            if s.attributes.get("case_id") == case_id
        ]

    def clear(self) -> None:
        self.spans.clear()


@dataclass
class TraceManager:
    provider: TracerProvider = field(default_factory=TracerProvider)
    exporter: InMemoryRedactedExporter = field(default_factory=InMemoryRedactedExporter)

    def __post_init__(self) -> None:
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
