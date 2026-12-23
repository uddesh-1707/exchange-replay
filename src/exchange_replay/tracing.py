"""Local OpenTelemetry tracing with allowlisted redaction and SQLite persistence."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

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
