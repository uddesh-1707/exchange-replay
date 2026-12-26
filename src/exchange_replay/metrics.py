"""OpenTelemetry metrics for the pilot KPIs in the runbook, rendered as Prometheus text.

The SDK's in-memory reader holds the values, so no exporter dependency is added; ``render_prometheus``
writes the text exposition format by hand. Instruments belong to one ``Metrics`` object, never to the global
meter provider, so two apps or tests in one process cannot share counts.
"""

from __future__ import annotations

from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import Histogram as HistogramData
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, Sum
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View

# Approved proposals blocked at commit because stock or price drifted after approval. This is the runbook's
# stale-block rate numerator; the denominator is every supervisor approval.
STALE_REASONS = frozenset({"variant_unavailable", "variant_price_changed", "quote_mismatch"})

# Seconds. The 60 s bound is the commit-latency SLO in docs/runbook.md, so it must stay a bucket edge.
LATENCY_BUCKETS = (1.0, 5.0, 15.0, 60.0, 300.0, 900.0, 3600.0)
TOOL_BUCKETS = (0.005, 0.025, 0.1, 0.5, 1.0, 5.0)
TOKEN_BUCKETS = (100.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)

APPROVED = "exchange_replay_proposals_approved"
STALE = "exchange_replay_stale_blocks"
COMMITS = "exchange_replay_commit_outcomes"
APPROVAL_TO_COMMIT = "exchange_replay_approval_to_commit_seconds"
MODEL_TOKENS = "exchange_replay_model_step_tokens"
TOOL_LATENCY = "exchange_replay_tool_call_seconds"

_HISTOGRAMS = {
    APPROVAL_TO_COMMIT: LATENCY_BUCKETS,
    MODEL_TOKENS: TOKEN_BUCKETS,
    TOOL_LATENCY: TOOL_BUCKETS,
}


class Metrics:
    def __init__(self) -> None:
        self.reader = InMemoryMetricReader()
        views = [
            View(instrument_name=name, aggregation=ExplicitBucketHistogramAggregation(buckets))
            for name, buckets in _HISTOGRAMS.items()
        ]
        self._provider = MeterProvider(metric_readers=[self.reader], views=views)
        meter = self._provider.get_meter("exchange_replay")
        self._approved = meter.create_counter(APPROVED, description="Supervisor approvals recorded")
        self._stale = meter.create_counter(STALE, description="Approved proposals blocked at commit by stock or price drift")
        self._commits = meter.create_counter(COMMITS, description="Commit attempts by outcome and reason")
        self._approval_to_commit = meter.create_histogram(
            APPROVAL_TO_COMMIT, unit="s", description="Supervisor approval to successful commit")
        self._tokens = meter.create_histogram(MODEL_TOKENS, description="Tokens used by one model step")
        self._tool = meter.create_histogram(TOOL_LATENCY, unit="s", description="Agent tool call duration")

    def proposal_approved(self) -> None:
        self._approved.add(1)

    def commit_attempt(self, outcome: str, reason: str, approval_to_commit_seconds: float | None = None) -> None:
        """``outcome`` is committed, replayed, blocked or error; ``reason`` is the block or error code, empty otherwise."""
        self._commits.add(1, {"outcome": outcome, "reason": reason})
        if outcome == "blocked" and reason in STALE_REASONS:
            self._stale.add(1)
        if outcome == "committed" and approval_to_commit_seconds is not None:
            self._approval_to_commit.record(max(approval_to_commit_seconds, 0.0))

    def span_finished(self, name: str, attributes: dict[str, Any], duration_ms: float, status: str) -> None:
        if name == "model.call":
            for direction, key in (("input", "model.input_tokens"), ("output", "model.output_tokens")):
                value = attributes.get(key)
                if isinstance(value, int):
                    self._tokens.record(value, {"direction": direction})
        elif name.startswith("mcp."):
            outcome = "ok" if status != "ERROR" and attributes.get("mcp.outcome", "ok") == "ok" else "error"
            self._tool.record(duration_ms / 1000.0, {"tool": name.removeprefix("mcp."), "outcome": outcome})

    def render_prometheus(self) -> str:
        data = self.reader.get_metrics_data()
        lines: list[str] = []
        if data is None:
            return ""
        for resource in data.resource_metrics:
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    series = metric.data
                    description = metric.description or ""
                    if isinstance(series, Sum):
                        name = f"{metric.name}_total"
                        _header(lines, name, description, "counter")
                        for number in series.data_points:
                            lines.append(f"{name}{_labels(number.attributes)} {number.value}")
                    elif isinstance(series, HistogramData):
                        _header(lines, metric.name, description, "histogram")
                        for hist in series.data_points:
                            cumulative = 0
                            for bound, count in zip(hist.explicit_bounds, hist.bucket_counts):
                                cumulative += count
                                lines.append(f"{metric.name}_bucket{_labels(hist.attributes, le=repr(float(bound)))} {cumulative}")
                            lines.append(f"{metric.name}_bucket{_labels(hist.attributes, le='+Inf')} {hist.count}")
                            lines.append(f"{metric.name}_sum{_labels(hist.attributes)} {hist.sum}")
                            lines.append(f"{metric.name}_count{_labels(hist.attributes)} {hist.count}")
        return "\n".join(lines) + "\n"


def _header(lines: list[str], name: str, description: str, kind: str) -> None:
    lines.append(f"# HELP {name} {description}")
    lines.append(f"# TYPE {name} {kind}")


def _labels(attributes: Any, **extra: str) -> str:
    pairs = {**{str(k): str(v) for k, v in (attributes or {}).items()}, **extra}
    if not pairs:
        return ""
    body = ",".join(f'{k}="{_escape(v)}"' for k, v in sorted(pairs.items()))
    return "{" + body + "}"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
