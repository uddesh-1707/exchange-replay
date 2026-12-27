"""Per-case trace timeline: classify stored redacted spans into bars so the queue reads without Phoenix."""

from __future__ import annotations

import html
import re
from typing import Any, cast

KIND_LABELS = {
    "reasoning": "Reasoning step",
    "tool": "Tool call",
    "guard": "Guard check",
    "approval": "Approval",
    "agent": "Agent phase",
}


def plain_reason(reason: str) -> str:
    """Drop variant ids from a recorded reason; the item title that follows them says the same in words."""
    reason = re.sub(
        r"set \d{6,} available=(True|False)",
        lambda m: "marked an item " + ("in stock" if m[1] == "True" else "out of stock"),
        reason,
    )
    return re.sub(r"variant \d{6,} \((.*?)\)", r"\1", reason)


def _kind(span: dict[str, Any]) -> str:
    name = span["name"]
    if name == "model.call":
        return "reasoning"
    if name.startswith("mcp."):
        return "tool"
    if name.startswith("api.") and name != "api.commit_exchange":
        return "approval"
    if name in ("agent.prepare_proposal", "server.commit_exchange", "api.commit_exchange"):
        return "guard"
    return "agent"


def _problem(span: dict[str, Any]) -> str | None:
    """Why a step failed or was blocked, from allowlisted attributes only; None when it did not."""
    attrs = span["attributes"]
    if span["status"] == "ERROR":
        return "error"
    if attrs.get("guard.outcome"):
        return f"guard: {attrs['guard.outcome']}"
    if attrs.get("commit.blocked_reason"):
        return f"blocked: {plain_reason(str(attrs['commit.blocked_reason']))}"
    outcome = attrs.get("mcp.outcome")
    if outcome and outcome != "ok":
        return f"tool error: {outcome}"
    return None


def _label(span: dict[str, Any]) -> str:
    attrs = span["attributes"]
    if span["name"] == "model.call":
        tool = attrs.get("mcp.tool")
        return f"model step {attrs.get('model.step', '?')}: {tool or attrs.get('model.action_type', '')}"
    if attrs.get("decision"):
        return f"{span['name']} ({attrs['decision']})"
    if attrs.get("mcp.tool"):
        return f"{span['name']}"
    return span["name"]


def build_timeline(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows parents-first with kind, depth, problem and slowest flag (slowest among spans with no children)."""
    by_id = {s["span_id"]: s for s in spans}

    def depth(span: dict[str, Any]) -> int:
        d, seen = 0, set()
        parent = span.get("parent_span_id")
        while parent in by_id and parent not in seen:
            seen.add(parent)
            d += 1
            parent = by_id[parent].get("parent_span_id")
        return d

    # SQLite lists a child before its parent (a parent is stored when it ends); show parents first,
    # siblings in stored order. A span whose parent is not stored is a root.
    children: dict[str | None, list[dict[str, Any]]] = {}
    for sp in spans:
        key = sp.get("parent_span_id") if sp.get("parent_span_id") in by_id else None
        children.setdefault(key, []).append(sp)
    ordered: list[dict[str, Any]] = []

    def walk(key: str | None) -> None:
        for sp in children.get(key, []):
            ordered.append(sp)
            walk(sp["span_id"])

    walk(None)
    parents = {sp["parent_span_id"] for sp in spans if sp.get("parent_span_id")}
    rows = [
        {
            "label": _label(s),
            "kind": _kind(s),
            "duration_ms": float(s["duration_ms"]),
            "depth": depth(s),
            "problem": _problem(s),
            "leaf": s["span_id"] not in parents,
            "slowest": False,
        }
        for s in ordered
    ]
    leaves = [r for r in rows if r["leaf"]]
    if leaves:
        max(leaves, key=lambda r: cast("float", r["duration_ms"]))["slowest"] = True
    return rows


def render_timeline(spans: list[dict[str, Any]]) -> str:
    """HTML section with one bar per span; text carries every flag so colour is never the only signal."""
    if not spans:
        return ('<div class="timeline-section"><h3>Trace Timeline</h3>'
                '<p class="empty">No spans recorded for this case yet.</p></div>')
    rows = build_timeline(spans)
    widest = max((r["duration_ms"] for r in rows), default=0.0) or 1.0
    body = []
    for r in rows:
        width = max(r["duration_ms"] / widest * 100, 1.0)
        classes = ["tl-row", f"tl-{r['kind']}"]
        flags = []
        if r["problem"]:
            classes.append("tl-problem")
            flags.append(f'<span class="tl-flag tl-flag-problem">{html.escape(r["problem"])}</span>')
        if r["slowest"]:
            classes.append("tl-slowest")
            flags.append('<span class="tl-flag tl-flag-slowest">slowest step</span>')
        body.append(
            f'<div class="{" ".join(classes)}">'
            f'<span class="tl-kind">{html.escape(KIND_LABELS[r["kind"]])}</span>'
            f'<span class="tl-label" style="padding-left:{r["depth"] * 14}px">{html.escape(r["label"])}</span>'
            f'<span class="tl-track"><span class="tl-bar" style="width:{width:.1f}%"></span></span>'
            f'<span class="tl-ms">{r["duration_ms"]:.1f} ms</span><span class="tl-flags">{"".join(flags)}</span></div>'
        )
    total = sum(r["duration_ms"] for r in rows if r["leaf"])
    return (
        '<div class="timeline-section"><h3>Trace Timeline</h3>'
        f'<p class="meta">{len(rows)} spans, {total:.1f} ms across steps with no child. Bars are scaled to the longest span; '
        'an indented row ran inside its parent, the nearest row above it with less indent.</p>'
        f'{"".join(body)}</div>'
    )
