"""Server-rendered guided page for Exchange Replay: one stage card per beat of the stale-approval story."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from exchange_replay.timeline import build_timeline, render_timeline
from exchange_replay.timeline import plain_reason as _plain_reason

STATIC_DIR = Path(__file__).parent / "static"

# Where the plain-language tau2 report is published; unset, the panel names the file instead of linking a dead page.
REPORT_URL_ENV = "EXCHANGE_REPLAY_REPORT_URL"
REPORT_FILE = "evals/tau2_report.md"


def mount_static(app: FastAPI) -> None:
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# connect-src 'self' keeps the page's script from sending anything, the live stream included, to another origin.
# The page's few width styles are inline attributes, so only style attributes are allowed inline.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; connect-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
    "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS = (
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
)


DOCS_PATHS = frozenset({"/docs", "/redoc", "/docs/oauth2-redirect"})


class SecurityHeaders:
    """Pure ASGI so a server-sent stream is never buffered by a wrapping response class."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        # FastAPI's own /docs and /redoc pages load their assets from a CDN and run inline scripts.
        if scope["type"] != "http" or scope["path"] in DOCS_PATHS:
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                present = {name for name, _ in message.get("headers", [])}
                extra = [(n, v) for n, v in SECURITY_HEADERS if n not in present]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def install_security_headers(app: FastAPI) -> None:
    app.add_middleware(SecurityHeaders)


def _fmt_dollars(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


CASE_STATUS = {
    "open": "Not started",
    "awaiting_review": "Awaiting review",
    "needs_new_confirmation": "Needs new confirmation",
    "manual_handoff": "Handed to a person",
    "completed": "Completed",
}
PROPOSAL_STATUS = {
    "awaiting_customer": "Waiting for the customer",
    "awaiting_supervisor": "Waiting for the supervisor",
    "approved": "Approved",
    "committed": "Committed",
    "blocked": "Blocked",
    "rejected": "Rejected",
    "expired": "Expired",
    "superseded": "Replaced",
}
EVENT_NAMES = {
    "proposal_created": "Proposal created",
    "customer_confirmed": "Customer confirmed",
    "customer_declined": "Customer declined",
    "supervisor_approved": "Supervisor approved",
    "supervisor_rejected": "Supervisor rejected",
    "demo_stock_changed": "Stock changed (demo)",
    "blocked": "Commit blocked",
    "committed": "Committed",
}
ROLE_NAMES = {"system_commit": "Server", "demo_fault": "Demo fault"}


def _plain(mapping: dict[str, str], key: str) -> str:
    return mapping.get(key) or key.replace("_", " ").capitalize()


@dataclass(frozen=True)
class Step:
    title: str
    actor: str
    short: str


STEPS = (
    Step("Agent reads the order", "Agent", "The agent reads"),
    Step("Agent proposes V1", "Agent", "V1 proposed"),
    Step("Customer confirms V1", "Customer", "Customer confirms"),
    Step("Supervisor approves V1", "Supervisor", "Supervisor approves"),
    Step("Stock sells out", "Store", "Stock sells out"),
    Step("Server blocks V1, agent proposes V2", "Server", "Commit blocked"),
    Step("Customer confirms V2", "Customer", "Fresh confirmation"),
    Step("Supervisor approves V2", "Supervisor", "Fresh approval"),
    Step("Committed once", "Server", "Committed"),
)
ACTOR_MARK = {"Agent": "A", "Customer": "C", "Supervisor": "S", "Server": "DB", "Store": "!"}


@dataclass(frozen=True)
class Action:
    label: str
    path: str  # form action, relative to the case
    role: str  # value for /demo/role
    server_role: tuple[str, ...]  # session roles the server accepts
    hint: str
    fields: str = "proposal"  # proposal | none | case_id


def _step_of(bundle: dict[str, Any]) -> tuple[int, str | None]:
    """The latest beat that happened (1 when nothing has), plus a note when the case left the script."""
    case = bundle["case"]
    proposals = bundle["proposals"]
    if bundle["receipt"] and case["status"] == "completed":
        return 9, None
    if case["status"] == "manual_handoff":
        reason = _plain_reason(case.get("handoff_reason") or "no reason recorded")
        return (2 if len(proposals) < 2 else 6), f"The case was handed to a person: {reason}."
    if not proposals:
        return 1, None
    active = next((p for p in proposals if p["proposal_id"] == case.get("active_proposal_id")), proposals[-1])
    stocked_out = any(a["event_type"] == "demo_stock_changed" for a in bundle["audit_events"])
    first = active["version"] == 1
    scripted = {
        "awaiting_customer": 2 if first else 6,
        "awaiting_supervisor": 3 if first else 7,
        "approved": (5 if stocked_out else 4) if first else 8,
    }
    if active["status"] in scripted:
        return scripted[active["status"]], None
    status = _plain(PROPOSAL_STATUS, active["status"]).lower()
    return (2 if first else 6), f"V{active['version']} is {status}, so the story cannot go on by the script."


def _next_action(step: int, bundle: dict[str, Any], note: str | None) -> Action | None:
    case_id = bundle["case"]["case_id"]
    base = f"/ui/cases/{case_id}"
    active = next((p for p in bundle["proposals"] if p["proposal_id"] == bundle["case"].get("active_proposal_id")), None)
    if note is not None:
        if active is not None and active["status"] in ("approved", "blocked", "expired") and bundle["case"]["status"] != "manual_handoff":
            return Action("Run the server commit", base + "/commit", "supervisor", ("supervisor",), "Supervisor runs the commit", "none")
        return None
    return {
        1: Action("Start the agent", base + "/start", "supervisor", ("supervisor", "agent"), "Supervisor starts the case", "none"),
        2: Action("Confirm V1 as the customer", base + "/customer-confirm", "customer", ("customer",), "Customer confirms the exact terms"),
        3: Action("Approve V1 as the supervisor", base + "/supervisor-approve", "supervisor", ("supervisor",), "Supervisor approves the exact terms"),
        4: Action("Sell out the keyboard", "/ui/demo/stock-fault", "fault", ("demo_fault",), "Demo fault removes the no-backlight keyboard", "case_id"),
        5: Action("Run the server commit", base + "/commit", "supervisor", ("supervisor",), "Supervisor runs the commit; the server rechecks stock", "none"),
        6: Action("Confirm V2 as the customer", base + "/customer-confirm", "customer", ("customer",), "Fresh confirmation of the new terms"),
        7: Action("Approve V2 as the supervisor", base + "/supervisor-approve", "supervisor", ("supervisor",), "Fresh approval of the new terms"),
        8: Action("Run the server commit", base + "/commit", "supervisor", ("supervisor",), "Supervisor runs the commit", "none"),
    }.get(step)


def _hidden(prop: dict[str, Any]) -> str:
    return (
        f'<input type="hidden" name="proposal_id" value="{_esc(prop["proposal_id"])}">'
        f'<input type="hidden" name="proposal_version" value="{_esc(prop["version"])}">'
        f'<input type="hidden" name="terms_hash" value="{_esc(prop["terms_hash"])}">'
    )


def _diff(prop: dict[str, Any], gone_new: bool = False) -> str:
    rows = "".join(
        f'<div class="item"><span>{_esc(p["old_title"])}</span><small>{_fmt_dollars(p["old_price_cents"])}</small></div>'
        f'<span class="arrow" aria-label="becomes">→</span>'
        f'<div class="item{" gone" if gone_new else ""}"><span>{_esc(p["new_title"])}</span><small>{_fmt_dollars(p["new_price_cents"])}</small></div>'
        for p in prop["item_pairs"]
    )
    return f'<div class="diff" role="group" aria-label="Items exchanged">{rows}</div>'


def _tool_chips(bundle: dict[str, Any], spans: list[dict[str, Any]]) -> str:
    done = {s["attributes"].get("mcp.tool") for s in spans if s["name"].startswith("mcp.")}
    tools = (
        ("find_customer", "Find the customer"),
        ("get_order", "Read the order"),
        ("get_policy_rules", "Read the exchange policy"),
        ("search_catalog", "Search the catalog for keyboards and thermostats"),
    )
    chips = "".join(
        f'<li class="chip{"" if key in done else " pending"}"><span aria-hidden="true">{"✓" if key in done else "○"}</span>'
        f'{_esc(label)}<em>{"done" if key in done else "not yet"}</em></li>'
        for key, label in tools
    )
    return f'<ul class="chips" aria-label="Read-only tools the agent uses">{chips}</ul>'


def _stage_body(step: int, bundle: dict[str, Any], spans: list[dict[str, Any]], note: str | None) -> str:
    proposals = bundle["proposals"]
    v1 = proposals[0] if proposals else None
    latest = proposals[-1] if proposals else None
    parts: list[str] = []

    def refund(prop: dict[str, Any]) -> str:
        return (
            f'<div class="refund"><b>{_fmt_dollars(prop["refund_cents"])}</b>'
            f'<span>simulated refund to {_esc(prop["payment_masked"])} · V{_esc(prop["version"])}</span></div>'
        )

    def callout(kind: str, text: str) -> str:
        return f'<p class="note {kind}">{text}</p>'

    if step == 1:
        parts.append(
            '<p class="lede">The agent can read the shop and propose an exchange. It cannot write to the order or approve anything.</p>'
        )
        parts.append(_tool_chips(bundle, spans))
    elif step in (2, 3, 4, 5) and v1:
        parts.append(refund(v1) + _diff(v1, gone_new=step == 5))
        parts.append(
            {
                2: callout("neutral", "The agent proposed the closest in-stock keyboard. Nothing changes until a person confirms and a supervisor approves."),
                3: callout("ok", "The customer confirmed the exact V1 terms."),
                4: callout("ok", "The supervisor approved the exact V1 terms. The order is still unchanged."),
                5: callout("warn", "The no-backlight keyboard sold out after approval. V1 still shows it, so the commit must not go through."),
            }[step]
        )
    elif step in (6, 7, 8) and len(proposals) >= 2:
        if step == 6:
            parts.append(callout("bad", "The server checked stock inside the commit and blocked V1. Zero writes; the order is still delivered."))
        parts.append(refund(proposals[1]) + _diff(proposals[1]))
        parts.append(
            {
                6: callout("neutral", "The refund is larger, but V2 still needs a fresh confirmation and a fresh approval."),
                7: callout("ok", "The customer confirmed the exact V2 terms."),
                8: callout("ok", "The supervisor approved the exact V2 terms. One commit left."),
            }[step]
        )
    elif step == 9 and bundle["receipt"]:
        r = bundle["receipt"]
        assert latest is not None  # a receipt only exists once a V2 proposal was made
        parts.append(refund(latest) + _diff(latest))
        parts.append(
            callout(
                "ok",
                f"The order is now <strong>{_esc(bundle['order']['status'])}</strong> with one receipt, "
                f"<code>{_esc(r['receipt_id'])}</code>. A retry or a restart returns this receipt and writes nothing new.",
            )
        )
    elif latest:
        parts.append(refund(latest) + _diff(latest))
    if step >= 6 and len(proposals) >= 2:
        first = proposals[0]
        parts.append(
            '<details class="history"><summary>'
            f'V1 · {_fmt_dollars(first["refund_cents"])} · {_esc(_plain(PROPOSAL_STATUS, first["status"]))}</summary>'
            f'{_diff(first, gone_new=True)}</details>'
        )
    if note:
        parts.append(callout("warn", _esc(note)))
    return "".join(parts)


def _rail(step: int, bundle: dict[str, Any]) -> str:
    blocked = any(p["status"] == "blocked" for p in bundle["proposals"])
    items = []
    for n, s in enumerate(STEPS, start=1):
        state = "done" if n < step or (n == step == 9) else "cur" if n == step else ""
        bad = " bad" if n == 6 and blocked and n <= step else ""
        mark = "✓" if state == "done" and not bad else ("!" if bad else str(n))
        label = ' aria-current="step"' if n == step else ""
        items.append(
            f'<li class="{state}{bad}"{label}><i aria-hidden="true">{mark}</i>'
            f'<span>{_esc(s.title)}<small>{_esc(s.actor)}</small></span></li>'
        )
    return f'<ol class="rail" aria-label="The story in nine steps">{"".join(items)}</ol>'


def _role_note(public_demo: bool, session_role: str | None, action: Action | None) -> str:
    if action is None:
        return ""
    if public_demo:
        return f'<small class="hint">{_esc(action.hint)}. The button sets the role for you.</small>'
    return f'<small class="hint">{_esc(action.hint)}. Needs the {_esc(_plain(ROLE_NAMES, action.server_role[0]).lower())} role.</small>'


def _action_form(
    bundle: dict[str, Any],
    prop: dict[str, Any] | None,
    action: Action,
    *,
    kind: str,
    label: str | None = None,
    public_demo: bool,
    allowed: bool,
    role: str | None = None,
) -> str:
    fields = ""
    if action.fields == "proposal" and prop is not None:
        fields = _hidden(prop)
    elif action.fields == "case_id":
        fields = f'<input type="hidden" name="case_id" value="{_esc(bundle["case"]["case_id"])}">'
    data_role = f' data-role="{_esc(role or action.role)}"' if public_demo else ""
    disabled = "" if allowed else " disabled"
    return (
        f'<form method="post" action="{_esc(action.path)}"{data_role} data-step-form>{fields}'
        f'<button type="submit" class="{kind}"{disabled}>{_esc(label or action.label)}</button></form>'
    )


def _can(read_only: bool, public_demo: bool, session_role: str | None, session_customer_id: str | None, action: Action, customer_id: str) -> bool:
    if read_only:
        return False
    if public_demo:
        return True
    if session_role not in action.server_role:
        return False
    return not (action.role == "customer" and session_customer_id != customer_id)


def _stage(
    bundle: dict[str, Any],
    spans: list[dict[str, Any]],
    *,
    session_role: str | None,
    session_customer_id: str | None,
    read_only: bool,
    public_demo: bool,
) -> tuple[int, str, str]:
    step, note = _step_of(bundle)
    action = _next_action(step, bundle, note)
    case = bundle["case"]
    active = next((p for p in bundle["proposals"] if p["proposal_id"] == case.get("active_proposal_id")), None)
    meta = STEPS[step - 1]
    controls = ""
    if action is not None:
        allowed = _can(read_only, public_demo, session_role, session_customer_id, action, case["customer_id"])
        controls += _action_form(bundle, active, action, kind="primary", public_demo=public_demo, allowed=allowed)
        if step in (2, 6) and active is not None:
            decline = Action("Decline instead", f"/ui/cases/{case['case_id']}/customer-decline", "customer", ("customer",), "")
            controls += _action_form(bundle, active, decline, kind="ghost", public_demo=public_demo,
                                     allowed=_can(read_only, public_demo, session_role, session_customer_id, decline, case["customer_id"]))
        if step in (3, 7) and active is not None:
            reject = Action("Reject instead", f"/ui/cases/{case['case_id']}/supervisor-reject", "supervisor", ("supervisor",), "")
            controls += _action_form(bundle, active, reject, kind="ghost", public_demo=public_demo,
                                     allowed=_can(read_only, public_demo, session_role, session_customer_id, reject, case["customer_id"]))
        controls += _role_note(public_demo, session_role, action)
    elif step == 9 and public_demo:
        controls = '<form method="post" action="/demo/reset"><button type="submit" class="primary">Start over</button></form>'
        controls += '<small class="hint">Returns your own sandbox to the start.</small>'
    elif step == 9:
        controls = '<small class="hint">This case is finished.</small>'
    if read_only:
        controls += '<small class="hint">Read-only rollback is on, so writes and approvals are off.</small>'
    mark = ACTOR_MARK[meta.actor]
    body = _stage_body(step, bundle, spans, note)
    actor_class = meta.actor.lower()
    html_ = (
        f'<section class="stage" aria-labelledby="stage-title" aria-live="polite">'
        f'<div class="who"><span class="av av-{actor_class}" aria-hidden="true">{mark}</span>'
        f'{_esc(meta.actor)} · step {step} of 9</div>'
        f'<h2 id="stage-title">{_esc(meta.title)}</h2>{body}'
        f'<div class="act">{controls}</div>'
        f'<p class="error" role="alert" data-error hidden></p></section>'
    )
    return step, meta.title, html_


def _tiles(bundle: dict[str, Any], spans: list[dict[str, Any]]) -> str:
    committed = sum(1 for p in bundle["proposals"] if p["status"] == "committed")
    # Each commit bumps the order version once; any bump beyond the committed proposals would be a stale write.
    stale = max(0, bundle["order"]["version"] - 1 - committed)
    receipts = 1 if bundle["receipt"] else 0
    reads = sum(1 for s in spans if s["name"].startswith("mcp."))
    tiles = (
        (str(stale), "stale writes to the order"),
        (f"{receipts} receipt{'' if receipts == 1 else 's'}", "committed once; retries return it"),
        (str(reads), "read-only agent tool calls so far"),
    )
    return '<div class="tiles">' + "".join(f'<div class="tile"><b>{_esc(v)}</b><span>{_esc(t)}</span></div>' for v, t in tiles) + "</div>"


def _trace_summary(spans: list[dict[str, Any]]) -> str:
    if not spans:
        return '<p class="muted">No steps recorded yet.</p>'
    rows = build_timeline(spans)
    labels = {"tool": "Tool calls", "reasoning": "Model steps", "guard": "Guard checks", "approval": "Approvals", "agent": "Agent phases"}
    peak = max(sum(1 for r in rows if r["kind"] == k) for k in labels) or 1
    lines = []
    for kind, label in labels.items():
        count = sum(1 for r in rows if r["kind"] == kind)
        if count:
            lines.append(
                f'<div class="mini"><span>{label}</span><b>{count}</b>'
                f'<span class="bar"><span style="width:{count / peak * 100:.0f}%"></span></span></div>'
            )
    problems = sum(1 for r in rows if r["problem"])
    if problems:
        lines.append(f'<div class="mini bad"><span>Blocked or failed</span><b>{problems}</b></div>')
    return "".join(lines)


def _score_panel() -> str:
    url = os.environ.get(REPORT_URL_ENV, "").strip()
    link = (
        f'<a href="{_esc(url)}" rel="noopener">Read the plain-language report</a>'
        if url.startswith(("https://", "http://"))
        else f'Plain-language report: <code>{REPORT_FILE}</code> in the repository'
    )
    return f"""<section class="card" aria-labelledby="scores-h">
      <h3 id="scores-h">How well does the gate score?</h3>
      <p class="muted">Public tau2 retail benchmark, 40 tasks, 4 tries each, same free model.</p>
      <table class="scores"><thead><tr><th scope="col">Solved</th><th scope="col">Gated</th><th scope="col">Stock</th></tr></thead>
      <tbody><tr><th scope="row">on one try</th><td>60.0%</td><td>65.6%</td></tr>
      <tr><th scope="row">4 times in 4</th><td>27.5%</td><td>37.5%</td></tr></tbody></table>
      <p class="muted">The gate costs some accuracy. None of its 197 order changes skipped the customer's yes or the supervisor's approval.</p>
      <p class="link">{link}</p></section>"""


def _audit_table(audits: list[dict[str, Any]]) -> str:
    rows = "".join(
        f'<tr><td>{_esc(_plain(EVENT_NAMES, a["event_type"]))}</td><td>{_esc(_plain(ROLE_NAMES, a["actor_role"]))}</td>'
        f'<td>{_esc(_plain_reason(a["reason"] or ""))}</td>'
        f'<td><time datetime="{_esc(a["created_at"])}" data-local>{_esc(a["created_at"][:19].replace("T", " "))} UTC</time></td></tr>'
        for a in audits
    ) or '<tr><td colspan="4" class="muted">Nothing recorded yet.</td></tr>'
    return (
        '<table class="audit"><thead><tr><th scope="col">Event</th><th scope="col">By</th><th scope="col">Why</th>'
        f'<th scope="col">When</th></tr></thead><tbody>{rows}</tbody></table>'
    )


def _current_attr(on: bool) -> str:
    return ' aria-current="page"' if on else ""


def _top_bar(
    cases: list[dict[str, Any]],
    selected: dict[str, Any] | None,
    session_role: str | None,
    public_demo: bool,
    case_q: str,
    live: dict[str, Any] | None = None,
) -> str:
    switcher = ""
    if len(cases) > 1:
        current = selected["case"]["case_id"] if selected else None
        links = "".join(
            f'<a href="/?case_id={_esc(c["case_id"])}"{_current_attr(c["case_id"] == current)}>'
            f'{_esc(c["case_id"])} <small>{_esc(_plain(CASE_STATUS, c["status"]))}</small></a>'
            for c in cases
        )
        switcher = f'<nav class="cases" aria-label="Cases">{links}</nav>'
    if public_demo:
        pill = (
            "Story replays a saved live run" if live and live["story_source"][0] == "live" else "Scripted no-key replay · no model"
        )
        role = f'<span class="pill">Role: <strong>{_esc(_plain(ROLE_NAMES, session_role or "") ) if session_role else "none yet"}</strong></span>'
        session = (
            '<noscript><div class="roles">'
            + "".join(
                f'<form method="post" action="/demo/role"><input type="hidden" name="role" value="{v}">'
                f'<button type="submit" class="ghost">{label}</button></form>'
                for v, label in (("customer", "Act as customer"), ("supervisor", "Act as supervisor"), ("fault", "Act as demo fault"))
            )
            + "</div></noscript>"
        )
        reset = '<form method="post" action="/demo/reset"><button type="submit" class="ghost">Reset demo</button></form>'
    else:
        pill = "Local replay · scripted agent"
        role = f'<span class="pill">Role: <strong>{_esc(_plain(ROLE_NAMES, session_role or "")) if session_role else "none (read-only view)"}</strong></span>'
        session = (
            '<details class="session"><summary>Set role</summary>'
            '<form method="post" action="/ui/session">'
            f'<input type="hidden" name="case_id" value="{case_q}">'
            '<label>Capability token <input type="password" name="cap_token" autocomplete="off" required></label>'
            '<button type="submit" class="ghost">Set role</button></form></details>'
        )
        reset = ""
    live_buttons = (
        '<button type="button" aria-pressed="false" aria-controls="latest" data-mode="latest" disabled>Latest run</button>'
        '<button type="button" aria-pressed="false" aria-controls="live" data-mode="live" disabled>Live</button>'
        if live
        else '<button type="button" aria-pressed="false" disabled title="This server has no live model set up">Live</button>'
    )
    return f"""<header class="top">
    <div class="logo"><span class="mark" aria-hidden="true">X</span>Exchange Replay</div>
    <div class="seg" role="group" aria-label="Run mode">
      <button type="button" aria-pressed="true" data-mode="replay">Replay</button>
      {live_buttons}
    </div>
    {switcher}
    <span class="sp"></span>
    <span class="pill"><span class="dot" aria-hidden="true"></span><span data-pill>{pill}</span></span>
    {role}{session}{reset}
    <button type="button" class="ghost" data-theme-toggle aria-label="Switch between dark and light theme">Theme</button>
  </header>"""


def _live_panel(live: dict[str, Any]) -> str:
    """The Live and Latest run stages: the mode buttons swap them in for the story, and the page script fills them."""
    if live["paused"]:
        gate = ('<p class="note warn">NVIDIA\'s free daily limit is reached, so live runs are paused until tomorrow. '
                'The scripted replay still works.</p>')
    elif live["can_start"]:
        left = live["runs_left_today"]
        gate = (
            '<div class="act"><button type="button" class="primary" data-live-start>Run case 0 live</button>'
            f'<small class="hint">{left} live run{"" if left == 1 else "s"} left today. One at a time, about a minute.</small></div>'
        )
    elif live["access"] == "presenter":
        gate = (
            '<p class="lede">Only the presenter starts live runs. You can watch one in progress here, and the Latest run '
            'button shows the last finished one.</p>'
            '<form class="signin" data-live-login><label>Presenter passcode '
            '<input type="password" name="passcode" autocomplete="off" required></label>'
            '<button type="submit" class="ghost">Sign in</button></form>'
        )
    else:
        gate = '<p class="lede">Live runs are not open on this server.</p>'
    saved = (
        "Each finished run is saved. A new story plays the latest one that proposes the same exchange as the story, "
        "and the Latest run button shows the newest run whatever it chose."
        if live["story_plays_live"]
        else "Each finished run is saved on this server, and the Latest run button shows it."
    )
    active = f' data-active-run="{_esc(live["active_run_id"])}"' if live.get("active_run_id") else ""
    return f"""<section class="card live" id="live" aria-labelledby="live-h" hidden data-live{active} data-can-fallback="{1 if live['story_plays_live'] else 0}">
      <h3 id="live-h">Live run · case 0</h3>
      <p class="muted">A real model, <code>{_esc(live['model'])}</code> on NVIDIA's free API, reads the shop and proposes the exchange.
      It has the same five read-only tools as the story and cannot approve or commit anything. {saved}</p>
      {gate}
      <p class="meter" data-live-meter hidden>Reads used <b data-reads>0</b> of 12 · model calls in the last minute <b data-minute>0</b> of 30</p>
      <ol class="live-steps" aria-live="polite" aria-label="Live steps"></ol>
      <div class="error" role="alert" data-live-error hidden><span data-live-error-text></span>
        <button type="button" class="ghost" data-use-replay hidden>Use the scripted replay</button>
        <button type="button" class="ghost" data-use-replay-reset hidden>Reset my story and play the scripted replay</button>
        <p class="hint" data-use-replay-note hidden></p></div></section>
    <section class="card live" id="latest" aria-labelledby="latest-h" hidden data-latest data-story-live="{1 if live['story_plays_live'] else 0}">
      <h3 id="latest-h">Latest live run · read only</h3>
      <p class="muted" data-latest-summary>Loading the latest saved run.</p>
      <ul class="live-steps" aria-label="What the latest live run proposed" data-latest-terms hidden></ul>
      <ol class="live-steps" aria-label="Steps of the latest live run" data-latest-steps></ol></section>"""


def render_queue_page(
    cases: list[dict[str, Any]],
    selected: dict[str, Any] | None = None,
    *,
    session_role: str | None = None,
    session_customer_id: str | None = None,
    read_only: bool = False,
    public_demo: bool = False,
    spans: list[dict[str, Any]] | None = None,
    live: dict[str, Any] | None = None,
) -> str:
    """Render the guided page without embedding any capability tokens in HTML."""
    spans = spans or []
    case_q = _esc(selected["case"]["case_id"]) if selected else "case_0"
    top = _top_bar(cases, selected, session_role, public_demo, case_q, live)
    ro = (
        '<div class="banner" role="note">READ-ONLY ROLLBACK ACTIVE: writes and approvals are disabled; read tools remain available.</div>'
        if read_only
        else ""
    )
    if selected is None:
        main = '<main><section class="stage"><h2>No case selected</h2><p class="lede">Pick a case from the switcher, or start the app with a seeded case.</p></section></main>'
    else:
        case, order, customer = selected["case"], selected["order"], selected["customer"]
        _, _, stage = _stage(
            selected, spans, session_role=session_role, session_customer_id=session_customer_id,
            read_only=read_only, public_demo=public_demo,
        )
        step = _step_of(selected)[0]
        trace_url = f"/api/cases/{_esc(case['case_id'])}/trace"
        main = f"""<main>
    <section class="hero">
      <h1>The agent proposes. People approve. <em>The server refuses anything stale.</em></h1>
      <p class="muted">Retail {_esc(case['case_id'].replace('_', ' '))} · order {_esc(order['order_id'])} · {_esc(customer['name'])} exchanges a keyboard and a thermostat.
      Case status: {_esc(_plain(CASE_STATUS, case['status']))}.</p>
    </section>
    {_live_panel(live) if live else ""}
    <div data-story>
    {_tiles(selected, spans)}
    <div class="grid">
      {_rail(step, selected)}
      {stage}
      <aside class="side">
        <section class="card" aria-labelledby="trace-h"><h3 id="trace-h">Under the hood</h3>{_trace_summary(spans)}
          <p class="link"><a href="#drawer" data-open-drawer>Open trace and audit history</a></p></section>
        {_score_panel()}
      </aside>
    </div>
    <details class="drawer" id="drawer">
      <summary>Trace timeline, audit history and trace JSON</summary>
      {render_timeline(spans)}
      <section class="audit-section"><h3>Audit history</h3>{_audit_table(selected['audit_events'])}</section>
      <p class="link"><a href="{trace_url}" target="_blank" rel="noopener">Open the redacted trace JSON</a></p>
    </details>
    </div>
  </main>"""
    return f"""<!doctype html>
<html lang="en" data-theme="dark" data-accent="blue">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark light">
  <title>Exchange Replay · a stale approval, step by step</title>
  <link rel="icon" href="data:,">
  <link rel="stylesheet" href="/static/app.css">
  <script type="module" src="/static/app.js"></script>
</head>
<body>
  <a class="skip" href="#stage-title">Skip to the current step</a>
  {top}
  {ro}
  {main}
</body>
</html>"""
