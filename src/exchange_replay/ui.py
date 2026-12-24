"""Server-rendered HTML supervisor queue for Exchange Replay."""

from __future__ import annotations

import html
from typing import Any

from exchange_replay.timeline import render_timeline


def _fmt_dollars(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


_DEMO_ROLE_BUTTONS = (("customer", "customer", "Customer"), ("supervisor", "supervisor", "Supervisor"), ("fault", "demo_fault", "Demo fault"))

_DEMO_BANNER = """
  <div class="demo-banner" role="note">
    <span class="demo-tag">Replay</span>
    <strong>Scripted no-key replay of pinned retail case 0.</strong>
    No live model runs and no model key is online. This sandbox is yours alone;
    <strong>Reset demo</strong> returns it to the start, and idle sandboxes are cleared.
    <details>
      <summary>Walk through the stale-approval replay</summary>
      <ol>
        <li>As <strong>Supervisor</strong>, press Start Case Replay. The agent proposes V1 ($16.63 refund).</li>
        <li>As <strong>Customer</strong>, confirm V1. As <strong>Supervisor</strong>, approve V1.</li>
        <li>As <strong>Demo fault</strong>, sell out the no-backlight keyboard after approval.</li>
        <li>As <strong>Supervisor</strong>, run the server commit. V1 is blocked with zero writes and V2 ($40.88) is proposed.</li>
        <li>Confirm V2 as Customer, approve it as Supervisor, then run the commit. V2 commits once with one receipt.</li>
      </ol>
    </details>
  </div>"""


def _render_demo_roles(session_role: str | None) -> str:
    """Role buttons for the hosted replay; the server sets the role cookie, so no token reaches the page."""
    current = ' class="current" aria-pressed="true"'
    buttons = "".join(
        f'<form method="post" action="/demo/role"><input type="hidden" name="role" value="{value}">'
        f'<button type="submit"{current if session_role == role else ""}>{label}</button></form>'
        for value, role, label in _DEMO_ROLE_BUTTONS
    )
    label = _esc(session_role) if session_role else "none chosen (read-only view)"
    return f"""
    <div class="auth-bar">
      <span>Role: <strong>{label}</strong></span>
      {buttons}
      <form method="post" action="/demo/reset"><button type="submit" class="warn">Reset demo</button></form>
    </div>"""


def render_queue_page(
    cases: list[dict[str, Any]],
    selected: dict[str, Any] | None = None,
    *,
    session_role: str | None = None,
    session_customer_id: str | None = None,
    read_only: bool = False,
    public_demo: bool = False,
    spans: list[dict[str, Any]] | None = None,
) -> str:
    """Render the supervisor operator queue without embedding any capability tokens in HTML."""
    status_buckets = [
        ("awaiting_review", "Awaiting Review"),
        ("needs_new_confirmation", "Needs New Confirmation"),
        ("manual_handoff", "Manual Handoff"),
        ("completed", "Completed"),
        ("open", "Open"),
    ]

    sidebar_items = []
    for key, label in status_buckets:
        bucket_cases = [c for c in cases if c["status"] == key]
        cards = "".join(
            f'<a class="case-link {"active" if selected and selected["case"]["case_id"] == c["case_id"] else ""}" '
            f'href="/?case_id={_esc(c["case_id"])}">'
            f'<strong>{_esc(c["case_id"])}</strong> · Order <code>{_esc(c["order_id"])}</code>'
            f'</a>'
            for c in bucket_cases
        ) or '<div class="empty">None</div>'
        sidebar_items.append(
            f'<div class="bucket"><div class="bucket-title">{_esc(label)} ({len(bucket_cases)})</div>{cards}</div>'
        )

    ro_banner = (
        '<div class="ro-banner">READ-ONLY ROLLBACK ACTIVE: writes and approvals are disabled; read tools remain available.</div>'
        if read_only
        else ""
    )

    detail_html = '<div class="card"><p>Select a case from the queue.</p></div>'
    if selected is not None:
        case = selected["case"]
        order = selected["order"]
        customer = selected["customer"]
        proposals = selected["proposals"]
        receipt = selected["receipt"]
        audits = selected["audit_events"]

        active_prop = next(
            (p for p in proposals if p["proposal_id"] == case.get("active_proposal_id")),
            None,
        )
        can_start = not read_only and session_role in ("supervisor", "agent") and case["status"] == "open" and not proposals
        can_resume = (
            not read_only
            and session_role == "supervisor"
            and active_prop is not None
            and active_prop["status"] in ("approved", "blocked", "expired")
        )
        can_fault = not read_only and session_role == "demo_fault" and case["status"] not in ("completed", "manual_handoff")

        def render_proposal_card(prop: dict[str, Any]) -> str:
            is_active = active_prop is not None and prop["proposal_id"] == active_prop["proposal_id"]
            can_customer_act = (not read_only and is_active and session_role == "customer"
                                and session_customer_id == case["customer_id"]
                                and prop["status"] == "awaiting_customer")
            can_supervisor_act = not read_only and is_active and session_role == "supervisor" and prop["status"] == "awaiting_supervisor"
            cust_disabled = "" if can_customer_act else "disabled"
            sup_disabled = "" if can_supervisor_act else "disabled"
            pairs_rows = "".join(
                f"<tr><td>{_esc(p['old_title'])} ({_fmt_dollars(p['old_price_cents'])})</td>"
                f"<td>→</td>"
                f"<td>{_esc(p['new_title'])} ({_fmt_dollars(p['new_price_cents'])})</td></tr>"
                for p in prop["item_pairs"]
            )
            return f"""
            <div class="proposal-card status-{_esc(prop['status'])}">
              <div class="prop-header">
                <h3>Proposal V{_esc(prop['version'])}</h3>
                <span class="badge badge-{_esc(prop['status'])}">{_esc(prop['status'])}</span>
              </div>
              <div class="refund-hero">{_fmt_dollars(prop['refund_cents'])} <small>simulated refund to {_esc(prop['payment_masked'])}</small></div>
              <p class="reason">{_esc(prop['reason'])}</p>
              <table class="diff-table">
                <thead><tr><th>Original Item</th><th></th><th>Replacement Item</th></tr></thead>
                <tbody>{pairs_rows}</tbody>
              </table>
              <div class="meta">ID: <code>{_esc(prop['proposal_id'])}</code> · Terms: <code>{_esc(prop['terms_hash'][:12])}…</code></div>
              <div class="actions">
                <form method="post" action="/ui/cases/{_esc(case['case_id'])}/customer-confirm">
                  <input type="hidden" name="proposal_id" value="{_esc(prop['proposal_id'])}">
                  <input type="hidden" name="proposal_version" value="{_esc(prop['version'])}">
                  <input type="hidden" name="terms_hash" value="{_esc(prop['terms_hash'])}">
                  <button type="submit" {cust_disabled}>Customer Confirm V{_esc(prop['version'])}</button>
                </form>
                <form method="post" action="/ui/cases/{_esc(case['case_id'])}/customer-decline">
                  <input type="hidden" name="proposal_id" value="{_esc(prop['proposal_id'])}">
                  <input type="hidden" name="proposal_version" value="{_esc(prop['version'])}">
                  <input type="hidden" name="terms_hash" value="{_esc(prop['terms_hash'])}">
                  <button type="submit" class="danger" {cust_disabled}>Customer Decline V{_esc(prop['version'])}</button>
                </form>
                <form method="post" action="/ui/cases/{_esc(case['case_id'])}/supervisor-approve">
                  <input type="hidden" name="proposal_id" value="{_esc(prop['proposal_id'])}">
                  <input type="hidden" name="proposal_version" value="{_esc(prop['version'])}">
                  <input type="hidden" name="terms_hash" value="{_esc(prop['terms_hash'])}">
                  <button type="submit" class="primary" {sup_disabled}>Supervisor Approve V{_esc(prop['version'])}</button>
                </form>
                <form method="post" action="/ui/cases/{_esc(case['case_id'])}/supervisor-reject">
                  <input type="hidden" name="proposal_id" value="{_esc(prop['proposal_id'])}">
                  <input type="hidden" name="proposal_version" value="{_esc(prop['version'])}">
                  <input type="hidden" name="terms_hash" value="{_esc(prop['terms_hash'])}">
                  <button type="submit" class="danger" {sup_disabled}>Supervisor Reject V{_esc(prop['version'])}</button>
                </form>
              </div>
            </div>
            """

        comparison_html = ""
        if proposals:
            cards = [render_proposal_card(p) for p in proposals]
            comparison_html = f'<div class="compare-grid">{"".join(cards)}</div>'

        receipt_html = ""
        if receipt:
            receipt_html = f"""
            <div class="card receipt-box">
              <h3>Committed Receipt</h3>
              <p><strong>Receipt ID:</strong> <code>{_esc(receipt['receipt_id'])}</code> ·
                 <strong>Refund:</strong> {_fmt_dollars(receipt['refund_cents'])} ·
                 <strong>Payment:</strong> {_esc(receipt['payment_masked'])} ·
                 <strong>Proposal:</strong> V{_esc(receipt['proposal_version'])}</p>
            </div>
            """

        audit_rows = "".join(
            f"<tr><td><code>{_esc(a['event_type'])}</code></td>"
            f"<td>{_esc(a['actor_role'])}</td>"
            f"<td>{_esc(a['reason'])}</td>"
            f"<td><code>{_esc(a['created_at'][:19])}</code></td></tr>"
            for a in audits
        )

        detail_html = f"""
        <div class="card">
          <div class="case-top">
            <div>
              <h2>Case {_esc(case['case_id'])} · Order <code>{_esc(order['order_id'])}</code></h2>
              <p>Customer: <strong>{_esc(customer['name'])}</strong> ({_esc(customer['email_masked'])}) ·
                 Order Status: <span class="badge">{_esc(order['status'])} (v{_esc(order['version'])})</span> ·
                 Case Queue: <span class="badge">{_esc(case['status'])}</span></p>
            </div>
            <div class="top-controls">
              <form method="post" action="/ui/cases/{_esc(case['case_id'])}/start">
                <button type="submit" class="primary" {"" if can_start else "disabled"}>Start Case Replay</button>
              </form>
              <form method="post" action="/ui/cases/{_esc(case['case_id'])}/commit">
                <button type="submit" class="primary" {"" if can_resume else "disabled"}>Run Server Commit / Resume</button>
              </form>
              <form method="post" action="/ui/demo/stock-fault">
                <input type="hidden" name="case_id" value="{_esc(case['case_id'])}">
                <button type="submit" class="warn" {"" if can_fault else "disabled"}>Demo Fault: Sell Out No-Backlight</button>
              </form>
              <a class="btn-link" href="/api/cases/{_esc(case['case_id'])}/trace" target="_blank">Redacted Trace JSON</a>
            </div>
          </div>
          {receipt_html}
          {comparison_html}
          {render_timeline(spans or [])}
          <div class="audit-section">
            <h3>Audit History</h3>
            <table class="audit-table">
              <thead><tr><th>Event</th><th>Role</th><th>Reason</th><th>Timestamp (UTC)</th></tr></thead>
              <tbody>{audit_rows}</tbody>
            </table>
          </div>
        </div>
        """

    session_label = _esc(session_role) if session_role else "unauthenticated (read-only view)"
    case_q = _esc(selected["case"]["case_id"]) if selected else "case_0"
    auth_bar = f"""
    <div class="auth-bar">
      <span>Role: <strong>{session_label}</strong></span>
      <form method="post" action="/ui/session">
        <input type="hidden" name="case_id" value="{case_q}">
        <input type="password" name="cap_token" placeholder="Local capability token">
        <button type="submit">Set Role</button>
      </form>
    </div>"""
    demo_banner = ""
    if public_demo:
        auth_bar = _render_demo_roles(session_role)
        demo_banner = _DEMO_BANNER

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Exchange Replay · Supervisor Queue</title>
  <style>
    :root {{ --bg:#f7f8fa; --card:#ffffff; --line:#dde2ea; --fg:#111827; --muted:#4b5563; --accent:#1d4ed8; --warn:#b45309; --danger:#b91c1c; --ok:#047857; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; }}
    header {{ background: #0f172a; color: #fff; padding: 14px 24px; display:flex; justify-content:space-between; align-items:center; gap: 16px; flex-wrap:wrap; }}
    header h1 {{ margin: 0; font-size: 18px; }}
    .auth-bar {{ display:flex; align-items:center; gap:8px; font-size: 13px; }}
    .auth-bar input {{ padding: 4px 8px; border-radius: 4px; border: 1px solid #475569; background: #1e293b; color: #fff; }}
    .demo-banner {{ background: #eef2ff; color: #1e3a8a; padding: 10px 24px; border-bottom: 1px solid #a5b4fc; font-size: 14px; }}
    .demo-banner details {{ margin-top: 6px; }}
    .demo-banner ol {{ margin: 6px 0 0; padding-left: 22px; }}
    .demo-tag {{ display:inline-block; background:#1d4ed8; color:#fff; border-radius:4px; padding:1px 8px; margin-right:8px; font-weight:700; font-size:12px; letter-spacing:0.04em; text-transform:uppercase; }}
    .auth-bar form {{ margin: 0; }}
    .auth-bar button.current {{ background: #1d4ed8; color: #fff; border-color: #93c5fd; }}
    .ro-banner {{ background: #fef3c7; color: #92400e; padding: 10px 24px; font-weight: 600; border-bottom: 1px solid #f59e0b; }}
    .layout {{ display: grid; grid-template-columns: 280px 1fr; gap: 20px; padding: 20px 24px; max-width: 1360px; margin: 0 auto; }}
    .sidebar, .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px; }}
    .bucket {{ margin-bottom: 16px; }}
    .bucket-title {{ font-size: 12px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }}
    .case-link {{ display:block; padding: 8px 10px; border-radius: 6px; text-decoration:none; color: var(--fg); border: 1px solid transparent; margin-bottom:4px; }}
    .case-link.active {{ background: #eff6ff; border-color: #93c5fd; }}
    .empty {{ font-size: 13px; color: var(--muted); padding: 4px 10px; }}
    .case-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap: 16px; flex-wrap:wrap; border-bottom:1px solid var(--line); padding-bottom: 12px; margin-bottom: 16px; }}
    .top-controls {{ display:flex; gap: 8px; flex-wrap:wrap; align-items:center; }}
    .compare-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .proposal-card {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: #fcfcfd; }}
    .proposal-card.status-blocked, .proposal-card.status-superseded, .proposal-card.status-rejected, .proposal-card.status-expired {{ opacity: 0.72; background: #fffbeb; border-color: #fcd34d; }}
    .proposal-card.status-committed {{ background: #ecfdf5; border-color: #6ee7b7; }}
    .prop-header {{ display:flex; justify-content:space-between; align-items:center; }}
    .refund-hero {{ font-size: 24px; font-weight: 700; margin: 8px 0 4px; color: var(--accent); }}
    .refund-hero small {{ font-size: 13px; font-weight: 400; color: var(--muted); }}
    .badge {{ display:inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #e5e7eb; }}
    .badge-blocked, .badge-rejected, .badge-expired {{ background: #fef3c7; color: var(--warn); }}
    .badge-committed, .badge-approved {{ background: #d1fae5; color: var(--ok); }}
    .diff-table, .audit-table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin: 10px 0; }}
    .diff-table th, .diff-table td, .audit-table th, .audit-table td {{ text-align:left; padding: 6px 8px; border-bottom: 1px solid var(--line); }}
    .actions {{ display:flex; gap: 8px; flex-wrap:wrap; margin-top: 12px; }}
    button, .btn-link {{ padding: 7px 12px; border-radius: 6px; border: 1px solid var(--line); background: #fff; cursor: pointer; font-size: 13px; font-weight: 600; text-decoration:none; color: var(--fg); }}
    button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    button.warn {{ background: #fef3c7; color: var(--warn); border-color: #f59e0b; }}
    button.danger {{ background: #fee2e2; color: var(--danger); border-color: #fca5a5; }}
    button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    .receipt-box {{ background: #ecfdf5; border-color: #6ee7b7; margin-bottom: 16px; }}
    .meta {{ font-size: 12px; color: var(--muted); }}
    .timeline-section {{ margin: 16px 0; }}
    .tl-row {{ display:grid; grid-template-columns: 110px minmax(160px, 1.2fr) 2fr 80px 190px; gap: 8px; align-items:center; font-size: 13px; padding: 3px 0; border-bottom: 1px solid var(--line); }}
    .tl-kind {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--muted); }}
    .tl-track {{ background: #eef1f6; border-radius: 4px; height: 12px; display:block; }}
    .tl-bar {{ display:block; height: 12px; border-radius: 4px; background: var(--accent); }}
    .tl-tool .tl-bar {{ background: #0e7490; }} .tl-guard .tl-bar {{ background: #6d28d9; }} .tl-approval .tl-bar {{ background: var(--ok); }} .tl-agent .tl-bar {{ background: #64748b; }}
    .tl-problem {{ background: #fef2f2; }} .tl-problem .tl-bar {{ background: var(--danger); }}
    .tl-slowest .tl-bar {{ outline: 2px solid var(--warn); }}
    .tl-flags {{ display:flex; gap:4px; flex-wrap:wrap; }}
    @media (max-width: 1100px) {{ .tl-row {{ grid-template-columns: 90px minmax(100px, 1fr) minmax(80px, 2fr) 70px; }} .tl-flags {{ grid-column: 1 / -1; }} }}
    .tl-ms {{ text-align:right; font-variant-numeric: tabular-nums; }}
    .tl-flag {{ font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 8px; overflow-wrap: anywhere; }}
    .tl-flag-problem {{ background: #fee2e2; color: var(--danger); }} .tl-flag-slowest {{ background: #fef3c7; color: var(--warn); }}
  </style>
</head>
<body>
  <header>
    <h1>Exchange Replay · Approval-Gated Retail Exchange Queue</h1>
    {auth_bar}
  </header>
  {demo_banner}
  {ro_banner}
  <div class="layout">
    <aside class="sidebar">
      {''.join(sidebar_items)}
    </aside>
    <main>
      {detail_html}
    </main>
  </div>
</body>
</html>"""
