"""FastAPI application for Exchange Replay supervisor queue, API, and demo replay."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, DomainGuardError, Role
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, seed_case0
from exchange_replay.tracing import TraceManager
from exchange_replay.ui import render_queue_page


class DecisionRequest(BaseModel):
    proposal_id: str
    proposal_version: int
    terms_hash: str
    actor_id: str = "local_actor"
    reason: str = ""


class CommitRequest(BaseModel):
    proposal_id: str
    proposal_version: int
    terms_hash: str
    idempotency_key: str


class StockFaultRequest(BaseModel):
    variant_id: str = "var_kbd_no_backlight"
    available: bool = False
    case_id: str | None = CASE0_ID


def create_app(
    db_path: str | Path | None = None,
    checkpoint_db_path: str | Path | None = None,
    seed_demo: bool = True,
    read_only: bool | None = None,
    capability_tokens: dict[Role, str] | None = None,
) -> FastAPI:
    """Create a FastAPI app backed by SQLite store, LangGraph checkpoint runner, and OTEL tracing."""
    data_dir = Path(os.environ.get("EXCHANGE_REPLAY_DATA_DIR", ".local_data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_db = Path(db_path) if db_path else data_dir / "exchange.db"
    resolved_ckpt = Path(checkpoint_db_path) if checkpoint_db_path else data_dir / "checkpoints.db"
    resolved_read_only = (
        read_only if read_only is not None else os.environ.get("EXCHANGE_REPLAY_READ_ONLY", "0") == "1"
    )

    tokens: dict[Role, str] = capability_tokens or {
        Role.CUSTOMER: os.environ.get("EXCHANGE_REPLAY_CUSTOMER_TOKEN", "cap_customer_local"),
        Role.SUPERVISOR: os.environ.get("EXCHANGE_REPLAY_SUPERVISOR_TOKEN", "cap_supervisor_local"),
        Role.DEMO_FAULT: os.environ.get("EXCHANGE_REPLAY_FAULT_TOKEN", "cap_demo_fault_local"),
        Role.AGENT: os.environ.get("EXCHANGE_REPLAY_AGENT_TOKEN", "cap_agent_local"),
    }
    token_to_role = {tok: role for role, tok in tokens.items()}

    store = ExchangeStore(resolved_db, read_only=resolved_read_only)
    if seed_demo and not resolved_read_only:
        seed_case0(store)
    tracer = TraceManager(store=store)
    runner = ExchangeWorkflowRunner(store=store, checkpoint_db_path=str(resolved_ckpt), tracer=tracer)
    faults = DemoFaultAdapter(store)

    app = FastAPI(title="Exchange Replay", version="0.1.0")
    app.state.store = store
    app.state.runner = runner
    app.state.tracer = tracer
    app.state.faults = faults
    app.state.tokens = tokens

    def _require_capability(token: str | None, allowed_roles: set[Role] | None = None) -> Role:
        if not token or token not in token_to_role:
            raise HTTPException(
                status_code=401,
                detail={"code": "missing_or_invalid_capability", "message": "Valid X-Capability-Token is required"},
            )
        role = token_to_role[token]
        if allowed_roles is not None and role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail={"code": "forbidden_role", "message": f"Role {role} is not permitted for this action"},
            )
        return role

    def _enforce_customer_ownership(case_id: str, role: Role, actor_id: str) -> None:
        if role == Role.CUSTOMER:
            bundle = store.get_case_bundle(case_id)
            if bundle["case"]["customer_id"] != actor_id:
                raise HTTPException(
                    status_code=403,
                    detail={"code": "customer_ownership_mismatch", "message": "Customer does not own this case"},
                )

    def _handle_domain_error(exc: DomainGuardError) -> HTTPException:
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "read_only": store.read_only}

    @app.get("/", response_class=HTMLResponse)
    def queue_home(case_id: str | None = Query(default=CASE0_ID)) -> str:
        cases = store.list_cases()
        selected = None
        if case_id:
            try:
                selected = store.get_case_bundle(case_id)
            except DomainGuardError:
                selected = None
        ui_tokens = {
            "customer": tokens[Role.CUSTOMER],
            "supervisor": tokens[Role.SUPERVISOR],
            "demo_fault": tokens[Role.DEMO_FAULT],
        }
        return render_queue_page(cases, selected, ui_tokens=ui_tokens, read_only=store.read_only)

    @app.get("/api/cases")
    def list_cases() -> list[dict[str, Any]]:
        return store.list_cases()

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str) -> dict[str, Any]:
        try:
            return store.get_case_bundle(case_id)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    @app.post("/api/cases/{case_id}/start")
    def start_case(
        case_id: str,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_capability(x_capability_token, {Role.SUPERVISOR, Role.AGENT})
        try:
            bundle = store.get_case_bundle(case_id)
            result = runner.start_case(
                case_id=case_id,
                customer_id=bundle["case"]["customer_id"],
                order_id=bundle["case"]["order_id"],
            )
            return {"case_id": case_id, "graph_state": {k: v for k, v in result.items() if k != "__interrupt__"}}
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    def _record_decision_route(
        case_id: str,
        body: DecisionRequest,
        decision: DecisionKind,
        x_capability_token: str | None,
    ) -> dict[str, Any]:
        role = _require_capability(x_capability_token)
        _enforce_customer_ownership(case_id, role, body.actor_id)
        try:
            with tracer.tracer.start_as_current_span(f"api.{decision}") as span:
                span.set_attribute("case_id", case_id)
                span.set_attribute("actor_role", str(role))
                span.set_attribute("proposal_id", body.proposal_id)
                return store.record_decision(
                    case_id=case_id,
                    proposal_id=body.proposal_id,
                    proposal_version=body.proposal_version,
                    terms_hash=body.terms_hash,
                    actor_role=role,
                    actor_id=body.actor_id,
                    decision=decision,
                    reason=body.reason,
                )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    @app.post("/api/cases/{case_id}/customer-confirm")
    def customer_confirm(
        case_id: str,
        body: DecisionRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return _record_decision_route(case_id, body, DecisionKind.CUSTOMER_CONFIRM, x_capability_token)

    @app.post("/api/cases/{case_id}/customer-decline")
    def customer_decline(
        case_id: str,
        body: DecisionRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return _record_decision_route(case_id, body, DecisionKind.CUSTOMER_DECLINE, x_capability_token)

    @app.post("/api/cases/{case_id}/supervisor-approve")
    def supervisor_approve(
        case_id: str,
        body: DecisionRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return _record_decision_route(case_id, body, DecisionKind.SUPERVISOR_APPROVE, x_capability_token)

    @app.post("/api/cases/{case_id}/supervisor-reject")
    def supervisor_reject(
        case_id: str,
        body: DecisionRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return _record_decision_route(case_id, body, DecisionKind.SUPERVISOR_REJECT, x_capability_token)

    @app.post("/api/cases/{case_id}/resume")
    def resume_case(
        case_id: str,
        simulate_post_commit_crash: bool = False,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_capability(x_capability_token, {Role.SUPERVISOR, Role.DEMO_FAULT})
        if simulate_post_commit_crash and role != Role.DEMO_FAULT:
            raise HTTPException(
                status_code=403,
                detail={"code": "forbidden_crash_injection", "message": "Crash injection requires demo_fault capability"},
            )
        try:
            result = runner.resume_case(case_id=case_id, simulate_post_commit_crash=simulate_post_commit_crash)
            return {"case_id": case_id, "outcome": result.get("outcome"), "receipt_id": result.get("receipt_id")}
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    @app.post("/api/cases/{case_id}/commit")
    def commit_case(
        case_id: str,
        body: CommitRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> JSONResponse:
        role = _require_capability(x_capability_token, {Role.SUPERVISOR})
        try:
            with tracer.tracer.start_as_current_span("api.commit_exchange") as span:
                span.set_attribute("case_id", case_id)
                span.set_attribute("proposal_id", body.proposal_id)
                span.set_attribute("proposal_version", body.proposal_version)
                res = store.commit_exchange(
                    case_id=case_id,
                    proposal_id=body.proposal_id,
                    proposal_version=body.proposal_version,
                    terms_hash=body.terms_hash,
                    actor_role=role,
                    idempotency_key=body.idempotency_key,
                )
                span.set_attribute("commit.committed", res.committed)
                span.set_attribute("commit.idempotent_replay", res.idempotent_replay)
                if res.receipt:
                    span.set_attribute("receipt_id", res.receipt.receipt_id)
                if res.blocked_reason:
                    span.set_attribute("commit.blocked_reason", res.blocked_reason)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

        if not res.committed:
            return JSONResponse(
                status_code=409,
                content={
                    "committed": False,
                    "blocked_reason": res.blocked_reason,
                    "order_status": res.order_status,
                    "details": res.details,
                },
            )
        return JSONResponse(
            status_code=200,
            content={
                "committed": True,
                "idempotent_replay": res.idempotent_replay,
                "receipt": res.receipt.__dict__ if res.receipt else None,
                "order_status": res.order_status,
            },
        )

    @app.post("/api/demo/stock-fault")
    def trigger_stock_fault(
        body: StockFaultRequest,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_capability(x_capability_token, {Role.DEMO_FAULT})
        try:
            return faults.set_variant_availability(
                variant_id=body.variant_id,
                available=body.available,
                actor_role=role,
                case_id=body.case_id,
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    @app.get("/api/cases/{case_id}/trace")
    def get_trace(case_id: str) -> JSONResponse:
        return JSONResponse(content=json.loads(tracer.export_case_json(case_id)))

    # Scoped HTML form handlers (verify capability token on every form submission)
    @app.post("/ui/cases/{case_id}/start")
    def ui_start(case_id: str, cap_token: str = Form(...)) -> RedirectResponse:
        _require_capability(cap_token, {Role.SUPERVISOR, Role.AGENT})
        try:
            bundle = store.get_case_bundle(case_id)
            runner.start_case(
                case_id=case_id,
                customer_id=bundle["case"]["customer_id"],
                order_id=bundle["case"]["order_id"],
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/customer-confirm")
    def ui_customer_confirm(
        case_id: str,
        cap_token: str = Form(...),
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        role = _require_capability(cap_token, {Role.CUSTOMER})
        try:
            bundle = store.get_case_bundle(case_id)
            store.record_decision(
                case_id=case_id,
                proposal_id=proposal_id,
                proposal_version=proposal_version,
                terms_hash=terms_hash,
                actor_role=role,
                actor_id=bundle["case"]["customer_id"],
                decision=DecisionKind.CUSTOMER_CONFIRM,
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/customer-decline")
    def ui_customer_decline(
        case_id: str,
        cap_token: str = Form(...),
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        role = _require_capability(cap_token, {Role.CUSTOMER})
        try:
            bundle = store.get_case_bundle(case_id)
            store.record_decision(
                case_id=case_id,
                proposal_id=proposal_id,
                proposal_version=proposal_version,
                terms_hash=terms_hash,
                actor_role=role,
                actor_id=bundle["case"]["customer_id"],
                decision=DecisionKind.CUSTOMER_DECLINE,
                reason="Customer declined in queue",
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/supervisor-approve")
    def ui_supervisor_approve(
        case_id: str,
        cap_token: str = Form(...),
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        role = _require_capability(cap_token, {Role.SUPERVISOR})
        try:
            store.record_decision(
                case_id=case_id,
                proposal_id=proposal_id,
                proposal_version=proposal_version,
                terms_hash=terms_hash,
                actor_role=role,
                actor_id="sup_ui",
                decision=DecisionKind.SUPERVISOR_APPROVE,
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/supervisor-reject")
    def ui_supervisor_reject(
        case_id: str,
        cap_token: str = Form(...),
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        role = _require_capability(cap_token, {Role.SUPERVISOR})
        try:
            store.record_decision(
                case_id=case_id,
                proposal_id=proposal_id,
                proposal_version=proposal_version,
                terms_hash=terms_hash,
                actor_role=role,
                actor_id="sup_ui",
                decision=DecisionKind.SUPERVISOR_REJECT,
                reason="Rejected in supervisor queue",
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/commit")
    def ui_commit(case_id: str, cap_token: str = Form(...)) -> RedirectResponse:
        _require_capability(cap_token, {Role.SUPERVISOR})
        try:
            runner.resume_case(case_id=case_id)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/demo/stock-fault")
    def ui_stock_fault(cap_token: str = Form(...), case_id: str = Form(default=CASE0_ID)) -> RedirectResponse:
        role = _require_capability(cap_token, {Role.DEMO_FAULT})
        try:
            faults.set_variant_availability(
                variant_id="var_kbd_no_backlight",
                available=False,
                actor_role=role,
                case_id=case_id,
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    return app


app = create_app()
