"""FastAPI application for Exchange Replay supervisor queue, API, and demo replay."""

from __future__ import annotations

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
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, seed_case0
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
) -> FastAPI:
    """Create a FastAPI app backed by SQLite store, LangGraph checkpoint runner, and OTEL tracing."""
    data_dir = Path(os.environ.get("EXCHANGE_REPLAY_DATA_DIR", ".local_data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_db = Path(db_path) if db_path else data_dir / "exchange.db"
    resolved_ckpt = Path(checkpoint_db_path) if checkpoint_db_path else data_dir / "checkpoints.db"

    store = ExchangeStore(resolved_db)
    if seed_demo:
        seed_case0(store)
    tracer = TraceManager()
    runner = ExchangeWorkflowRunner(store=store, checkpoint_db_path=str(resolved_ckpt), tracer=tracer)
    faults = DemoFaultAdapter(store)

    app = FastAPI(title="Exchange Replay", version="0.1.0")
    app.state.store = store
    app.state.runner = runner
    app.state.tracer = tracer
    app.state.faults = faults

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def queue_home(case_id: str | None = Query(default=CASE0_ID)) -> str:
        cases = store.list_cases()
        selected = None
        if case_id:
            try:
                selected = store.get_case_bundle(case_id)
            except DomainGuardError:
                selected = None
        return render_queue_page(cases, selected)

    @app.get("/api/cases")
    def list_cases() -> list[dict[str, Any]]:
        return store.list_cases()

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str) -> dict[str, Any]:
        try:
            return store.get_case_bundle(case_id)
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.post("/api/cases/{case_id}/start")
    def start_case(case_id: str) -> dict[str, Any]:
        bundle = store.get_case_bundle(case_id)
        result = runner.start_case(
            case_id=case_id,
            customer_id=bundle["case"]["customer_id"],
            order_id=bundle["case"]["order_id"],
        )
        return {"case_id": case_id, "graph_state": {k: v for k, v in result.items() if k != "__interrupt__"}}

    def _parse_role(raw_role: str) -> Role:
        try:
            return Role(raw_role)
        except ValueError:
            raise HTTPException(status_code=403, detail={"code": "invalid_role", "message": f"Unknown role: {raw_role}"})

    @app.post("/api/cases/{case_id}/customer-confirm")
    def customer_confirm(
        case_id: str,
        body: DecisionRequest,
        x_actor_role: str = Header(default="customer"),
    ) -> dict[str, Any]:
        role = _parse_role(x_actor_role)
        try:
            return store.record_decision(
                case_id=case_id,
                proposal_id=body.proposal_id,
                proposal_version=body.proposal_version,
                terms_hash=body.terms_hash,
                actor_role=role,
                actor_id=body.actor_id,
                decision=DecisionKind.CUSTOMER_CONFIRM,
                reason=body.reason,
            )
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.post("/api/cases/{case_id}/supervisor-approve")
    def supervisor_approve(
        case_id: str,
        body: DecisionRequest,
        x_actor_role: str = Header(default="supervisor"),
    ) -> dict[str, Any]:
        role = _parse_role(x_actor_role)
        try:
            return store.record_decision(
                case_id=case_id,
                proposal_id=body.proposal_id,
                proposal_version=body.proposal_version,
                terms_hash=body.terms_hash,
                actor_role=role,
                actor_id=body.actor_id,
                decision=DecisionKind.SUPERVISOR_APPROVE,
                reason=body.reason,
            )
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.post("/api/cases/{case_id}/supervisor-reject")
    def supervisor_reject(
        case_id: str,
        body: DecisionRequest,
        x_actor_role: str = Header(default="supervisor"),
    ) -> dict[str, Any]:
        role = _parse_role(x_actor_role)
        try:
            return store.record_decision(
                case_id=case_id,
                proposal_id=body.proposal_id,
                proposal_version=body.proposal_version,
                terms_hash=body.terms_hash,
                actor_role=role,
                actor_id=body.actor_id,
                decision=DecisionKind.SUPERVISOR_REJECT,
                reason=body.reason,
            )
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.post("/api/cases/{case_id}/resume")
    def resume_case(case_id: str, simulate_post_commit_crash: bool = False) -> dict[str, Any]:
        result = runner.resume_case(case_id=case_id, simulate_post_commit_crash=simulate_post_commit_crash)
        return {"case_id": case_id, "outcome": result.get("outcome"), "receipt_id": result.get("receipt_id")}

    @app.post("/api/cases/{case_id}/commit")
    def commit_case(
        case_id: str,
        body: CommitRequest,
        x_actor_role: str = Header(default="supervisor"),
    ) -> JSONResponse:
        role = _parse_role(x_actor_role)
        try:
            res = store.commit_exchange(
                case_id=case_id,
                proposal_id=body.proposal_id,
                proposal_version=body.proposal_version,
                terms_hash=body.terms_hash,
                actor_role=role,
                idempotency_key=body.idempotency_key,
            )
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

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
        x_actor_role: str = Header(default="demo_fault"),
    ) -> dict[str, Any]:
        role = _parse_role(x_actor_role)
        try:
            return faults.set_variant_availability(
                variant_id=body.variant_id,
                available=body.available,
                actor_role=role,
                case_id=body.case_id,
            )
        except DomainGuardError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.get("/api/cases/{case_id}/trace")
    def get_trace(case_id: str) -> JSONResponse:
        import json

        return JSONResponse(content=json.loads(tracer.export_case_json(case_id)))

    # HTML form handlers for interactive queue walkthrough
    @app.post("/ui/cases/{case_id}/customer-confirm")
    def ui_customer_confirm(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        store.record_decision(
            case_id=case_id,
            proposal_id=proposal_id,
            proposal_version=proposal_version,
            terms_hash=terms_hash,
            actor_role=Role.CUSTOMER,
            actor_id=CASE0_CUSTOMER_ID,
            decision=DecisionKind.CUSTOMER_CONFIRM,
        )
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/supervisor-approve")
    def ui_supervisor_approve(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        store.record_decision(
            case_id=case_id,
            proposal_id=proposal_id,
            proposal_version=proposal_version,
            terms_hash=terms_hash,
            actor_role=Role.SUPERVISOR,
            actor_id="sup_ui",
            decision=DecisionKind.SUPERVISOR_APPROVE,
        )
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/supervisor-reject")
    def ui_supervisor_reject(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
    ) -> RedirectResponse:
        store.record_decision(
            case_id=case_id,
            proposal_id=proposal_id,
            proposal_version=proposal_version,
            terms_hash=terms_hash,
            actor_role=Role.SUPERVISOR,
            actor_id="sup_ui",
            decision=DecisionKind.SUPERVISOR_REJECT,
            reason="Rejected in supervisor queue",
        )
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/commit")
    def ui_commit(case_id: str) -> RedirectResponse:
        runner.resume_case(case_id=case_id)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/demo/stock-fault")
    def ui_stock_fault(case_id: str = Form(default=CASE0_ID)) -> RedirectResponse:
        faults.set_variant_availability(
            variant_id="var_kbd_no_backlight",
            available=False,
            actor_role=Role.DEMO_FAULT,
            case_id=case_id,
        )
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    return app


app = create_app()
