"""FastAPI application for Exchange Replay supervisor queue, API, and demo replay."""

from __future__ import annotations

import hmac
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Cookie, FastAPI, Form, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel

from exchange_replay.agent.graph import ExchangeWorkflowRunner, ModelDriver
from exchange_replay.agent.live import driver_from_env
from exchange_replay.agent_worker import worker_client_from_env
from exchange_replay.domain.db import ExchangeStore, StockLostError
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, DomainGuardError, Role
from exchange_replay.domain.pg import is_database_url
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    seed_case0,
)
from exchange_replay.live_runs import LiveRuns, live_router, live_runs_from_env
from exchange_replay.mcp_server import database_reached_by, database_target, target_database
from exchange_replay.tracing import TraceManager
from exchange_replay.ui import install_security_headers, mount_static, render_queue_page

_log = logging.getLogger("exchange_replay.api")


@dataclass(frozen=True)
class CapabilityPrincipal:
    role: Role
    actor_id: str
    allowed_customer_id: str | None = None


class DecisionRequest(BaseModel):
    proposal_id: str
    proposal_version: int
    terms_hash: str
    actor_id: str | None = None
    reason: str = ""


class CommitRequest(BaseModel):
    proposal_id: str
    proposal_version: int
    terms_hash: str
    idempotency_key: str


# The demo case states its requested items and preferences up front; other cases carry none.
_CASE_PREFERENCES = {CASE0_ID: CASE0_PREFERENCES}


class StockFaultRequest(BaseModel):
    variant_id: str = KBD_NO_BACKLIGHT
    available: bool = False
    case_id: str | None = CASE0_ID


def create_app(
    db_path: str | Path | None = None,
    checkpoint_db_path: str | Path | None = None,
    seed_demo: bool = True,
    read_only: bool | None = None,
    driver: ModelDriver | None = None,
    principal_tokens: dict[Role, str] | None = None,
    public_demo: bool = False,
    live: LiveRuns | None = None,
    mount_live_routes: bool = True,
    demo_routes: bool | None = None,
) -> FastAPI:
    """Create a FastAPI app backed by the SQLite store (or Postgres when EXCHANGE_REPLAY_DATABASE_URL is set), LangGraph checkpoint runner, and OTEL tracing.

    ``principal_tokens`` replaces the environment's capability tokens; ``public_demo`` draws the
    hosted replay's banner and role buttons in place of the token field. ``live`` is the shared live-run
    manager the page offers; without one, a local app builds its own when the server has an NVIDIA key.
    A role with no configured token has no principal, so its requests fail closed. ``demo_routes`` (default:
    ``EXCHANGE_REPLAY_DEMO_ROUTES=1``, always on for ``public_demo``) mounts the stock-fault routes and allows the
    simulated post-commit crash; a non-demo app has neither.
    """
    data_dir = Path(os.environ.get("EXCHANGE_REPLAY_DATA_DIR", ".local_data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    # A database URL moves the store to Postgres; the hosted sandboxes and an explicit db_path always stay on SQLite.
    database_url = os.environ.get("EXCHANGE_REPLAY_DATABASE_URL", "").strip()
    resolved_db: Path | str = Path(db_path) if db_path else data_dir / "exchange.db"
    declared_target = os.environ.get("EXCHANGE_REPLAY_APP_DATABASE_TARGET", "").strip()
    scoped = bool(os.environ.get("EXCHANGE_REPLAY_AGENT_URL", "").strip()) and not public_demo
    if scoped and database_url and declared_target and database_target(database_url) != declared_target:
        raise ValueError("EXCHANGE_REPLAY_DATABASE_URL does not point at EXCHANGE_REPLAY_APP_DATABASE_TARGET, which the MCP reader is checked against")
    if database_url and not db_path and not public_demo:
        resolved_db = database_url
    resolved_ckpt = Path(checkpoint_db_path) if checkpoint_db_path else data_dir / "checkpoints.db"
    resolved_read_only = (
        read_only if read_only is not None else os.environ.get("EXCHANGE_REPLAY_READ_ONLY", "0") == "1"
    )

    env_tokens = {
        Role.CUSTOMER: os.environ.get("EXCHANGE_REPLAY_CUSTOMER_TOKEN"),
        Role.SUPERVISOR: os.environ.get("EXCHANGE_REPLAY_SUPERVISOR_TOKEN"),
        Role.DEMO_FAULT: os.environ.get("EXCHANGE_REPLAY_FAULT_TOKEN"),
        Role.AGENT: os.environ.get("EXCHANGE_REPLAY_AGENT_TOKEN"),
    }
    tokens = principal_tokens if principal_tokens is not None else env_tokens
    actors = {
        Role.CUSTOMER: CapabilityPrincipal(
            role=Role.CUSTOMER, actor_id=CASE0_CUSTOMER_ID, allowed_customer_id=CASE0_CUSTOMER_ID
        ),
        Role.SUPERVISOR: CapabilityPrincipal(role=Role.SUPERVISOR, actor_id="sup_local"),
        Role.DEMO_FAULT: CapabilityPrincipal(role=Role.DEMO_FAULT, actor_id="demo_fault_local"),
        Role.AGENT: CapabilityPrincipal(role=Role.AGENT, actor_id="agent_local"),
    }
    enable_demo_routes = (
        demo_routes
        if demo_routes is not None
        else public_demo or os.environ.get("EXCHANGE_REPLAY_DEMO_ROUTES", "0") == "1"
    )
    # No fallback token: an unset or blank token leaves its role without a principal rather than a guessable one.
    principals: dict[str, CapabilityPrincipal] = {
        token: actors[role] for role, token in tokens.items() if token and role in actors
    }

    def _lookup_principal(token: str | None) -> CapabilityPrincipal | None:
        if not token:
            return None
        found: CapabilityPrincipal | None = None
        # Compares against every token so response time does not reveal which one matched.
        for known, principal in principals.items():
            if hmac.compare_digest(known.encode(), token.encode()):
                found = principal
        return found

    # Checked before the store migrates anything, so a wrong target is refused without having written to it.
    if scoped and declared_target and is_database_url(resolved_db) and database_reached_by(str(resolved_db)) != target_database(declared_target):
        raise ValueError("The app reached a different database than EXCHANGE_REPLAY_APP_DATABASE_TARGET names")
    store = ExchangeStore(resolved_db, read_only=resolved_read_only)
    if seed_demo and not resolved_read_only:
        seed_case0(store)
    # A hosted sandbox never exports: an inherited endpoint would start a forwarding worker per visitor.
    tracer = TraceManager(store=store, otlp_endpoint="" if public_demo else None)
    # The hosted demo keeps the in-process reader: its free plan runs one process, and each visitor has a private SQLite file.
    # A configured worker runs the driver and read loop, so this process builds no driver of its own and needs no model key.
    read_worker = None if public_demo else worker_client_from_env()
    runner = ExchangeWorkflowRunner(
        store=store,
        checkpoint_db_path=str(resolved_ckpt),
        tracer=tracer,
        driver=driver or (None if resolved_read_only or read_worker else driver_from_env(data_dir=data_dir)),
        read_worker=read_worker,
    )
    faults = DemoFaultAdapter(store)
    if os.environ.get("EXCHANGE_REPLAY_KEEP_WAL") == "1" and not public_demo:
        store.keep_wal_open()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        store.release_wal()
        runner.close()
        tracer.close()

    app = FastAPI(title="Exchange Replay", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    app.state.runner = runner
    app.state.tracer = tracer
    app.state.faults = faults
    mount_static(app)
    install_security_headers(app)
    # Local Live launches its own driver in this writer process, so a scoped deployment leaves it off.
    if read_worker is not None:
        live = None
    elif live is None and not public_demo and not resolved_read_only:
        live = live_runs_from_env(data_dir / "live", public_host=False)
    app.state.live = live
    if live is not None and mount_live_routes:
        app.include_router(live_router(live))

    @app.middleware("http")
    async def guard_browser_forms(request: Request, call_next: Any) -> Any:
        if request.method == "POST" and request.url.path.startswith("/ui/"):
            expected = f"{request.url.scheme}://{request.url.netloc}"
            if request.headers.get("origin") != expected:
                return JSONResponse(status_code=403, content={"detail": "Same-origin form submission required"})
        return await call_next(request)

    def _require_principal(
        token: str | None,
        allowed_roles: set[Role] | None = None,
    ) -> CapabilityPrincipal:
        principal = _lookup_principal(token)
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail={"code": "missing_or_invalid_capability", "message": "Valid capability token is required"},
            )
        if allowed_roles is not None and principal.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail={"code": "forbidden_role", "message": f"Role {principal.role} is not permitted"},
            )
        return principal

    def _enforce_case_ownership(case_id: str, principal: CapabilityPrincipal, claimed_actor_id: str | None) -> None:
        if claimed_actor_id is not None and claimed_actor_id != principal.actor_id:
            raise HTTPException(
                status_code=403,
                detail={"code": "actor_identity_mismatch", "message": "Supplied actor_id does not match capability"},
            )
        if principal.role == Role.CUSTOMER:
            bundle = store.get_case_bundle(case_id)
            if bundle["case"]["customer_id"] != principal.allowed_customer_id:
                raise HTTPException(
                    status_code=403,
                    detail={"code": "customer_ownership_mismatch", "message": "Customer does not own this case"},
                )

    def _handle_domain_error(exc: DomainGuardError) -> HTTPException:
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})

    @app.get("/health")
    def health() -> JSONResponse:
        # A 503 here is what lets an orchestrator stop routing to a replica whose database is gone or unreadable.
        try:
            store.ping()
        except Exception:
            return JSONResponse({"status": "unavailable", "read_only": store.read_only}, status_code=503)
        return JSONResponse({"status": "ok", "read_only": store.read_only})

    @app.get("/metrics")
    def metrics(
        x_capability_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> Response:
        # A Prometheus scrape config can only send its credential as a bearer header, so accept that beside the
        # capability header. Counts and tool names reveal case volume, so only the supervisor reads them.
        bearer = authorization[7:] if authorization and authorization[:7].lower() == "bearer " else None
        _require_principal(x_capability_token or bearer, {Role.SUPERVISOR})
        return Response(store.metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")

    def _live_view(presenter_cookie: str | None) -> dict[str, Any] | None:
        if live is None:
            return None
        view = live.page_state(presenter_cookie)
        source = getattr(runner.driver, "source", None)
        # Only a story whose driver can pin a saved live run promises to play one; a local app's story stays scripted.
        view["story_plays_live"] = source is not None
        view["story_source"] = source(CASE0_ID) if source is not None else ("scripted", None)
        return view

    @app.get("/", response_class=HTMLResponse)
    def queue_home(
        case_id: str | None = Query(default=CASE0_ID),
        exr_cap_token: str | None = Cookie(default=None),
        exr_live_presenter: str | None = Cookie(default=None),
    ) -> str:
        cases = store.list_cases()
        selected = None
        if case_id:
            try:
                selected = store.get_case_bundle(case_id)
            except DomainGuardError:
                selected = None
        principal = _lookup_principal(exr_cap_token)
        return render_queue_page(
            cases,
            selected,
            session_role=str(principal.role) if principal else None,
            session_customer_id=principal.allowed_customer_id if principal else None,
            read_only=store.read_only,
            public_demo=public_demo,
            spans=store.get_trace_spans(selected["case"]["case_id"]) if selected else None,
            live=_live_view(exr_live_presenter),
        )

    @app.post("/ui/session")
    def ui_set_session(cap_token: str = Form(...), case_id: str = Form(default=CASE0_ID)) -> RedirectResponse:
        _require_principal(cap_token)
        resp = RedirectResponse(url=f"/?case_id={case_id}", status_code=303)
        resp.set_cookie(key="exr_cap_token", value=cap_token, httponly=True, samesite="lax")
        return resp

    # Customer name, masked email and zip code never leave through the JSON API; the queue page reads the store.
    pii_customer_fields = ("name", "email_masked", "zip_code")

    def _read_principal(header_token: str | None, cookie_token: str | None) -> CapabilityPrincipal:
        return _require_principal(header_token or cookie_token)

    def _readable_bundle(case_id: str, principal: CapabilityPrincipal) -> dict[str, Any]:
        try:
            bundle = store.get_case_bundle(case_id)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        if principal.role == Role.CUSTOMER and bundle["case"]["customer_id"] != principal.allowed_customer_id:
            raise HTTPException(
                status_code=403,
                detail={"code": "customer_ownership_mismatch", "message": "Customer does not own this case"},
            )
        return bundle

    @app.get("/api/cases")
    def list_cases(
        x_capability_token: str | None = Header(default=None),
        exr_cap_token: str | None = Cookie(default=None),
    ) -> list[dict[str, Any]]:
        principal = _read_principal(x_capability_token, exr_cap_token)
        cases = store.list_cases()
        if principal.role == Role.CUSTOMER:
            return [c for c in cases if c["customer_id"] == principal.allowed_customer_id]
        return cases

    @app.get("/api/cases/{case_id}")
    def get_case(
        case_id: str,
        x_capability_token: str | None = Header(default=None),
        exr_cap_token: str | None = Cookie(default=None),
    ) -> dict[str, Any]:
        bundle = _readable_bundle(case_id, _read_principal(x_capability_token, exr_cap_token))
        bundle["customer"] = {k: v for k, v in bundle["customer"].items() if k not in pii_customer_fields}
        return bundle

    @app.post("/api/cases/{case_id}/start")
    def start_case(
        case_id: str,
        x_capability_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_principal(x_capability_token, {Role.SUPERVISOR, Role.AGENT})
        try:
            bundle = store.get_case_bundle(case_id)
            result = runner.start_case(
                case_id=case_id,
                customer_id=bundle["case"]["customer_id"],
                order_id=bundle["case"]["order_id"],
                preferences=_CASE_PREFERENCES.get(case_id),
            )
            return {"case_id": case_id, "graph_state": {k: v for k, v in result.items() if k != "__interrupt__"}}
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

    def _mark_failure(span: Any, exc: Exception, case_id: str) -> None:
        """Failure code and duration only; ids from the request are attached only for a case the store knows.

        Runs inside the caller's ``except`` block, so it must never raise: a second store error here would
        replace the approval or commit error the caller is about to re-raise. The tracing failure is kept
        on the span and in the log as its exception class name only.
        """
        try:
            if isinstance(exc, DomainGuardError):
                span.set_attribute("guard.outcome", exc.code)
            else:
                span.set_status(Status(StatusCode.ERROR))  # no description: exception text can echo request data
            if store.case_exists(case_id):
                span.set_attribute("case_id", case_id)
        except Exception as tracing_exc:  # noqa: BLE001 - see docstring
            span.set_attribute("trace.error", type(tracing_exc).__name__)
            _log.warning("failure tracing skipped: %s", type(tracing_exc).__name__)  # class only: text can echo request data

    def _record_traced_decision(
        *,
        case_id: str,
        proposal_id: str,
        proposal_version: int,
        terms_hash: str,
        principal: CapabilityPrincipal,
        decision: DecisionKind,
        reason: str,
    ) -> dict[str, Any]:
        """Record one decision inside an approval span, for the JSON and queue routes alike."""
        with tracer.tracer.start_as_current_span(
            f"api.{decision}", record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("actor_role", str(principal.role))
            span.set_attribute("decision", str(decision))
            try:
                prop = store.record_decision(
                    case_id=case_id,
                    proposal_id=proposal_id,
                    proposal_version=proposal_version,
                    terms_hash=terms_hash,
                    actor_role=principal.role,
                    actor_id=principal.actor_id,
                    decision=decision,
                    reason=reason,
                )
            except Exception as exc:
                _mark_failure(span, exc, case_id)
                raise
            span.set_attribute("case_id", prop["case_id"])
            span.set_attribute("proposal_id", prop["proposal_id"])
            span.set_attribute("proposal_version", int(prop["version"]))
            return prop

    def _record_decision_route(
        case_id: str,
        body: DecisionRequest,
        decision: DecisionKind,
        x_capability_token: str | None,
    ) -> dict[str, Any]:
        principal = _require_principal(x_capability_token)
        try:
            _enforce_case_ownership(case_id, principal, body.actor_id)
            prop = _record_traced_decision(
                case_id=case_id,
                proposal_id=body.proposal_id,
                proposal_version=body.proposal_version,
                terms_hash=body.terms_hash,
                principal=principal,
                decision=decision,
                reason=body.reason,
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)

        return prop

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
        if simulate_post_commit_crash and not enable_demo_routes:
            raise HTTPException(
                status_code=404,
                detail={"code": "demo_disabled", "message": "Crash simulation is available only in the demo app"},
            )
        allowed = {Role.DEMO_FAULT} if simulate_post_commit_crash else {Role.SUPERVISOR}
        _require_principal(x_capability_token, allowed)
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
        principal = _require_principal(x_capability_token, {Role.SUPERVISOR})
        with tracer.tracer.start_as_current_span(
            "api.commit_exchange", record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                res = store.commit_exchange(
                    case_id=case_id,
                    proposal_id=body.proposal_id,
                    proposal_version=body.proposal_version,
                    terms_hash=body.terms_hash,
                    actor_role=principal.role,
                    idempotency_key=body.idempotency_key,
                )
            except DomainGuardError as exc:
                _mark_failure(span, exc, case_id)
                raise _handle_domain_error(exc)
            except Exception as exc:
                _mark_failure(span, exc, case_id)
                raise
            # The store returned a result, so it found this proposal in this case.
            span.set_attribute("case_id", case_id)
            span.set_attribute("proposal_id", body.proposal_id)
            span.set_attribute("commit.committed", res.committed)
            span.set_attribute("commit.idempotent_replay", res.idempotent_replay)
            if res.receipt:
                # The version comes from the stored receipt: a blocked stale request's own version is unverified.
                span.set_attribute("proposal_version", res.receipt.proposal_version)
                span.set_attribute("receipt_id", res.receipt.receipt_id)
            if res.blocked_reason:
                span.set_attribute("commit.blocked_reason", res.blocked_reason)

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

    if enable_demo_routes:

        @app.post("/api/demo/stock-fault")
        def trigger_stock_fault(
            body: StockFaultRequest,
            x_capability_token: str | None = Header(default=None),
        ) -> dict[str, Any]:
            principal = _require_principal(x_capability_token, {Role.DEMO_FAULT})
            try:
                return faults.set_variant_availability(
                    variant_id=body.variant_id,
                    available=body.available,
                    actor_role=principal.role,
                    case_id=body.case_id,
                )
            except DomainGuardError as exc:
                raise _handle_domain_error(exc)

    @app.get("/api/cases/{case_id}/trace")
    def get_trace(
        case_id: str,
        x_capability_token: str | None = Header(default=None),
        exr_cap_token: str | None = Cookie(default=None),
    ) -> JSONResponse:
        bundle = _readable_bundle(case_id, _read_principal(x_capability_token, exr_cap_token))
        return JSONResponse(content=json.loads(tracer.export_case_json(bundle["case"]["case_id"])))

    # Scoped HTML form handlers (verify capability token from HttpOnly cookie or form, never from public HTML)
    @app.post("/ui/cases/{case_id}/start")
    def ui_start(
        case_id: str,
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        _require_principal(cap_token or exr_cap_token, {Role.SUPERVISOR, Role.AGENT})
        try:
            bundle = store.get_case_bundle(case_id)
            runner.start_case(
                case_id=case_id,
                customer_id=bundle["case"]["customer_id"],
                order_id=bundle["case"]["order_id"],
                preferences=_CASE_PREFERENCES.get(case_id),
            )
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    def _ui_decision(
        case_id: str,
        decision: DecisionKind,
        allowed_role: Role,
        proposal_id: str,
        proposal_version: int,
        terms_hash: str,
        token: str | None,
        reason: str = "",
    ) -> RedirectResponse:
        principal = _require_principal(token, {allowed_role})
        try:
            _enforce_case_ownership(case_id, principal, None)
            _record_traced_decision(
                case_id=case_id,
                proposal_id=proposal_id,
                proposal_version=proposal_version,
                terms_hash=terms_hash,
                principal=principal,
                decision=decision,
                reason=reason,
            )
        except StockLostError as exc:
            # The replacement is gone for good and the quote is already closed, so the workflow replans in the queue.
            # A refusal because another approval holds the units stays a conflict: the supervisor can retry it.
            if decision != DecisionKind.SUPERVISOR_APPROVE:
                raise _handle_domain_error(exc)
            try:
                runner.resume_case(case_id=case_id)
            except DomainGuardError as replan_exc:
                raise _handle_domain_error(replan_exc)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    @app.post("/ui/cases/{case_id}/customer-confirm")
    def ui_customer_confirm(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        return _ui_decision(
            case_id,
            DecisionKind.CUSTOMER_CONFIRM,
            Role.CUSTOMER,
            proposal_id,
            proposal_version,
            terms_hash,
            cap_token or exr_cap_token,
        )

    @app.post("/ui/cases/{case_id}/customer-decline")
    def ui_customer_decline(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        return _ui_decision(
            case_id,
            DecisionKind.CUSTOMER_DECLINE,
            Role.CUSTOMER,
            proposal_id,
            proposal_version,
            terms_hash,
            cap_token or exr_cap_token,
            reason="Customer declined in queue",
        )

    @app.post("/ui/cases/{case_id}/supervisor-approve")
    def ui_supervisor_approve(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        return _ui_decision(
            case_id,
            DecisionKind.SUPERVISOR_APPROVE,
            Role.SUPERVISOR,
            proposal_id,
            proposal_version,
            terms_hash,
            cap_token or exr_cap_token,
        )

    @app.post("/ui/cases/{case_id}/supervisor-reject")
    def ui_supervisor_reject(
        case_id: str,
        proposal_id: str = Form(...),
        proposal_version: int = Form(...),
        terms_hash: str = Form(...),
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        return _ui_decision(
            case_id,
            DecisionKind.SUPERVISOR_REJECT,
            Role.SUPERVISOR,
            proposal_id,
            proposal_version,
            terms_hash,
            cap_token or exr_cap_token,
            reason="Rejected in supervisor queue",
        )

    @app.post("/ui/cases/{case_id}/commit")
    def ui_commit(
        case_id: str,
        exr_cap_token: str | None = Cookie(default=None),
        cap_token: str | None = Form(default=None),
    ) -> RedirectResponse:
        _require_principal(cap_token or exr_cap_token, {Role.SUPERVISOR})
        try:
            runner.resume_case(case_id=case_id)
        except DomainGuardError as exc:
            raise _handle_domain_error(exc)
        return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    if enable_demo_routes:

        @app.post("/ui/demo/stock-fault")
        def ui_stock_fault(
            case_id: str = Form(default=CASE0_ID),
            exr_cap_token: str | None = Cookie(default=None),
            cap_token: str | None = Form(default=None),
        ) -> RedirectResponse:
            principal = _require_principal(cap_token or exr_cap_token, {Role.DEMO_FAULT})
            try:
                faults.set_variant_availability(
                    variant_id=KBD_NO_BACKLIGHT,
                    available=False,
                    actor_role=principal.role,
                    case_id=case_id,
                )
            except DomainGuardError as exc:
                raise _handle_domain_error(exc)
            return RedirectResponse(url=f"/?case_id={case_id}", status_code=303)

    return app


def __getattr__(name: str) -> FastAPI:
    # ``uvicorn exchange_replay.api:app`` builds the app on first lookup. Building it at import would make the
    # hosted entry point, which only imports create_app, read local tracing settings it never uses.
    if name == "app":
        built = create_app()
        globals()["app"] = built
        return built
    raise AttributeError(name)
