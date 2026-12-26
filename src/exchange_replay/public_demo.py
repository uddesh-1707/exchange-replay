"""Public demo host: one disposable scripted-replay sandbox per visitor, with reset and rate limits.

Run it with ``uvicorn exchange_replay.public_demo:create_public_app --factory``. A sandbox plays the scripted no-key
driver, or the latest saved live run when there is one, so a visitor's clicks never reach a model; only the
presenter's live run does.
"""

from __future__ import annotations

import os
import secrets
import shutil
import threading
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, Request
from starlette.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse

from exchange_replay.agent.graph import ScriptedNoKeyDriver
from exchange_replay.agent.live import PinnedLiveReplayDriver
from exchange_replay.api import create_app
from exchange_replay.domain.models import Role
from exchange_replay.fixtures.case0 import CASE0_ID
from exchange_replay.live_runs import LiveRuns, client_ip, live_router, live_runs_from_env
from exchange_replay.pacer import SlidingWindowLimiter  # noqa: F401 - re-exported for callers of this module
from exchange_replay.ui import SECURITY_HEADERS, install_security_headers, mount_static

SANDBOX_COOKIE = "exr_demo_sandbox"
ROLE_COOKIE = "exr_cap_token"
# Remembers a visitor's choice of the scripted replay across sandboxes, which a reset or an eviction discards.
SOURCE_COOKIE = "exr_replay_source"
DEMO_ROLES = {"customer": Role.CUSTOMER, "supervisor": Role.SUPERVISOR, "fault": Role.DEMO_FAULT}

Clock = Callable[[], float]


@dataclass(frozen=True)
class DemoLimits:
    requests_per_minute: int = 120
    writes_per_minute: int = 30
    new_sandboxes_per_ip_per_minute: int = 6
    new_sandboxes_per_minute: int = 30
    max_sandboxes: int = 25
    idle_seconds: float = 1800.0


@dataclass
class Sandbox:
    app: FastAPI
    path: Path
    last_used: float


class SandboxPool:
    """Visitor sandboxes, each a full Exchange Replay app over its own SQLite files."""

    def __init__(
        self, root: Path, tokens: dict[Role, str], limits: DemoLimits, clock: Clock = time.monotonic,
        live: LiveRuns | None = None,
    ) -> None:
        self.root = root
        self.live = live
        self.tokens = tokens
        self.limits = limits
        self.clock = clock
        self._sandboxes: OrderedDict[str, Sandbox] = OrderedDict()
        # Guards only the dict: pool calls arrive from worker threads, and file work and app teardown run outside it.
        self._mutex = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self._sandboxes)

    def get(self, sandbox_id: str) -> Sandbox | None:
        self._evict_idle()
        with self._mutex:
            sandbox = self._sandboxes.get(sandbox_id)
            if sandbox is not None:
                sandbox.last_used = self.clock()
                self._sandboxes.move_to_end(sandbox_id)
            return sandbox

    def create(self, scripted: bool = False) -> tuple[str, Sandbox]:
        self._evict_idle()
        while True:
            with self._mutex:
                if len(self._sandboxes) < self.limits.max_sandboxes:
                    break
                oldest = next(iter(self._sandboxes))
            self.discard(oldest)
        sandbox_id = secrets.token_urlsafe(16)
        path = self.root / sandbox_id
        path.mkdir(parents=True)
        app = create_app(
            db_path=path / "exchange.db",
            checkpoint_db_path=path / "checkpoints.db",
            driver=self._driver(scripted),
            principal_tokens=self.tokens,
            public_demo=True,
            live=self.live,
            mount_live_routes=False,
        )
        sandbox = Sandbox(app=app, path=path, last_used=self.clock())
        with self._mutex:
            self._sandboxes[sandbox_id] = sandbox
        return sandbox_id, sandbox

    def _driver(self, scripted: bool = False) -> Any:
        # Every sandbox can play the saved live run unless its visitor chose the scripted replay; it pins one only
        # when its story starts reading.
        if self.live is None or scripted:
            return ScriptedNoKeyDriver()
        return PinnedLiveReplayDriver(self.live.latest_dir)

    def discard(self, sandbox_id: str) -> None:
        with self._mutex:
            sandbox = self._sandboxes.pop(sandbox_id, None)
        if sandbox is not None:
            sandbox.app.state.runner.close()
            sandbox.app.state.tracer.close()
            shutil.rmtree(sandbox.path, ignore_errors=True)

    def close_all(self) -> None:
        with self._mutex:
            ids = list(self._sandboxes)
        for sandbox_id in ids:
            self.discard(sandbox_id)

    def _evict_idle(self) -> None:
        now = self.clock()
        with self._mutex:
            expired = [i for i, sb in self._sandboxes.items() if now - sb.last_used >= self.limits.idle_seconds]
        for sandbox_id in expired:
            self.discard(sandbox_id)


_client_ip = client_ip


def _cookies(scope: dict[str, Any]) -> dict[str, str]:
    jar: SimpleCookie = SimpleCookie()
    for name, value in scope.get("headers", []):
        if name == b"cookie":
            try:
                jar.load(value.decode("latin-1"))
            except Exception:
                return {}
    return {key: morsel.value for key, morsel in jar.items()}


def _is_https(scope: dict[str, Any]) -> bool:
    return scope.get("scheme") == "https"


def _same_origin(request: Request) -> bool:
    return request.headers.get("origin") == f"{request.url.scheme}://{request.url.netloc}"


async def _send_text(send: Callable[..., Any], status: int, text: str, extra: list[tuple[bytes, bytes]] | None = None) -> None:
    body = text.encode("utf-8")
    headers = [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(body)).encode()), *SECURITY_HEADERS]
    await send({"type": "http.response.start", "status": status, "headers": headers + (extra or [])})
    await send({"type": "http.response.body", "body": body})


class PublicDemoApp:
    """ASGI app that routes each visitor to their own sandbox and serves the demo's controls."""

    def __init__(
        self, root: Path, limits: DemoLimits | None = None, clock: Clock = time.monotonic, live: LiveRuns | None = None,
    ) -> None:
        self.live = live
        self.limits = limits or DemoLimits()
        # Fresh unguessable tokens each start: visitors pick a role with the buttons, never by token.
        self.tokens = {
            role: f"cap_{role}_demo_{secrets.token_urlsafe(18)}"
            for role in (Role.CUSTOMER, Role.SUPERVISOR, Role.DEMO_FAULT, Role.AGENT)
        }
        self.pool = SandboxPool(root, self.tokens, self.limits, clock, live)
        self.requests = SlidingWindowLimiter(self.limits.requests_per_minute, clock=clock)
        self.writes = SlidingWindowLimiter(self.limits.writes_per_minute, clock=clock)
        self.new_per_ip = SlidingWindowLimiter(self.limits.new_sandboxes_per_ip_per_minute, clock=clock)
        self.new_global = SlidingWindowLimiter(self.limits.new_sandboxes_per_minute, clock=clock)
        self.control = self._build_control_app()

    def _build_control_app(self) -> FastAPI:
        control = FastAPI(title="Exchange Replay public demo", docs_url=None, redoc_url=None, openapi_url=None)

        @control.get("/health")
        def health() -> dict[str, Any]:
            return {"status": "ok", "mode": "public_demo", "driver": "scripted", "sandboxes": len(self.pool)}

        mount_static(control)
        install_security_headers(control)
        if self.live is not None:
            control.include_router(live_router(self.live))

        @control.get("/robots.txt", response_class=PlainTextResponse)
        def robots() -> str:
            return "User-agent: *\nDisallow: /\n"

        @control.post("/demo/role")
        def choose_role(request: Request, role: str = Form(...)) -> Any:
            if not _same_origin(request):
                return JSONResponse(status_code=403, content={"detail": "Same-origin form submission required"})
            if role not in DEMO_ROLES:
                return JSONResponse(status_code=400, content={"detail": "Unknown demo role"})
            resp = RedirectResponse(url=f"/?case_id={CASE0_ID}", status_code=303)
            resp.set_cookie(
                ROLE_COOKIE, self.tokens[DEMO_ROLES[role]], httponly=True, samesite="lax", secure=request.url.scheme == "https"
            )
            return resp

        @control.post("/demo/scripted")
        def use_scripted(request: Request, reset: str = Form(default="")) -> Any:
            """The visitor's own story plays the scripted replay from its next start; progress already made is kept."""
            if not _same_origin(request):
                return JSONResponse(status_code=403, content={"detail": "Same-origin form submission required"})
            sandbox_id = request.cookies.get(SANDBOX_COOKIE, "")
            sandbox = self.pool.get(sandbox_id)
            use = getattr(sandbox.app.state.runner.driver, "use_scripted", None) if sandbox is not None else None
            discarded = False
            if use is not None and not use(CASE0_ID):
                # The story already pinned a saved live run. Only an explicit reset can replace it.
                if reset != "1":
                    return {"scripted": False, "needs_reset": True}
                self.pool.discard(sandbox_id)
                discarded = True
            resp = JSONResponse({"scripted": True})
            resp.set_cookie(SOURCE_COOKIE, "scripted", httponly=True, samesite="lax", max_age=24 * 3600,
                            secure=request.url.scheme == "https")
            if discarded:
                resp.delete_cookie(SANDBOX_COOKIE)
            return resp

        @control.post("/demo/reset")
        def reset(request: Request) -> Any:
            if not _same_origin(request):
                return JSONResponse(status_code=403, content={"detail": "Same-origin form submission required"})
            sandbox_id = request.cookies.get(SANDBOX_COOKIE)
            if sandbox_id:
                self.pool.discard(sandbox_id)
            resp = RedirectResponse(url=f"/?case_id={CASE0_ID}", status_code=303)
            resp.delete_cookie(SANDBOX_COOKIE)
            return resp

        return control

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        ip = _client_ip(scope)
        retry = [(b"retry-after", b"60")]
        too_many = "Too many requests to the public demo. Wait a minute and try again."
        if not self.requests.allow(ip) or (scope["method"] not in ("GET", "HEAD") and not self.writes.allow(ip)):
            await _send_text(send, 429, too_many, retry)
            return
        path = scope["path"]
        if path in ("/health", "/robots.txt") or path.startswith(("/demo/", "/static/", "/live/")):
            await self.control(scope, receive, send)
            return

        sandbox = await run_in_threadpool(self.pool.get, _cookies(scope).get(SANDBOX_COOKIE, ""))
        if sandbox is not None:
            await sandbox.app(scope, receive, send)
            return
        if not (self.new_per_ip.allow(ip) and self.new_global.allow("all")):
            await _send_text(send, 429, too_many, retry)
            return
        sandbox_id, sandbox = await run_in_threadpool(self.pool.create, _cookies(scope).get(SOURCE_COOKIE) == "scripted")
        cookie = f"{SANDBOX_COOKIE}={sandbox_id}; Path=/; HttpOnly; SameSite=Lax"
        if _is_https(scope):
            cookie += "; Secure"

        async def send_with_cookie(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), (b"set-cookie", cookie.encode("latin-1"))]}
            await send(message)

        await sandbox.app(scope, receive, send_with_cookie)

    async def _lifespan(self, receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await run_in_threadpool(self.pool.close_all)
                await send({"type": "lifespan.shutdown.complete"})
                return


def create_public_app(
    root: str | Path | None = None, limits: DemoLimits | None = None, live: LiveRuns | None = None,
) -> PublicDemoApp:
    """Build the public demo host; sandboxes live under ``root`` or the data directory.

    Live runs come from the environment (a key, plus a presenter passcode or public access) unless ``live`` is given.
    """
    base = Path(root) if root else Path(os.environ.get("EXCHANGE_REPLAY_DATA_DIR") or tempfile.mkdtemp(prefix="exr-demo-"))
    return PublicDemoApp(
        base / "sandboxes", limits=limits, live=live or live_runs_from_env(base / "live", public_host=True),
    )
