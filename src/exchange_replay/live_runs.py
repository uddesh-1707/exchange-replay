"""Live runs: case 0 played by NVIDIA's free model, streamed step by step, and saved as a replay.

One run at a time, paced at 30 model calls a minute, 25 runs a day and 3 per visitor. Who may start a run
follows ``EXCHANGE_REPLAY_LIVE_ACCESS``: ``presenter`` needs a passcode, ``public`` only the caps, ``local``
ships the stream for a local app and stays off on the public host. Every event is built from a fixed set
of fields, so a model's text, a provider's error or the key cannot reach the stream.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Form, Request
from fastapi.responses import JSONResponse, StreamingResponse

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.agent.live import (
    LiveToolCallingDriver,
    ReplayRecorder,
    _redact_action,
    build_chat_model,
    observed_strings,
)
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import (
    CASE0_CATEGORIES,
    CASE0_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    THERM_GOOGLE,
    THERM_ORIGINAL,
    seed_case0,
)
from exchange_replay.nvidia import MAX_CALLS_PER_MINUTE, MAX_RUN_DISPATCHES, NVIDIA_KEY_ENV, NVIDIA_MODEL, NvidiaChat
from exchange_replay.pacer import RatePacer, SlidingWindowLimiter
from exchange_replay.tracing import TraceManager

ACCESS_ENV = "EXCHANGE_REPLAY_LIVE_ACCESS"
PASSCODE_ENV = "EXCHANGE_REPLAY_LIVE_PASSCODE"
PRESENTER_COOKIE = "exr_live_presenter"
PRESENTER_SECONDS = 2 * 60 * 60
LOGIN_TRIES_PER_MINUTE = 5
RUNS_PER_DAY = 25
RUNS_PER_VISITOR = 3
READ_BUDGET = 12
KEPT_RUNS = 10
# The page's nine steps sell out the no-backlight keyboard, so only a run that proposes it can be played through them.
STORY_V1_PAIRS = {(KBD_ORIGINAL, KBD_NO_BACKLIGHT), (THERM_ORIGINAL, THERM_GOOGLE)}

STOP_MESSAGES = {
    "daily_limit": "NVIDIA's free daily limit is reached, so live runs are paused until tomorrow. Replay still works.",
    "model_error": "The model provider failed during this run. Nothing was saved. Try again in a minute.",
    "failed": "This run could not finish. Nothing was saved.",
}


class LiveRefused(Exception):
    """A start the caps or access rules refuse; ``status`` and ``code`` go to the visitor, the text is fixed."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def client_ip(scope: MutableMapping[str, Any]) -> str:
    """The visitor's address as the ASGI server reports it.

    Forwarding headers are never read here. The hosted image runs Uvicorn trusting them only from private-network
    peers (the host's proxy), so a direct caller cannot choose its own address and every limit sees one value.
    """
    client = scope.get("client")
    return client[0] if client else "unknown"


@dataclass
class LiveRun:
    run_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    saved: bool = False

    def push(self, event: str, data: dict[str, Any]) -> None:
        # Appending is atomic under the GIL, and readers only look at indexes below the length they read.
        self.events.append({"event": event, "data": data})


class _StreamingDriver:
    """Wraps the live driver: publishes each chosen action and each tool result as a fixed-shape event."""

    def __init__(self, inner: LiveToolCallingDriver, chat: NvidiaChat, run: LiveRun) -> None:
        self.inner, self.chat, self.run = inner, chat, run
        self.name = inner.name
        self.stop_reason: str | None = None
        self._read_seen = 0

    def attach_tracer(self, tracer: TraceManager) -> None:
        self.inner.attach_tracer(tracer)

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        for obs in observations[self._read_seen:]:
            ok = not (isinstance(obs["result"], dict) and "error" in obs["result"])
            self.run.push("read", {"tool": obs["name"], "ok": ok, "reads_used": self._read_seen + 1})
            self._read_seen += 1
        started = time.perf_counter()
        action = self.inner.next_action(context, observations)
        outcome = self.inner.last_outcome or "ok"
        if self.chat.daily_limit_hit:
            self.stop_reason = "daily_limit"
        elif outcome == "model_error":
            self.stop_reason = "model_error"
        shown = _redact_action(context, action, outcome, observed_strings(observations, CASE0_CATEGORIES))
        step: dict[str, Any] = {
            "n": self.inner.model_calls, "kind": "read" if shown["type"] == "tool" else shown["type"],
            "outcome": outcome, "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        if shown["type"] == "tool":
            step.update(tool=shown["name"], arguments=shown["arguments"])
        elif shown["type"] == "propose":
            step["pairs"] = shown["pairs"]
        else:
            step["reason"] = shown["reason"]
        self.run.push("step", step)
        return action


class LiveRuns:
    """The caps, the access rules, the single run slot and the replay it leaves behind."""

    def __init__(
        self,
        root: str | Path,
        *,
        access: str,
        passcode: str | None = None,
        chat_factory: Callable[[RatePacer], NvidiaChat] | None = None,
        clock: Callable[[], float] = time.time,
        runs_per_day: int = RUNS_PER_DAY,
        runs_per_visitor: int = RUNS_PER_VISITOR,
        calls_per_minute: float = MAX_CALLS_PER_MINUTE,
        transport: Any = None,
        retry_pauses: tuple[float, ...] | None = None,
    ) -> None:
        if access not in ("presenter", "public", "local"):
            raise ValueError("Live access must be presenter, public or local")
        if access == "presenter" and not passcode:
            raise ValueError(f"{PASSCODE_ENV} is required when live access is presenter")
        self.root = Path(root)
        self.access = access
        self._passcode_digest = hashlib.sha256((passcode or "").encode()).digest()
        self._chat_factory = chat_factory or (
            lambda pacer: build_chat_model("nvidia", NVIDIA_MODEL, pacer=pacer, max_dispatches=MAX_RUN_DISPATCHES,
                                           transport=transport, retry_pauses=retry_pauses)
        )
        self._clock = clock
        self._runs_per_day, self._runs_per_visitor = runs_per_day, runs_per_visitor
        self._pacer = RatePacer(calls_per_minute)
        self._logins = SlidingWindowLimiter(LOGIN_TRIES_PER_MINUTE, 60.0, clock)
        self._lock = threading.Lock()
        self._active: LiveRun | None = None
        self._runs: OrderedDict[str, LiveRun] = OrderedDict()
        self._presenters: dict[str, float] = {}
        self._day = ""
        self._day_count = 0
        self._visitor_counts: dict[str, int] = {}
        self._paused_day = ""
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def latest_dir(self) -> Path:
        return self.root / "latest"

    def latest_saved_at(self) -> float | None:
        path = self.latest_dir / f"{CASE0_ID}.replay.json"
        return path.stat().st_mtime if path.exists() else None

    def latest_run(self) -> dict[str, Any] | None:
        """The newest saved live run, whatever it chose, as the redacted actions it recorded."""
        history = self.root / "history"
        files = sorted(history.glob("*.replay.json"), key=lambda f: f.stat().st_mtime) if history.exists() else []
        for path in reversed(files):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            actions = data.get("actions")
            result = data.get("result")
            if isinstance(actions, list) and actions and isinstance(result, dict):
                return {
                    "saved_at": path.stat().st_mtime, "model": data.get("model"), "actions": actions,
                    "outcome": result.get("outcome"), "pairs": result.get("pairs", []), "refund_cents": result.get("refund_cents"),
                    "fits_story": bool(result.get("fits_story")),
                }
        return None

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock(), UTC).strftime("%Y-%m-%d")

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._day_count, self._visitor_counts = today, 0, {}

    def login(self, ip: str, candidate: str) -> str | None:
        """A presenter token for a right passcode, ``None`` for a wrong one; raises when the address tried too often."""
        if not self._logins.allow(ip):
            raise LiveRefused(429, "too_many_tries", "Too many passcode tries. Wait a minute and try again.")
        digest = hashlib.sha256(candidate.encode()).digest()
        # Digests have equal length, so the comparison time does not depend on how much of the passcode matched.
        if not hmac.compare_digest(digest, self._passcode_digest):
            return None
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = self._clock()
            self._presenters = {t: until for t, until in self._presenters.items() if until > now}
            self._presenters[token] = now + PRESENTER_SECONDS
        return token

    def is_presenter(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            until = self._presenters.get(token)
            return until is not None and until > self._clock()

    def may_start(self, token: str | None) -> bool:
        return self.access != "presenter" or self.is_presenter(token)

    def page_state(self, token: str | None) -> dict[str, Any]:
        presenter = self.is_presenter(token)
        # One read of the slot under the lock: the worker clears it from another thread when a run ends.
        with self._lock:
            self._roll_day()
            left = max(0, self._runs_per_day - self._day_count)
            paused = self._paused_day == self._day
            active = self._active
        return {
            "enabled": True, "access": self.access, "presenter": presenter,
            "can_start": self.may_start(token), "paused": paused, "busy": active is not None,
            "active_run_id": active.run_id if active is not None and not active.done else None,
            "calls_this_minute": self._pacer.dispatched_in_last_minute(),
            "model": NVIDIA_MODEL, "runs_left_today": left, "latest_saved_at": self.latest_saved_at(),
        }

    def start(self, visitor: str, token: str | None) -> LiveRun:
        if not self.may_start(token):
            raise LiveRefused(403, "presenter_only", "Only the presenter can start a live run.")
        chat = self._chat_factory(self._pacer)
        with self._lock:
            self._roll_day()
            refusal = self._refusal(visitor)
            if refusal is not None:
                chat.close()
                raise refusal
            self._day_count += 1
            self._visitor_counts[visitor] = self._visitor_counts.get(visitor, 0) + 1
            run = LiveRun(run_id=secrets.token_urlsafe(12))
            self._active = run
            self._runs[run.run_id] = run
            while len(self._runs) > KEPT_RUNS:
                self._runs.popitem(last=False)
        try:
            threading.Thread(target=self._execute, args=(run, chat), daemon=True).start()
        except Exception:  # noqa: BLE001 - no thread means no run: free the slot and say so, never leave it reserved
            run.push("stopped", {"reason": "failed", "message": STOP_MESSAGES["failed"]})
            run.done = True
            with self._lock:
                self._active = None
            chat.close()
            raise LiveRefused(503, "not_started", STOP_MESSAGES["failed"]) from None
        return run

    def _refusal(self, visitor: str) -> LiveRefused | None:
        if self._paused_day == self._day:
            return LiveRefused(429, "daily_limit", STOP_MESSAGES["daily_limit"])
        if self._active is not None:
            return LiveRefused(409, "busy", "A live run is already going. Wait for it to finish.")
        if self._day_count >= self._runs_per_day:
            return LiveRefused(429, "daily_cap", "Today's live runs are used up. Replay still works.")
        if self._visitor_counts.get(visitor, 0) >= self._runs_per_visitor:
            return LiveRefused(429, "visitor_cap", "You have used your live runs for today. Replay still works.")
        return None

    def get(self, run_id: str) -> LiveRun | None:
        return self._runs.get(run_id)

    def _execute(self, run: LiveRun, chat: NvidiaChat) -> None:
        workdir: Path | None = None
        closers: list[Callable[[], None]] = [chat.close]
        try:
            workdir = Path(tempfile.mkdtemp(prefix="exr-live-", dir=self.root))
            store = ExchangeStore(workdir / "exchange.db")
            seed_case0(store)
            tracer = TraceManager(store=store, otlp_endpoint="")
            closers.append(tracer.close)
            recorder = ReplayRecorder(workdir / "replay", provider="nvidia", model=NVIDIA_MODEL,
                                      permitted_operands=CASE0_CATEGORIES)
            inner = LiveToolCallingDriver(chat, model_label=f"nvidia/{NVIDIA_MODEL}", tracer=tracer, recorder=recorder)
            driver = _StreamingDriver(inner, chat, run)
            runner = ExchangeWorkflowRunner(store, str(workdir / "checkpoints.db"), tracer=tracer, driver=driver)
            closers.append(runner.close)
            run.push("started", {"run_id": run.run_id, "model": NVIDIA_MODEL, "case_id": CASE0_ID, "read_budget": READ_BUDGET})
            bundle = store.get_case_bundle(CASE0_ID)
            runner.start_case(
                case_id=CASE0_ID, customer_id=bundle["case"]["customer_id"], order_id=bundle["case"]["order_id"],
                preferences=CASE0_PREFERENCES, max_steps=READ_BUDGET,
            )
            if driver.stop_reason:
                if driver.stop_reason == "daily_limit":
                    self._paused_day = self._today()
                run.push("stopped", {"reason": driver.stop_reason, "message": STOP_MESSAGES[driver.stop_reason]})
                return
            proposals = store.get_case_bundle(CASE0_ID)["proposals"]
            proposal = proposals[0] if proposals else None
            fits_story = proposal is not None and {(p["old_item_id"], p["new_item_id"]) for p in proposal["item_pairs"]} == STORY_V1_PAIRS
            # What the server's own check accepted, not what the model last tried: a rejected proposal ends as a handoff.
            result = {
                "outcome": "proposal_ready" if proposal else "manual_handoff",
                "fits_story": fits_story, "refund_cents": proposal["refund_cents"] if proposal else None,
                "pairs": [{"old": p["old_title"], "new": p["new_title"]} for p in proposal["item_pairs"]] if proposal else [],
            }
            run.saved = self._save_replay(workdir / "replay" / f"{CASE0_ID}.replay.json", run.run_id, promote=fits_story, result=result)
            run.push("finished", {
                **result, "model_calls": inner.model_calls, "provider_calls": chat.dispatches,
                "replay_saved": run.saved, "plays_in_replay": run.saved and fits_story,
            })
        except Exception:  # noqa: BLE001 - the class is enough; exception text can carry provider or request data
            run.push("stopped", {"reason": "failed", "message": STOP_MESSAGES["failed"]})
        finally:
            for closer in reversed(closers):
                try:
                    closer()
                except Exception:  # noqa: BLE001 - closing a half-built run must not hide the run's own result
                    pass
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)
            run.done = True
            with self._lock:
                self._active = None

    def _save_replay(self, source: Path, run_id: str, *, promote: bool, result: dict[str, Any]) -> bool:
        if not source.exists():
            return False
        history = self.root / "history"
        history.mkdir(exist_ok=True)
        recorded = json.loads(source.read_text(encoding="utf-8"))
        (history / f"{run_id}.replay.json").write_text(json.dumps({**recorded, "result": result}), encoding="utf-8")
        if not promote:
            return True
        self.latest_dir.mkdir(exist_ok=True)
        staged = self.latest_dir / f".{run_id}.tmp"
        shutil.copyfile(source, staged)
        os.replace(staged, self.latest_dir / f"{CASE0_ID}.replay.json")
        return True


def live_runs_from_env(root: str | Path, *, public_host: bool, env: dict[str, str] | None = None) -> LiveRuns | None:
    """Live runs when the server has a key and a valid access setting; the public host never serves ``local``."""
    env = dict(os.environ if env is None else env)
    if not env.get(NVIDIA_KEY_ENV):
        return None
    access = env.get(ACCESS_ENV, "local")
    if access not in ("presenter", "public", "local") or (public_host and access == "local"):
        return None
    if access == "presenter" and not env.get(PASSCODE_ENV):
        return None
    return LiveRuns(root, access=access, passcode=env.get(PASSCODE_ENV))


def _same_origin(request: Request) -> bool:
    return request.headers.get("origin") == f"{request.url.scheme}://{request.url.netloc}"


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], separators=(',', ':'))}\n\n"


def live_router(live: LiveRuns) -> APIRouter:
    router = APIRouter()

    def refused(exc: LiveRefused) -> JSONResponse:
        headers = {"Retry-After": "60"} if exc.status == 429 else {}
        return JSONResponse(status_code=exc.status, content={"code": exc.code, "message": exc.message}, headers=headers)

    cross_origin = {"code": "cross_origin", "message": "Same-origin submission required"}

    @router.get("/live/latest")
    def latest() -> Any:
        found = live.latest_run()
        if found is None:
            return JSONResponse(status_code=404, content={"code": "no_saved_run", "message": "No live run has been saved yet."})
        return found

    @router.get("/live/status")
    def status(request: Request) -> dict[str, Any]:
        return live.page_state(request.cookies.get(PRESENTER_COOKIE))

    @router.post("/live/login")
    def login(request: Request, passcode: str = Form(...)) -> JSONResponse:
        if not _same_origin(request):
            return JSONResponse(status_code=403, content=cross_origin)
        if live.access != "presenter":
            return JSONResponse(status_code=404, content={"code": "no_passcode", "message": "This server has no presenter passcode."})
        try:
            token = live.login(client_ip(request.scope), passcode)
        except LiveRefused as exc:
            return refused(exc)
        if token is None:
            return JSONResponse(status_code=403, content={"code": "wrong_passcode", "message": "That passcode is not right."})
        resp = JSONResponse({"ok": True})
        resp.set_cookie(PRESENTER_COOKIE, token, max_age=PRESENTER_SECONDS, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
        return resp

    @router.post("/live/runs")
    def start_run(request: Request) -> JSONResponse:
        if not _same_origin(request):
            return JSONResponse(status_code=403, content=cross_origin)
        try:
            run = live.start(client_ip(request.scope), request.cookies.get(PRESENTER_COOKIE))
        except LiveRefused as exc:
            return refused(exc)
        except ValueError:
            return JSONResponse(status_code=503, content={"code": "not_configured", "message": "Live runs are not set up on this server."})
        return JSONResponse(status_code=202, content={"run_id": run.run_id, "events_url": f"/live/runs/{run.run_id}/events"})

    @router.get("/live/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> Any:
        run = live.get(run_id)
        # Watching is open to anyone: /live/status names the active run so other pages can join it. Only starting needs the presenter.
        if run is None:
            return JSONResponse(status_code=404, content={"code": "no_such_run", "message": "No such live run."})

        async def stream() -> AsyncIterator[str]:
            sent, quiet = 0, 0.0
            while True:
                finished = run.done
                batch = run.events[sent:]
                for event in batch:
                    yield _sse(event)
                sent += len(batch)
                if finished and not batch:
                    return
                if await request.is_disconnected():
                    return
                quiet = 0.0 if batch else quiet + 0.25
                if quiet >= 15:
                    yield ": keep-alive\n\n"
                    quiet = 0.0
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return router
