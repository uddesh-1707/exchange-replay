"""Live runs: case 0 played by NVIDIA's free model and streamed to the page.

Source for every test here: the request for a live mode that runs case 0 with nvidia/nemotron-3.5-lightning-30b-a3b
on NVIDIA's free API and streams each redacted step over server-sent events (POST /live/runs, GET
/live/runs/{id}/events): one run at a time, 30 calls a minute, 25 runs a day and 3 per visitor, a stop on the daily
limit, a presenter passcode (5 tries a minute, a two-hour HttpOnly SameSite=Strict cookie), each finished run saved
as a replay, and a key that never leaves the server environment.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from exchange_replay import live_runs
from exchange_replay.agent.graph import ScriptedNoKeyDriver
from exchange_replay.api import create_app
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_ORDER_ID,
    KBD_NO_BACKLIGHT,
    KBD_ORIGINAL,
    KBD_WHITE_BACKLIGHT,
    THERM_GOOGLE,
    THERM_ORIGINAL,
)
from exchange_replay.live_runs import LiveRuns, live_runs_from_env
from exchange_replay.nvidia import MAX_CALLS_PER_MINUTE, NVIDIA_KEY_ENV, NvidiaChat
from exchange_replay.public_demo import SANDBOX_COOKIE, create_public_app
from tests.test_guided_page import _current, _press
from tests.test_live_driver import seeded

CANARY = "nvapi-CANARY-0d9f3b7c51e84a62"
PASSCODE = "open-sesame-4821"
ORIGIN = {"Origin": "http://testserver"}


def completion(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI-compatible chat completion that calls one tool, shaped like NVIDIA's reply."""
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
        }}],
        "usage": {"prompt_tokens": 812, "completion_tokens": 24, "total_tokens": 836},
    }


class Provider:
    """The model's side: answers by how many tool results the request already carries, so each run starts over."""

    def __init__(self, tmp_path: Path, propose: tuple[str, str] = (KBD_NO_BACKLIGHT, THERM_GOOGLE)) -> None:
        (tmp_path / "script").mkdir()
        _, categories = seeded(tmp_path / "script")
        cid, oid = CASE0_CUSTOMER_ID, CASE0_ORDER_ID
        self.script = [
            ("find_customer", {"customer_id": cid}),
            ("get_order", {"customer_id": cid, "order_id": oid}),
            ("get_policy_rules", {}),
            ("search_catalog", {"category": categories[KBD_ORIGINAL]}),
            ("search_catalog", {"category": categories[THERM_ORIGINAL]}),
            ("propose_exchange", {"pairs": [
                {"old_item_id": KBD_ORIGINAL, "new_item_id": propose[0]},
                {"old_item_id": THERM_ORIGINAL, "new_item_id": propose[1]},
            ]}),
        ]
        self.requests: list[httpx.Request] = []
        self.failure: tuple[int, str] | None = None
        self.hold = threading.Event()
        self.hold.set()
        self.reached = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.reached.set()
        assert self.hold.wait(10), "test left the provider held"
        if self.failure is not None:
            return httpx.Response(self.failure[0], text=self.failure[1])
        sent = json.loads(request.content)["messages"]
        name, args = self.script[(len(sent) - 2) // 2]
        return httpx.Response(200, json=completion(name, args))


def manager(tmp_path: Path, provider: Provider, access: str = "presenter", **kwargs: Any) -> LiveRuns:
    def factory(pacer: Any) -> NvidiaChat:
        return NvidiaChat(pacer=pacer, api_key=CANARY, transport=httpx.MockTransport(provider), retry_pauses=(0.0,))

    kwargs.setdefault("calls_per_minute", 60000)
    return LiveRuns(tmp_path / "live", access=access, passcode=PASSCODE, chat_factory=factory, **kwargs)


def local_app(tmp_path: Path, live: LiveRuns, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("EXCHANGE_REPLAY_DATA_DIR", str(tmp_path / "data"))
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ck.db", driver=ScriptedNoKeyDriver(), live=live)
    return TestClient(app, base_url="http://testserver")


def from_peer(client: TestClient, ip: str) -> TestClient:
    """The same app reached from another socket address, with its own cookies."""
    return TestClient(client.app, base_url="http://testserver", client=(ip, 50000))


def sign_in(client: TestClient, passcode: str = PASSCODE) -> httpx.Response:
    return client.post("/live/login", data={"passcode": passcode}, headers=ORIGIN)


def stream(client: TestClient, run_id: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    with client.stream("GET", f"/live/runs/{run_id}/events") as resp:
        assert resp.status_code == 200
        name = ""
        for line in resp.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
    return events


def run_to_end(client: TestClient) -> list[tuple[str, dict[str, Any]]]:
    started = client.post("/live/runs", headers=ORIGIN)
    assert started.status_code == 202, started.text
    return stream(client, started.json()["run_id"])


def test_presenter_run_streams_each_step_and_saves_a_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    live = manager(tmp_path, provider)
    client = local_app(tmp_path, live, monkeypatch)
    assert sign_in(client).status_code == 200

    events = run_to_end(client)

    names = [name for name, _ in events]
    assert names == ["started", "step", "read", "step", "read", "step", "read", "step", "read", "step", "read", "step", "finished"]
    steps = [data for name, data in events if name == "step"]
    assert [s["tool"] for s in steps[:5]] == ["find_customer", "get_order", "get_policy_rules", "search_catalog", "search_catalog"]
    assert steps[1]["arguments"] == {"customer_id": "$customer_id", "order_id": "$order_id"}
    assert steps[5]["kind"] == "propose"
    finished = events[-1][1]
    assert finished["outcome"] == "proposal_ready" and finished["model_calls"] == 6
    assert finished["replay_saved"] and finished["plays_in_replay"]
    assert finished["pairs"][0]["old"] != finished["pairs"][0]["new"]
    saved = json.loads((tmp_path / "live" / "latest" / f"{CASE0_ID}.replay.json").read_text())
    assert saved["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b" and len(saved["actions"]) == 6
    assert len(provider.requests) == 6
    assert {json.loads(r.content)["model"] for r in provider.requests} == {"nvidia/nemotron-3.5-lightning-30b-a3b"}


def test_one_run_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    provider.hold.clear()
    client = local_app(tmp_path, manager(tmp_path, provider), monkeypatch)
    sign_in(client)
    first = client.post("/live/runs", headers=ORIGIN)
    assert first.status_code == 202
    assert provider.reached.wait(10)

    second = client.post("/live/runs", headers=ORIGIN)

    assert second.status_code == 409 and second.json()["code"] == "busy"
    provider.hold.set()
    assert stream(client, first.json()["run_id"])[-1][0] == "finished"
    assert client.post("/live/runs", headers=ORIGIN).status_code == 202


def test_each_visitor_gets_three_runs_and_the_day_gets_twenty_five(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    live = manager(tmp_path, provider, access="public")
    client = local_app(tmp_path, live, monkeypatch)
    for _ in range(3):
        assert run_to_end(client)[-1][0] == "finished"

    fourth = client.post("/live/runs", headers=ORIGIN)

    assert fourth.status_code == 429 and fourth.json()["code"] == "visitor_cap"
    day = LiveRuns(tmp_path / "live2", access="public", chat_factory=live._chat_factory, calls_per_minute=60000)
    client2 = local_app(tmp_path, day, monkeypatch)
    for visitor in range(25):
        resp = from_peer(client2, f"203.0.113.{visitor}").post("/live/runs", headers=ORIGIN)
        assert resp.status_code == 202, resp.text
        stream(client2, resp.json()["run_id"])
    over = from_peer(client2, "203.0.113.200").post("/live/runs", headers=ORIGIN)
    assert over.status_code == 429 and over.json()["code"] == "daily_cap"


def test_the_read_budget_stays_twelve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    provider.script = [("get_policy_rules", {})] * 20
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)

    events = run_to_end(client)

    finished = events[-1][1]
    assert events[-1][0] == "finished" and finished["outcome"] == "manual_handoff"
    assert finished["model_calls"] == 13  # twelve reads, then the call whose read the budget refuses
    assert finished["plays_in_replay"] is False and not (tmp_path / "live" / "latest").exists()
    assert finished["provider_calls"] <= 14


def test_a_daily_limit_429_stops_the_day_and_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    provider.failure = (429, '{"detail":"Too Many Requests: GenerateRequestsPerDay quota exhausted"}')
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)

    events = run_to_end(client)

    assert events[-1][0] == "stopped" and events[-1][1]["reason"] == "daily_limit"
    assert len(provider.requests) == 1, "a daily limit must not be retried"
    assert not (tmp_path / "live" / "latest").exists()
    again = client.post("/live/runs", headers=ORIGIN)
    assert again.status_code == 429 and again.json()["code"] == "daily_limit"
    assert len(provider.requests) == 1


def test_a_per_minute_429_is_retried_on_the_shared_pacer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    answered = provider.__call__
    state = {"limited": False}

    def flaky(request: httpx.Request) -> httpx.Response:
        if not state["limited"]:
            state["limited"] = True
            provider.requests.append(request)
            return httpx.Response(429, text="Too many requests, slow down")
        return answered(request)

    live = manager(tmp_path, provider, access="public")
    live._chat_factory = lambda pacer: NvidiaChat(pacer=pacer, api_key=CANARY, transport=httpx.MockTransport(flaky), retry_pauses=(0.0,))
    client = local_app(tmp_path, live, monkeypatch)

    assert run_to_end(client)[-1][0] == "finished"


def test_only_the_allow_listed_model_can_be_called() -> None:
    with pytest.raises(ValueError):
        NvidiaChat(pacer=live_runs.RatePacer(30), model="meta/llama-3.1-405b-instruct", api_key=CANARY)


def test_passcode_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)

    no_cookie = client.post("/live/runs", headers=ORIGIN)
    cross = client.post("/live/login", data={"passcode": PASSCODE}, headers={"Origin": "https://evil.example"})
    wrong = [sign_in(client, "guess-%d" % n).status_code for n in range(5)]
    sixth = sign_in(client)

    assert no_cookie.status_code == 403 and no_cookie.json()["code"] == "presenter_only"
    assert cross.status_code == 403
    assert wrong == [403] * 5
    assert sixth.status_code == 429 and "retry-after" in sixth.headers


def test_a_right_passcode_sets_a_two_hour_strict_cookie_and_other_addresses_are_not_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    guesser = from_peer(client, "198.51.100.9")
    for n in range(5):
        guesser.post("/live/login", data={"passcode": f"x{n}"}, headers=ORIGIN)
    assert sign_in(guesser).status_code == 429

    other = from_peer(client, "198.51.100.10")
    ok = sign_in(other)

    cookie = ok.headers["set-cookie"]
    assert ok.status_code == 200
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Max-Age=7200" in cookie
    assert other.get("/live/status").json()["presenter"] is True


def test_the_presenter_cookie_expires_after_two_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1_000_000.0]
    live = manager(tmp_path, Provider(tmp_path), clock=lambda: now[0])
    client = local_app(tmp_path, live, monkeypatch)
    sign_in(client)
    assert client.get("/live/status").json()["can_start"] is True

    now[0] += 2 * 60 * 60 + 1

    assert client.get("/live/status").json()["can_start"] is False
    assert client.post("/live/runs", headers=ORIGIN).status_code == 403


def test_another_page_can_find_and_watch_the_active_run_but_not_start_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    provider.hold.clear()
    client = local_app(tmp_path, manager(tmp_path, provider), monkeypatch)
    sign_in(client)
    run_id = client.post("/live/runs", headers=ORIGIN).json()["run_id"]
    assert provider.reached.wait(10)
    watcher = from_peer(client, "198.51.100.77")

    status = watcher.get("/live/status").json()
    page = watcher.get("/").text
    provider.hold.set()
    watched = stream(watcher, run_id)

    assert status["active_run_id"] == run_id and status["can_start"] is False
    assert f'data-active-run="{run_id}"' in page
    assert watched[-1][0] == "finished" and watched[0][0] == "started"
    assert watcher.post("/live/runs", headers=ORIGIN).status_code == 403


def test_env_decides_where_live_runs_exist(tmp_path: Path) -> None:
    base = {NVIDIA_KEY_ENV: CANARY}
    assert live_runs_from_env(tmp_path, public_host=False, env={}) is None
    assert live_runs_from_env(tmp_path, public_host=True, env={**base, "EXCHANGE_REPLAY_LIVE_ACCESS": "local"}) is None
    assert live_runs_from_env(tmp_path, public_host=True, env=base) is None
    assert live_runs_from_env(tmp_path, public_host=True, env={**base, "EXCHANGE_REPLAY_LIVE_ACCESS": "presenter"}) is None
    presenter = {**base, "EXCHANGE_REPLAY_LIVE_ACCESS": "presenter", "EXCHANGE_REPLAY_LIVE_PASSCODE": PASSCODE}
    assert live_runs_from_env(tmp_path, public_host=True, env=presenter).access == "presenter"
    assert live_runs_from_env(tmp_path, public_host=False, env=base).access == "local"


def test_the_key_never_reaches_a_page_a_stream_a_span_or_a_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    kept: list[Path] = []
    monkeypatch.setattr(live_runs.shutil, "rmtree", lambda path, **_: kept.append(Path(path)))
    provider = Provider(tmp_path)
    live = manager(tmp_path, provider)
    client = local_app(tmp_path, live, monkeypatch)
    sign_in(client)
    surfaces = [client.get(f"/?case_id={CASE0_ID}").text, client.get("/live/status").text, client.get("/api/cases/case_0/trace").text]

    ok_events = run_to_end(client)
    provider.failure = (500, f'{{"error":"upstream failed for Bearer {CANARY}"}}')
    failed_events = run_to_end(client)

    assert ok_events[-1][0] == "finished"
    assert failed_events[-1][0] == "stopped" and failed_events[-1][1]["reason"] == "model_error"
    assert all(r.headers["authorization"] == f"Bearer {CANARY}" for r in provider.requests)
    surfaces += [json.dumps(ok_events), json.dumps(failed_events), client.get("/live/status").text]
    runs_kept = [path for path in kept if path.name.startswith("exr-live-")]
    for workdir in runs_kept:
        surfaces.append(json.dumps(ExchangeStore(workdir / "exchange.db").get_trace_spans(CASE0_ID), default=str))
    for path in (tmp_path / "live").rglob("*.json"):
        surfaces.append(path.read_text())
    surfaces.append(caplog.text)
    assert len(runs_kept) == 2
    for surface in surfaces:
        assert CANARY not in surface
    assert "upstream failed" not in json.dumps(failed_events)


def test_responses_send_a_connect_src_self_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    sign_in(client)
    run_id = client.post("/live/runs", headers=ORIGIN).json()["run_id"]
    stream(client, run_id)
    pages = [client.get("/"), client.get("/api/cases"), client.get("/static/app.js"), client.get("/live/status")]
    with client.stream("GET", f"/live/runs/{run_id}/events") as resp:
        pages.append(resp)
        resp.read()

    for resp in pages:
        assert "connect-src 'self'" in resp.headers["content-security-policy"]


def test_the_public_host_sends_the_policy_and_stays_scripted_without_live_access(tmp_path: Path) -> None:
    client = TestClient(create_public_app(tmp_path), base_url="http://testserver")

    page = client.get("/")

    assert "connect-src 'self'" in page.headers["content-security-policy"]
    assert "connect-src 'self'" in client.get("/health").headers["content-security-policy"]
    assert 'data-mode="live"' not in page.text
    assert client.post("/live/runs", headers=ORIGIN).status_code == 404


def test_public_replay_plays_the_latest_live_run_through_the_nine_steps(tmp_path: Path) -> None:
    provider = Provider(tmp_path)
    live = manager(tmp_path, provider)
    host = create_public_app(tmp_path / "host", live=live)
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    assert run_to_end(presenter)[-1][1]["plays_in_replay"] is True

    visitor = TestClient(host, follow_redirects=False)
    page = visitor.get(f"/?case_id={CASE0_ID}").text
    assert "Story replays a saved live run" in page
    assert "data-live-start" not in page and "Presenter passcode" in page
    assert visitor.post("/live/runs", headers=ORIGIN).status_code == 403
    sandbox = next(iter(host.pool._sandboxes.values())).app
    assert sandbox.state.runner.driver.name == "recorded-live-replay"
    for _ in range(8):
        _press(visitor)
    assert _current(visitor) == "Committed once"
    done = visitor.get(f"/api/cases/{CASE0_ID}").json()
    assert done["receipt"]["refund_cents"] == 4088
    host.pool.close_all()


def test_a_run_that_does_not_fit_the_story_is_saved_but_not_played_in_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path, propose=(KBD_WHITE_BACKLIGHT, THERM_GOOGLE))
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)

    finished = run_to_end(client)[-1][1]

    assert finished["replay_saved"] is True and finished["plays_in_replay"] is False
    assert len(list((tmp_path / "live" / "history").glob("*.replay.json"))) == 1
    assert not (tmp_path / "live" / "latest").exists()


def test_the_page_offers_live_only_where_the_server_can_run_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    visitor_page = client.get("/").text
    sign_in(client)
    presenter_page = client.get("/").text

    assert "data-live-login" in visitor_page and "data-live-start" not in visitor_page
    assert "data-live-start" in presenter_page and "nemotron-3.5-lightning-30b-a3b" in presenter_page
    assert NVIDIA_KEY_ENV not in presenter_page and CANARY not in presenter_page


def kept_workdirs(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    kept: list[Path] = []
    monkeypatch.setattr(live_runs.shutil, "rmtree", lambda path, **_: kept.append(Path(path)))
    return kept


def test_a_model_written_argument_in_a_successful_run_never_reaches_the_stream_the_replay_or_the_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream and saved replay show only strings the shop returned."""
    kept = kept_workdirs(monkeypatch)
    provider = Provider(tmp_path)
    injected = f"call-me-at-555-0100 {CANARY}"
    provider.script = provider.script[:3] + [("search_catalog", {"category": injected})] + provider.script[3:]
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)

    events = run_to_end(client)

    assert events[-1][0] == "finished"
    shown = [d for name, d in events if name == "step" and d.get("tool") == "search_catalog"]
    assert shown[0]["arguments"] == {"category": "<other>"}
    surfaces = [json.dumps(events)] + [p.read_text() for p in (tmp_path / "live").rglob("*.json")]
    for workdir in (p for p in kept if p.name.startswith("exr-live-")):
        surfaces.append(json.dumps(ExchangeStore(workdir / "exchange.db").get_trace_spans(CASE0_ID), default=str))
    assert len(surfaces) >= 3
    for surface in surfaces:
        assert "555-0100" not in surface and CANARY not in surface


def test_every_http_dispatch_counts_against_the_fourteen_call_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries count, so a run makes at most 14 provider requests. The cap comes from the factory a real server uses."""
    provider = Provider(tmp_path)
    answered = provider.__call__
    attempts: dict[int, int] = {}

    def two_rejections_per_call(request: httpx.Request) -> httpx.Response:
        index = (len(json.loads(request.content)["messages"]) - 2) // 2
        attempts[index] = attempts.get(index, 0) + 1
        if attempts[index] <= 2:
            provider.requests.append(request)
            return httpx.Response(429, text="Too many requests, slow down")
        return answered(request)

    monkeypatch.setenv(NVIDIA_KEY_ENV, CANARY)
    live = LiveRuns(tmp_path / "live", access="public", calls_per_minute=60000,
                    transport=httpx.MockTransport(two_rejections_per_call), retry_pauses=(0.0, 0.0))
    client = local_app(tmp_path, live, monkeypatch)

    events = run_to_end(client)

    assert events[-1][0] == "stopped" and events[-1][1]["reason"] == "model_error"
    assert len(provider.requests) == 14


def test_a_run_that_cannot_set_up_frees_the_slot_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure before the worker's cleanup must not leave the one run slot taken."""
    live = manager(tmp_path, Provider(tmp_path), access="public")
    client = local_app(tmp_path, live, monkeypatch)

    def no_space(**_: Any) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(live_runs.tempfile, "mkdtemp", no_space)
    events = run_to_end(client)
    assert events[-1][0] == "stopped" and events[-1][1]["reason"] == "failed" and "disk full" not in json.dumps(events)
    assert client.get("/live/status").json()["busy"] is False
    monkeypatch.undo()

    def no_thread(self: threading.Thread) -> None:
        raise RuntimeError("no threads")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    with pytest.raises(live_runs.LiveRefused) as refused:
        live.start("192.0.2.1", None)
    assert refused.value.status == 503 and refused.value.code == "not_started"
    assert live.page_state(None)["busy"] is False


def test_dispatches_stay_at_thirty_in_any_sixty_seconds_including_retries() -> None:
    """The ask: 30 model calls a minute. Dispatch times come from a fake clock the pacer and the client share."""
    from langchain_core.messages import HumanMessage

    now = [0.0]
    dispatched: list[float] = []

    def advance(seconds: float) -> None:
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        dispatched.append(now[0])
        if len(dispatched) == 40:
            return httpx.Response(429, text="Too many requests, slow down")
        return httpx.Response(200, json=completion("get_policy_rules", {}))

    chat = NvidiaChat(pacer=live_runs.RatePacer(MAX_CALLS_PER_MINUTE, clock=lambda: now[0], sleep=advance), api_key=CANARY,
                      transport=httpx.MockTransport(handler))
    for _ in range(90):
        chat.invoke([HumanMessage("hi")])

    assert len(dispatched) == 91, "the rejected call is retried once and counted"
    for at in dispatched:
        assert sum(1 for other in dispatched if at - 60.0 < other <= at) <= 30
    assert dispatched[-1] >= 150, "ninety paced calls take about three minutes"


def test_a_long_recorded_run_still_leaves_the_story_its_recovery_reads(tmp_path: Path) -> None:
    """Eleven recorded reads must not starve the scripted recovery of the shared 12-read budget."""
    provider = Provider(tmp_path)
    s = provider.script
    provider.script = s[:5] + [("search_catalog", {"category": KBD_NO_BACKLIGHT}),
                               ("search_catalog", {"category": THERM_GOOGLE}),
                               ("search_catalog", {"category": KBD_WHITE_BACKLIGHT}), s[3], s[4],
                               ("get_variant_availability", {"variant_id": KBD_NO_BACKLIGHT}), s[5]]
    host = create_public_app(tmp_path / "host", live=manager(tmp_path, provider))
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    finished = run_to_end(presenter)[-1][1]
    assert finished["model_calls"] == 12 and finished["plays_in_replay"] is True

    visitor = TestClient(host, follow_redirects=False)
    for _ in range(8):
        _press(visitor)

    assert _current(visitor) == "Committed once"
    assert visitor.get(f"/api/cases/{CASE0_ID}").json()["receipt"] is not None
    host.pool.close_all()


def test_a_run_that_corrects_its_order_lookup_still_reaches_the_receipt(tmp_path: Path) -> None:
    """The story plays the read of this case's order, not the first get_order the model happened to make."""
    provider = Provider(tmp_path)
    s = provider.script
    provider.script = [s[0], ("get_order", {"customer_id": CASE0_CUSTOMER_ID, "order_id": "#W0000000"}), *s[1:]]
    host = create_public_app(tmp_path / "host", live=manager(tmp_path, provider))
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    assert run_to_end(presenter)[-1][1]["plays_in_replay"] is True

    visitor = TestClient(host, follow_redirects=False)
    for _ in range(8):
        _press(visitor)

    assert _current(visitor) == "Committed once"
    assert visitor.get(f"/api/cases/{CASE0_ID}").json()["receipt"] is not None
    host.pool.close_all()


def test_a_catalog_lookup_before_the_order_read_still_replays_to_the_same_proposal(tmp_path: Path) -> None:
    """The read order is the model's; masking a valid early lookup must not break the saved run."""
    provider = Provider(tmp_path)
    s = provider.script
    provider.script = [s[3], s[4], s[0], s[1], s[2], s[5]]
    host = create_public_app(tmp_path / "host", live=manager(tmp_path, provider))
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    assert run_to_end(presenter)[-1][1]["plays_in_replay"] is True

    saved = json.loads((tmp_path / "live" / "latest" / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8"))
    assert "<other>" not in json.dumps(saved["actions"])
    visitor = TestClient(host, follow_redirects=False)
    for _ in range(8):
        _press(visitor)

    assert _current(visitor) == "Committed once"
    assert visitor.get(f"/api/cases/{CASE0_ID}").json()["receipt"]["refund_cents"] == 4088
    host.pool.close_all()


def test_a_generic_recorder_keeps_a_valid_category_the_request_supplied(tmp_path: Path) -> None:
    """Only the public demo's recorder restricts operands; the default one scrubs card and email text and keeps the rest."""
    from exchange_replay.agent.live import ReplayRecorder

    context = {"case_id": CASE0_ID, "customer_id": CASE0_CUSTOMER_ID, "order_id": CASE0_ORDER_ID}
    action = {"type": "tool", "name": "search_catalog", "arguments": {"category": "1656367028"}}
    generic = ReplayRecorder(tmp_path / "generic", provider="p", model="m")
    public = ReplayRecorder(tmp_path / "public", provider="p", model="m", permitted_operands=frozenset())

    for recorder in (generic, public):
        recorder.record(context, action, step=1, outcome="ok", usage={}, observations=[])

    saved = lambda name: json.loads((tmp_path / name / f"{CASE0_ID}.replay.json").read_text(encoding="utf-8"))["actions"][0]  # noqa: E731
    assert saved("generic")["arguments"] == {"category": "1656367028"}
    assert saved("public")["arguments"] == {"category": "<other>"}


def test_a_story_pins_the_saved_run_when_it_starts_and_a_sandbox_opened_earlier_still_plays_it(tmp_path: Path) -> None:
    """Pick one source per story, name it in the pill, and keep it after a newer run."""
    host = create_public_app(tmp_path / "host", live=manager(tmp_path, Provider(tmp_path)))
    early = TestClient(host, follow_redirects=False)
    assert "Scripted no-key replay" in early.get(f"/?case_id={CASE0_ID}").text
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    run_to_end(presenter)
    assert "Story replays a saved live run" in early.get(f"/?case_id={CASE0_ID}").text

    _press(early)
    sandbox = next(iter(host.pool._sandboxes.values())).app
    pinned = sandbox.state.runner.driver.source(CASE0_ID)
    run_to_end(presenter)

    assert pinned[0] == "live"
    assert sandbox.state.runner.driver.source(CASE0_ID) == pinned
    host.pool.close_all()


def test_the_latest_run_view_shows_a_run_the_story_cannot_play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The captain chose a separate latest-run view beside the guided story."""
    provider = Provider(tmp_path, propose=(KBD_WHITE_BACKLIGHT, THERM_GOOGLE))
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)
    assert client.get("/live/latest").status_code == 404

    run_to_end(client)
    latest = client.get("/live/latest").json()

    assert latest["outcome"] == "proposal_ready" and latest["fits_story"] is False
    assert len(latest["pairs"]) == 2 and "white" in latest["pairs"][0]["new"]
    assert latest["refund_cents"] == 4088
    assert [a["type"] for a in latest["actions"]] == ["tool"] * 5 + ["propose"]
    assert latest["actions"][5]["pairs"][0]["new_item_id"] == KBD_WHITE_BACKLIGHT
    assert 'data-mode="latest"' in client.get("/").text


def test_the_latest_run_is_always_the_newest_saved_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider(tmp_path)
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)
    run_to_end(client)
    first = client.get("/live/latest").json()
    provider.script[-1] = ("propose_exchange", {"pairs": [
        {"old_item_id": KBD_ORIGINAL, "new_item_id": KBD_WHITE_BACKLIGHT},
        {"old_item_id": THERM_ORIGINAL, "new_item_id": THERM_GOOGLE},
    ]})
    run_to_end(client)

    second = client.get("/live/latest").json()

    assert first["fits_story"] is True and second["fits_story"] is False
    assert second["saved_at"] >= first["saved_at"] and "white" in second["pairs"][0]["new"]


def test_the_latest_run_shows_the_outcome_the_server_reached_not_the_last_thing_the_model_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proposal the server refuses must not read as a success in the Latest run view."""
    provider = Provider(tmp_path, propose=(THERM_GOOGLE, KBD_NO_BACKLIGHT))
    client = local_app(tmp_path, manager(tmp_path, provider, access="public"), monkeypatch)

    finished = run_to_end(client)[-1][1]
    latest = client.get("/live/latest").json()

    assert finished["outcome"] == "manual_handoff"
    assert latest["outcome"] == "manual_handoff" and latest["pairs"] == [] and latest["refund_cents"] is None
    assert latest["actions"][-1]["type"] == "propose"


def test_page_state_reads_the_run_slot_once_while_a_worker_clears_it(tmp_path: Path) -> None:
    """The slot is emptied by the worker thread, so the page must not read it twice."""
    class ClearsAfterFirstRead(LiveRuns):
        reads = 0

        @property
        def _active(self) -> Any:
            type(self).reads += 1
            return live_runs.LiveRun(run_id="r1") if type(self).reads == 1 else None

        @_active.setter
        def _active(self, value: Any) -> None:
            pass

    state = ClearsAfterFirstRead(tmp_path, access="public").page_state(None)

    assert state["busy"] is True and state["active_run_id"] == "r1"


def test_dispatches_in_the_last_minute_count_retries_and_forget_old_ones() -> None:
    """The Live meter shows real provider dispatches in the current minute."""
    now = [0.0]
    pacer = live_runs.RatePacer(30, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    for _ in range(5):
        pacer.wait()
    assert pacer.dispatched_in_last_minute() == 5
    now[0] += 61
    assert pacer.dispatched_in_last_minute() == 0


def test_the_pacer_follows_a_clock_and_sleep_replaced_after_it_was_built(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tau2 runner's tests swap time.monotonic and time.sleep on the module after building a pacer."""
    import time

    now, slept = [100.0], []
    pacer = live_runs.RatePacer(2)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)))

    for _ in range(3):
        pacer.wait()

    assert slept == [30.0, 30.0], "two calls a minute are spaced 30 s apart on the replaced clock, not the real one"


def test_status_counts_provider_dispatches_in_the_last_minute_retries_included_and_lets_them_age_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Provider(tmp_path)
    answered = provider.__call__
    limited = {"done": False}

    def one_rejection(request: httpx.Request) -> httpx.Response:
        if not limited["done"]:
            limited["done"] = True
            return httpx.Response(429, text="Too many requests, slow down")
        return answered(request)

    now = [0.0]
    live = manager(tmp_path, provider, access="public")
    live._pacer = live_runs.RatePacer(60000, clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    live._chat_factory = lambda pacer: NvidiaChat(pacer=pacer, api_key=CANARY, transport=httpx.MockTransport(one_rejection),
                                                  retry_pauses=(0.0,))
    client = local_app(tmp_path, live, monkeypatch)

    run_to_end(client)
    assert client.get("/live/status").json()["calls_this_minute"] == 7, "six model calls and the one retry"
    now[0] += 61
    assert client.get("/live/status").json()["calls_this_minute"] == 0


def test_the_scripted_fallback_keeps_progress_unless_the_visitor_resets_and_the_choice_survives_a_reset(tmp_path: Path) -> None:
    host = create_public_app(tmp_path / "host", live=manager(tmp_path, Provider(tmp_path)))
    presenter = TestClient(host, base_url="http://testserver")
    sign_in(presenter)
    run_to_end(presenter)

    fresh = TestClient(host, follow_redirects=False, base_url="http://testserver")
    fresh.get(f"/?case_id={CASE0_ID}")
    assert fresh.post("/demo/scripted", headers=ORIGIN).json() == {"scripted": True}
    assert "Scripted no-key replay" in fresh.get(f"/?case_id={CASE0_ID}").text
    _press(fresh)
    mine = host.pool.get(fresh.cookies[SANDBOX_COOKIE]).app.state.runner.driver
    assert mine.source(CASE0_ID) == ("scripted", None)

    pinned = TestClient(host, follow_redirects=False, base_url="http://testserver")
    pinned.get(f"/?case_id={CASE0_ID}")
    _press(pinned)
    status_before = pinned.get(f"/api/cases/{CASE0_ID}").json()["case"]["status"]
    assert pinned.post("/demo/scripted", headers=ORIGIN).json() == {"scripted": False, "needs_reset": True}
    assert pinned.get(f"/api/cases/{CASE0_ID}").json()["case"]["status"] == status_before, "progress is kept without a reset"

    assert pinned.post("/demo/scripted", data={"reset": "1"}, headers=ORIGIN).json() == {"scripted": True}
    pinned.get(f"/?case_id={CASE0_ID}")
    _press(pinned)
    again = host.pool.get(pinned.cookies[SANDBOX_COOKIE]).app.state.runner.driver
    assert again.name == "scripted-no-key", "the new sandbox honors the choice instead of pinning the saved run"

    evicted = TestClient(host, follow_redirects=False, base_url="http://testserver")
    evicted.get(f"/?case_id={CASE0_ID}")
    host.pool.discard(evicted.cookies[SANDBOX_COOKIE])
    assert evicted.post("/demo/scripted", headers=ORIGIN).json() == {"scripted": True}
    evicted.get(f"/?case_id={CASE0_ID}")
    assert "Scripted no-key replay" in evicted.get(f"/?case_id={CASE0_ID}").text
    host.pool.close_all()


def test_a_local_app_offers_no_scripted_switch_it_cannot_perform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    sign_in(client)

    assert 'data-can-fallback="0"' in client.get("/").text
    assert client.post("/demo/scripted", headers=ORIGIN).status_code == 404


def test_local_api_docs_keep_their_own_assets_while_the_page_gets_the_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The page's policy must not break /docs, which loads assets from a CDN."""
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)

    assert "content-security-policy" not in client.get("/docs").headers
    assert "connect-src 'self'" in client.get("/").headers["content-security-policy"]


def _address_seen_through_the_image_proxy_setting(peer: str, forwarded: str) -> str:
    """The address the app reports for a request, run through Uvicorn with the trust list Dockerfile.demo ships."""
    import asyncio
    import re

    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    allowed = re.search(r"FORWARDED_ALLOW_IPS=([^\s\\]+)", (Path(__file__).parent.parent / "Dockerfile.demo").read_text())
    assert allowed
    seen: list[str] = []

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        seen.append(live_runs.client_ip(scope))

    scope = {"type": "http", "client": (peer, 1234), "scheme": "http", "headers": [(b"x-forwarded-for", forwarded.encode())]}
    asyncio.run(ProxyHeadersMiddleware(app, trusted_hosts=allowed.group(1))(scope, None, None))
    return seen[0]


def test_a_direct_caller_cannot_choose_its_address_but_the_host_proxy_is_believed() -> None:
    """Forwarded data counts only from the private-network peer the host's proxy connects from."""
    spoof = "6.6.6.6, 203.0.113.9"
    assert _address_seen_through_the_image_proxy_setting("192.0.2.1", spoof) == "192.0.2.1"
    assert _address_seen_through_the_image_proxy_setting("10.16.3.4", spoof) == "203.0.113.9"


def test_the_nvidia_model_comes_from_the_shared_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shared build_chat_model is the one model-selection path, and keeps the one-model allow-list."""
    from exchange_replay.agent.live import LiveConfigurationError, build_chat_model

    pacer = live_runs.RatePacer(30)
    monkeypatch.delenv(NVIDIA_KEY_ENV, raising=False)
    with pytest.raises(LiveConfigurationError, match="NOT RUN"):
        build_chat_model("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", pacer=pacer)
    monkeypatch.setenv(NVIDIA_KEY_ENV, CANARY)
    chat = build_chat_model("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", pacer=pacer, max_dispatches=14)
    assert isinstance(chat, NvidiaChat) and chat.pacer is pacer
    with pytest.raises(LiveConfigurationError):
        build_chat_model("nvidia", "meta/llama-3.1-405b-instruct", pacer=pacer)
    chat.close()


def test_a_local_app_does_not_promise_the_story_plays_the_latest_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel promises latest playback only where the story can pin a saved run."""
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    sign_in(client)

    page = client.get("/").text

    assert "The story plays the latest one" not in page and "Latest run button shows it" in page
