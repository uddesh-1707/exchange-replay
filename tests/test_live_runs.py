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
from exchange_replay.nvidia import NVIDIA_KEY_ENV, NvidiaChat
from exchange_replay.public_demo import create_public_app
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
        resp = client2.post("/live/runs", headers={**ORIGIN, "X-Forwarded-For": f"203.0.113.{visitor}"})
        assert resp.status_code == 202, resp.text
        stream(client2, resp.json()["run_id"])
    over = client2.post("/live/runs", headers={**ORIGIN, "X-Forwarded-For": "203.0.113.200"})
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


def test_calls_are_paced_at_thirty_a_minute_by_default(tmp_path: Path) -> None:
    assert LiveRuns(tmp_path, access="public")._pacer.rpm == 30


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
    for n in range(5):
        client.post("/live/login", data={"passcode": f"x{n}"}, headers={**ORIGIN, "X-Forwarded-For": "198.51.100.9"})

    ok = client.post("/live/login", data={"passcode": PASSCODE}, headers={**ORIGIN, "X-Forwarded-For": "198.51.100.10"})

    cookie = ok.headers["set-cookie"]
    assert ok.status_code == 200
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Max-Age=7200" in cookie
    assert client.get("/live/status").json()["presenter"] is True


def test_the_presenter_cookie_expires_after_two_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1_000_000.0]
    live = manager(tmp_path, Provider(tmp_path), clock=lambda: now[0])
    client = local_app(tmp_path, live, monkeypatch)
    sign_in(client)
    assert client.get("/live/status").json()["can_start"] is True

    now[0] += 2 * 60 * 60 + 1

    assert client.get("/live/status").json()["can_start"] is False
    assert client.post("/live/runs", headers=ORIGIN).status_code == 403


def test_a_visitor_without_the_cookie_cannot_read_a_runs_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = local_app(tmp_path, manager(tmp_path, Provider(tmp_path)), monkeypatch)
    sign_in(client)
    run_id = client.post("/live/runs", headers=ORIGIN).json()["run_id"]
    stream(client, run_id)  # lets the run end before the test does
    client.cookies.clear()

    assert client.get(f"/live/runs/{run_id}/events").status_code == 404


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
    assert 'data-live-toggle' not in page.text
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
    assert "Replay of the latest live run" in page
    assert "Run case 0 live" not in page and "Presenter passcode" in page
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
