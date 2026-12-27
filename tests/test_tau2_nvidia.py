"""The tau2 runner on NVIDIA's free catalog with parallel workers.

Intent source: the captain's asks for an NVIDIA free-catalog run: one model for the agent, the customer and the judge,
a key in its own variable, at most 40 requests a minute in total, and "parallelism, not sequential testing" with 429
backoff and safe checkpoints.

Like test_tau2_runner.py, a provider stand-in replaces litellm's network call only; the runner, tau2's simulator and
both agents run for real.
"""

from __future__ import annotations

import json
import sys
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("tau2")

import tau2.utils.llm_utils as llm_utils  # noqa: E402
from evals import tau2_runner  # noqa: E402
from tests.test_tau2_runner import _stand_in  # noqa: E402

from exchange_replay.tau2_gate.scoring import BudgetExceeded, SpendGuard  # noqa: E402

NVIDIA_MODEL = "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b"
FLAGS = ["--free-tier", "--no-stock", "--allow-single-agent", "--trials", "1", "--rpm", "40",
         "--agent-model", NVIDIA_MODEL, "--user-model", NVIDIA_MODEL, "--judge-model", NVIDIA_MODEL]


@pytest.fixture
def live(monkeypatch):
    run = _stand_in(monkeypatch, restrict=True)
    monkeypatch.setattr(tau2_runner, "NVIDIA_MODELS", {NVIDIA_MODEL})
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "stand-in")
    monkeypatch.setattr(tau2_runner.time, "sleep", lambda s: None)  # the pacer schedules; the test does not wait
    return run


def test_the_nvidia_key_has_its_own_variable_and_a_gemini_key_does_not_stand_in_for_it(live, monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "a-gemini-key")

    summary, code = live.go(*FLAGS)

    assert code == 2 and summary["status"] == "not_run" and "NVIDIA_NIM_API_KEY" in summary["reason"]
    assert live.calls == []


@pytest.mark.parametrize("flags,words", [
    (["--judge-model", "gemini/gemini-3.1-flash-lite"], "NVIDIA catalog"),
    (["--rpm", "41"], "at most 40"),
    (["--rpm", "0"], "at most 40"),
])
def test_an_nvidia_run_never_reaches_another_provider_or_goes_above_forty_requests_a_minute(live, flags, words):
    summary, code = live.go(*FLAGS, *flags)  # a later flag replaces the earlier one

    assert code == 2 and summary["status"] == "not_run" and words in summary["reason"]
    assert live.calls == []


QWEN = "nvidia_nim/qwen/qwen4-35b-a3b"
GEMMA = "nvidia_nim/google/gemma-3-12b-it"


def test_each_role_of_an_nvidia_run_may_use_its_own_catalog_model(live, monkeypatch):
    """Intent: the multi-model benchmark scores other agent models against one customer and one outside judge."""
    monkeypatch.setattr(tau2_runner, "NVIDIA_MODELS", {NVIDIA_MODEL, QWEN, GEMMA})

    summary, code = live.go(*FLAGS, "--agent-model", QWEN, "--judge-model", GEMMA)

    assert code == 0 and summary["models"] == {"agent": QWEN, "user": NVIDIA_MODEL, "judge": GEMMA}


def test_an_independent_judge_must_come_from_another_family_than_the_agent(live, monkeypatch):
    same_family = "nvidia_nim/nvidia/nemotron-3.5-bolt-e4b"
    monkeypatch.setattr(tau2_runner, "NVIDIA_MODELS", {NVIDIA_MODEL, QWEN, GEMMA, same_family})

    refused, code = live.go(*FLAGS, "--independent-judge", "--judge-model", same_family)
    allowed, allowed_code = live.go(*FLAGS, "--independent-judge", "--agent-model", QWEN, "--judge-model", NVIDIA_MODEL)

    assert code == 2 and "different family" in refused["reason"] and "nvidia" in refused["reason"]
    assert allowed["status"] == "run" and allowed_code == 0


def test_a_model_outside_the_nvidia_allowlist_is_refused(live, monkeypatch):
    monkeypatch.setattr(tau2_runner, "NVIDIA_MODELS", set())

    summary, code = live.go(*FLAGS)

    assert code == 2 and "allowlist" in summary["reason"] and live.calls == []


def test_workers_run_conversations_at_once_and_score_what_one_worker_scores(live):
    one, _ = live.go(*FLAGS, "--workers", "1")
    assert live.max_in_flight == 1
    live.max_in_flight = 0

    four, code = live.go(*FLAGS, "--workers", "4")

    assert code == 0 and four["workers"] == 4
    assert four["agents"]["gated"]["trials"] == one["agents"]["gated"]["trials"] == len(live.ids)
    assert four["agents"]["gated"]["pass_hat_k_all"] == one["agents"]["gated"]["pass_hat_k_all"]
    assert four["model_calls"] == one["model_calls"] and four["recorded_cost_usd"] == 0.0


def test_the_report_names_the_workers_and_the_rates_the_account_saw(live):
    summary, _ = live.go(*FLAGS, "--workers", "3")

    assert summary["calls_this_run"] == len(live.calls) == summary["model_calls"]
    assert 0 < summary["peak_rpm"] <= 40 and summary["average_rpm"] > 0
    assert "3 workers" in tau2_runner.render_report(summary)


def test_the_pacer_never_schedules_more_than_its_limit_in_any_minute_across_threads(monkeypatch):
    monkeypatch.setattr(tau2_runner.time, "sleep", lambda s: None)
    pacer = tau2_runner.RatePacer(rpm=7)
    threads = [threading.Thread(target=lambda: [pacer.wait() for _ in range(10)]) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    times = pacer.schedule
    assert len(times) == 80 and times == sorted(times)
    assert all(times[i + 7] - times[i] >= 60.0 - 1e-6 for i in range(len(times) - 7))
    assert pacer.peak_per_minute() == 7
    assert all(b - a >= 60.0 / 7 - 1e-6 for a, b in zip(times, times[1:]))  # spread out, never a burst


def test_a_rate_limit_answer_from_one_worker_holds_back_the_next_dispatch_of_every_worker(monkeypatch):
    import litellm

    clock = [1000.0]
    monkeypatch.setattr(tau2_runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tau2_runner.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(tau2_runner, "_TRANSIENT_BACKOFFS", (10.0,))
    monkeypatch.setattr(tau2_runner.random, "uniform", lambda a, b: 1.0)
    answers = [litellm.RateLimitError("429 slow down", llm_provider="nvidia_nim", model="m"), None]
    dispatched = []

    def provider(*args, **kwargs):
        dispatched.append(clock[0])
        err = answers.pop(0)
        if err:
            raise err
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7))

    monkeypatch.setattr(llm_utils, "completion", provider)
    pacer = tau2_runner.RatePacer(rpm=40)
    guard = SpendGuard(ceiling_usd=1.0, price_in=0.0, price_out=0.0, reserve_usd=0.0, free_tier=True)
    with tau2_runner.metered_provider(guard, tau2_runner._Run(), pacer=pacer):
        llm_utils.completion(model="m", messages=[])

    assert dispatched[1] - dispatched[0] >= 10.0  # the retry waited the 10 s backoff, through the shared pacer
    assert guard.calls == 1 and guard.spent == 0.0


def test_one_workers_budget_stop_is_not_seen_by_another_workers_trial(monkeypatch):
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: None)
    guard = SpendGuard(ceiling_usd=0.01, price_in=1.5, price_out=7.5, reserve_usd=0.0)  # one call's bound is $0.06
    seen = {}
    both_ready = threading.Barrier(2)

    def worker(name, call):
        mine = tau2_runner._Run()
        token = tau2_runner._RUN.set(mine)
        try:
            both_ready.wait()
            try:
                call()
            except BudgetExceeded:
                pass
            seen[name] = mine.budget_hit
        finally:
            tau2_runner._RUN.reset(token)

    fallback = tau2_runner._Run()
    with tau2_runner.metered_provider(guard, fallback):
        a = threading.Thread(target=worker, args=("refused", lambda: llm_utils.completion(model="m", messages=[])))
        b = threading.Thread(target=worker, args=("idle", lambda: None))
        a.start(), b.start(), a.join(), b.join()

    assert seen == {"refused": True, "idle": False} and fallback.budget_hit is False


def test_the_spend_totals_stay_exact_when_workers_settle_calls_at_the_same_time():
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.0)
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=lambda: [guard.settle_call("agent", 3, 2) for _ in range(2000)])
                   for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        sys.setswitchinterval(previous)

    assert guard.calls == 16000 and guard.tokens_by_role["agent"] == [48000, 32000]


def test_checkpoints_written_during_a_parallel_run_resume_with_no_repeated_conversation(live, tmp_path):
    state = tmp_path / "state.json"

    first, _ = live.go(*FLAGS, "--workers", "4", "--state-file", str(state))
    saved = json.loads(state.read_text(encoding="utf-8"))
    calls_after_first = len(live.calls)
    second, _ = live.go(*FLAGS, "--workers", "4", "--state-file", str(state))

    keys = {(t["agent"], t["task_id"], t["trial"]) for t in saved["trials"]}
    assert len(saved["trials"]) == len(keys) == len(live.ids) == first["agents"]["gated"]["trials"]
    assert saved["stats"]["calls"] == first["model_calls"]
    assert len(live.calls) == calls_after_first and second["agents"]["gated"]["trials"] == len(live.ids)
    assert not list(tmp_path.glob("*.tmp"))


def test_a_daily_limit_seen_by_one_worker_stops_every_worker_from_starting_a_conversation(live, tmp_path, monkeypatch):
    import litellm

    real, wrapped = llm_utils.completion, tau2_runner._one_trial
    calls, conversations = [], []

    def begin(*args, **kwargs):
        conversations.append(1)
        return wrapped(*args, **kwargs)

    def limited(*args, **kwargs):
        calls.append(1)
        if len(calls) > 3:
            raise litellm.RateLimitError("requests per day exceeded", llm_provider="nvidia_nim", model="m")
        return real(*args, **kwargs)

    monkeypatch.setattr(llm_utils, "completion", limited)
    monkeypatch.setattr(tau2_runner, "_one_trial", begin)
    summary, code = live.go(*FLAGS, "--trials", "3", "--workers", "2", "--state-file", str(tmp_path / "s.json"))

    gated = summary["agents"]["gated"]
    assert code == 0 and "daily" in summary["stopped_early"]
    assert 1 <= gated["errors"] <= 2  # only conversations already running when the limit was seen can end on it
    assert len(conversations) == gated["trials"] < 3 * len(live.ids)


def test_the_stock_agents_writes_are_counted_as_skipping_consent():
    """Intent: the benchmark reports writes that skipped consent; a stock write has no yes behind it."""
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage

    messages = [
        UserMessage(role="user", content="cancel #W1"),
        AssistantMessage(role="assistant", tool_calls=[ToolCall(id="1", name="get_order_details", arguments={}),
                                                       ToolCall(id="2", name="cancel_pending_order", arguments={})]),
        AssistantMessage(role="assistant", tool_calls=[ToolCall(id="3", name="modify_user_address", arguments={})]),
    ]

    assert tau2_runner.ungated_writes(messages) == 2
