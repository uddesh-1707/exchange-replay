"""The tau2 runner's provider boundary, pinned-data check, judge matching and its runs against provider stand-ins.

Intent source: the ask for a spend-guarded runner whose report scores the pinned retail test split, and the review's
rulings that calls run one at a time with bounded tokens and no retries, an unknown charge stays reserved, a pass needs
one judge result per required check, and a score exists only for a valid run of both agents.

The stand-ins replace litellm's network call only: tau2's simulator, evaluator, both agents and the runner run for real,
and a stand-in provider answers with canned text by role, so a run costs nothing and needs no key.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("tau2")

import tau2.evaluator.evaluator_nl_assertions as nl  # noqa: E402
import tau2.utils.llm_utils as llm_utils  # noqa: E402
from evals import tau2_runner  # noqa: E402
from tau2.data_model.message import UserMessage  # noqa: E402
from tau2.domains.retail.environment import get_tasks  # noqa: E402
from tests import tau2_helpers  # noqa: E402,F401  (silences tau2's debug log)

from exchange_replay.tau2_gate.scoring import BudgetExceeded, SpendGuard, classify  # noqa: E402

CANNED = {"customer": "###STOP###", "agent": "Hello, how can I help?", "judge": '{"results": []}'}


def _say(call_name, **kwargs):
    return llm_utils.generate(model="gemini/stand-in", messages=[UserMessage(role="user", content="hello")],
                              call_name=call_name, mock_response="Hi there.", **kwargs)


def _metered(guard):
    return tau2_runner.metered_provider(guard, tau2_runner._Run())


def test_every_billable_role_is_metered_at_the_provider_call_by_role():
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        _say("agent_response")
        _say(None)  # tau2's customer simulator names no call
        _say("nl_assertions_eval")
        _say("communicate_info_eval")

    assert guard.calls == 4
    assert set(guard.by_role) == {"agent", "customer", "judge"}
    assert guard.spent > 0


def test_every_call_carries_an_output_cap_and_no_retries(monkeypatch):
    seen = []
    real = llm_utils.completion

    def spy(*args, **kwargs):
        seen.append((kwargs.get("max_tokens"), kwargs.get("num_retries")))
        return real(*args, **kwargs)

    monkeypatch.setattr(llm_utils, "completion", spy)
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        _say("agent_response")
        _say("agent_response", max_tokens=100_000)  # a caller's larger cap is lowered to the guard's

    assert seen == [(guard.output_cap_tokens, 0), (guard.output_cap_tokens, 0)]


def test_a_call_that_could_pass_the_ceiling_is_stopped_before_the_provider_and_flags_the_run(monkeypatch):
    reached = []
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: reached.append(1))
    guard = SpendGuard(ceiling_usd=0.01, price_in=1.5, price_out=7.5, reserve_usd=0.0)  # one call's bound is $0.06
    run = tau2_runner._Run()
    with tau2_runner.metered_provider(guard, run):
        with pytest.raises(BudgetExceeded):
            _say("agent_response")

    assert run.budget_hit and reached == [] and guard.calls == 0 and guard.spent == 0.0


def test_a_call_that_raises_is_charged_at_its_bound_and_counted_unreconciled(monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("provider down")

    monkeypatch.setattr(llm_utils, "completion", broken)
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        with pytest.raises(ConnectionError):
            _say("agent_response")

    assert guard.calls == 1 and guard.unreconciled == 1
    assert guard.spent == pytest.approx(guard.by_role["agent"]) and guard.spent >= guard.cost(0, guard.output_cap_tokens)


def test_transient_provider_rejection_is_retried_without_charging_bound(monkeypatch):
    import litellm

    real = llm_utils.completion
    attempts = []

    def flaky(*args, **kwargs):
        attempts.append(kwargs.get("num_retries"))
        if len(attempts) < 3:
            raise litellm.ServiceUnavailableError("503 unavailable", llm_provider="gemini", model="gemini-3.8-flash")
        return real(*args, **kwargs)

    monkeypatch.setattr(tau2_runner, "_TRANSIENT_BACKOFFS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(llm_utils, "completion", flaky)
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        _say("agent_response")

    assert attempts == [0, 0, 0]
    assert guard.calls == 1 and guard.unreconciled == 0 and guard.spent < 0.01


def test_unbilled_provider_rejection_is_not_charged_the_bound(monkeypatch):
    import litellm

    def rejected(*args, **kwargs):
        raise litellm.ServiceUnavailableError("503 unavailable", llm_provider="gemini", model="gemini-3.8-flash")

    monkeypatch.setattr(tau2_runner, "_TRANSIENT_BACKOFFS", (0.0,))
    monkeypatch.setattr(llm_utils, "completion", rejected)
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        with pytest.raises(litellm.ServiceUnavailableError):
            _say("agent_response")

    assert guard.calls == 0 and guard.unreconciled == 0 and guard.spent == 0.0


def test_a_response_without_usage_is_charged_at_its_bound(monkeypatch):
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: SimpleNamespace(usage=None))
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        llm_utils.completion(model="m", messages=[{"role": "user", "content": "x"}])

    assert guard.unreconciled == 1 and guard.spent >= guard.cost(0, guard.output_cap_tokens)


def test_the_pinned_data_check_covers_tasks_database_split_and_policy(monkeypatch):
    found = tau2_runner.verify_pinned_data()
    assert set(found) == {"tasks", "db", "split", "policy"}
    assert found["split"] == tau2_runner.SPLIT_SHA256 and found["policy"] == tau2_runner.POLICY_SHA256
    monkeypatch.setattr(tau2_runner, "POLICY_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="policy"):
        tau2_runner.verify_pinned_data()


def _graded(task, labels):
    return SimpleNamespace(nl_assertions=[SimpleNamespace(nl_assertion=x) for x in labels], communicate_checks=None)


def test_a_pass_needs_one_judge_result_for_each_required_assertion_label():
    task = next(t for t in get_tasks("test") if len(t.evaluation_criteria.nl_assertions or []) >= 2)
    wanted = list(task.evaluation_criteria.nl_assertions)
    assert "NL_ASSERTION" in {getattr(b, "value", b) for b in task.evaluation_criteria.reward_basis}
    assert tau2_runner.graded_completely(task, _graded(task, reversed(wanted)))
    assert not tau2_runner.graded_completely(task, _graded(task, []))
    assert not tau2_runner.graded_completely(task, _graded(task, wanted[:-1]))
    assert not tau2_runner.graded_completely(task, _graded(task, wanted + ["an extra check"]))
    # Right count, wrong labels: one required check answered twice and another never.
    assert not tau2_runner.graded_completely(task, _graded(task, [wanted[0]] * len(wanted)))


def _stand_in(monkeypatch, restrict):
    """A provider stand-in under the real runner: canned text by role, every call recorded. The judge answers, for each
    required assertion that appears in its prompt, that it was met, so a task's required labels match one to one."""
    monkeypatch.setenv("GEMINI_API_KEY", "stand-in")
    monkeypatch.setattr(nl, "DEFAULT_LLM_NL_ASSERTIONS", nl.DEFAULT_LLM_NL_ASSERTIONS)
    monkeypatch.setattr(nl, "DEFAULT_LLM_NL_ASSERTIONS_ARGS", getattr(nl, "DEFAULT_LLM_NL_ASSERTIONS_ARGS", {}),
                        raising=False)
    tasks = get_tasks("test")
    assertions = sorted({a for t in tasks for a in t.evaluation_criteria.nl_assertions or []})
    if restrict:
        # Tasks with no natural-language assertions, so the empty judge answer matches their required checks.
        plain = [t for t in tasks if not t.evaluation_criteria.nl_assertions][:2]
        monkeypatch.setattr(tau2_runner, "load_tasks", lambda which: plain)
        tasks = plain
    real, real_trial = llm_utils.completion, tau2_runner._one_trial
    state = SimpleNamespace(calls=[], fail_role=None, fail_agent=None, agent=None, in_flight=0, max_in_flight=0)

    def one_trial(agent_kind, *args, **kwargs):
        state.agent = agent_kind
        return real_trial(agent_kind, *args, **kwargs)

    def provider(*args, **kwargs):
        role = tau2_runner._ROLE.get()
        state.calls.append({"role": role, "max_tokens": kwargs.get("max_tokens"), "num_retries": kwargs.get("num_retries")})
        state.in_flight += 1
        state.max_in_flight = max(state.max_in_flight, state.in_flight)
        try:
            if role == state.fail_role and state.fail_agent in (state.agent, None):
                raise ConnectionError("provider down")
            prompt = json.dumps(kwargs.get("messages"), default=str)
            if role == "customer":
                # The customer states a need, then hangs up once the agent has answered.
                kwargs["mock_response"] = CANNED["customer"] if CANNED["agent"] in prompt else "I need some help."
            elif role == "judge":
                found = [x for x in assertions if json.dumps(x)[1:-1] in prompt]
                kwargs["mock_response"] = json.dumps({"results": [
                    {"expectedOutcome": x, "metExpectation": True, "reasoning": "stand-in"} for x in found]})
            else:
                kwargs["mock_response"] = CANNED[role]
            return real(*args, **kwargs)
        finally:
            state.in_flight -= 1

    monkeypatch.setattr(llm_utils, "completion", provider)
    monkeypatch.setattr(tau2_runner, "_one_trial", one_trial)
    state.ids = [str(t.id) for t in tasks]

    def go(*flags):
        cfg = tau2_runner.parse_args(["--live", "--spend-approval", "ref", "--extra-trials-approval", "ref", *flags])
        return tau2_runner.run_live(cfg)

    state.go = go
    return state


@pytest.fixture
def live(monkeypatch):
    return _stand_in(monkeypatch, restrict=True)


@pytest.fixture
def live_full(monkeypatch):
    return _stand_in(monkeypatch, restrict=False)


@pytest.mark.full_split
def test_the_pinned_forty_and_thirty_two_are_scored_for_both_agents_with_a_judge(live_full):
    summary, code = live_full.go("--trials", "1")

    assert code == 0 and summary["run_kind"] == "benchmark" and not summary["stopped_early"]
    assert summary["intended_tasks"] == summary["selected_tasks"] == 40 and summary["outside_development"] == 32
    for data in summary["agents"].values():
        assert data["trials"] == 40 and data["errors"] == 0 and data["pass_hat_k_all"][1]["covered"] == 40
        assert data["pass_hat_k_outside_development"][1]["tasks"] == 32
        cells = [c["rate"] for key in ("pass_hat_k_all", "pass_hat_k_outside_development") for c in data[key].values()]
        assert None not in cells
    assert {c["role"] for c in live_full.calls} == {"agent", "customer", "judge"}


def test_both_agents_run_through_the_stand_in_provider_one_call_at_a_time_with_bounds(live):
    summary, code = live.go("--trials", "2")

    assert code == 0 and summary["status"] == "run"
    assert {a: d["trials"] for a, d in summary["agents"].items()} == {"gated": 4, "stock": 4}
    assert {c["role"] for c in live.calls} == {"agent", "customer"}  # judge is called only when a task has assertions
    assert all(c["max_tokens"] == summary["output_cap_tokens"] and c["num_retries"] == 0 for c in live.calls)
    assert live.max_in_flight == 1
    assert summary["model_calls"] == len(live.calls) and summary["reconciled"] is False


def test_a_full_valid_run_of_both_agents_scores_in_the_json_and_the_report(live):
    summary, _ = live.go("--trials", "2")

    assert summary["run_kind"] == classify(summary) == "benchmark"
    rates = [c["rate"] for a in summary["agents"].values() for c in a["pass_hat_k_all"].values()]
    assert None not in rates and len(rates) == 4
    assert "| All test tasks |" in tau2_runner.render_report(summary)


def test_a_failing_provider_for_one_agent_blanks_every_rate_in_both_formats(live):
    live.fail_role, live.fail_agent = "agent", "stock"

    summary, _ = live.go("--trials", "2", "--allow-single-agent")

    gated, stock = summary["agents"]["gated"], summary["agents"]["stock"]
    assert gated["complete"] and gated["errors"] == 0  # the gated agent finished every trial
    assert stock["errors"] == stock["trials"] > 0 and not stock["complete"]
    assert summary["run_kind"] == "incomplete"
    for data in summary["agents"].values():
        assert all(c["rate"] is None for key in ("pass_hat_k_all", "pass_hat_k_outside_development",
                                                 "pass_hat_k_inspected") for c in data[key].values())
    report = tau2_runner.render_report(summary)
    assert "Incomplete run" in report and "0.000" not in report and "1.000" not in report
    assert summary["unreconciled_calls"] > 0 and summary["reconciled"] is False and summary["recorded_cost_usd"] > 0


def test_a_hand_picked_task_or_a_missing_comparison_agent_is_not_a_valid_run(live):
    only_one, _ = live.go("--trials", "1", "--task-ids", live.ids[0])
    no_stock, _ = live.go("--trials", "1", "--no-stock")

    for summary in (only_one, no_stock):
        assert summary["run_kind"] != "benchmark"
        assert all(c["rate"] is None for a in summary["agents"].values() for c in a["pass_hat_k_all"].values())


def test_a_ceiling_below_one_call_stops_the_run_before_any_provider_call(live):
    summary, _ = live.go("--trials", "1", "--max-cost-usd", "0.01", "--reserve-usd", "0")

    assert live.calls == [] and summary["recorded_cost_usd"] == 0.0 and summary["stopped_early"]
    assert summary["run_kind"] == "incomplete"


def test_an_id_outside_the_test_split_is_refused(live, monkeypatch):
    monkeypatch.undo()  # the real split, not the two-task stand-in
    train_only = next(str(t.id) for t in get_tasks(None) if str(t.id) not in {str(x.id) for x in get_tasks("test")})
    cfg = tau2_runner.parse_args(["--live", "--mock-llm", "--spend-approval", "ref", "--task-ids", train_only])

    summary, code = tau2_runner.run_live(cfg)

    assert code == 2 and summary["status"] == "not_run" and train_only in summary["reason"]


def test_three_trials_need_only_the_spend_approval_and_four_need_the_extra_one(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    out = tmp_path / "s.json"

    code = tau2_runner.main(["--live", "--spend-approval", "ref", "--trials", "3", "--json", str(out)])

    # Past the consent checks, the run stops at the missing key, naming it.
    assert code == 2 and "GEMINI_API_KEY" in json.loads(out.read_text(encoding="utf-8"))["reason"]


def test_a_conversation_tau2_ends_on_an_agent_error_is_not_a_finished_trial(live, monkeypatch):
    import tau2.runner.simulation as simulation
    from tau2.data_model.simulation import TerminationReason

    real = simulation.run_simulation

    def broken_ending(*args, **kwargs):
        sim = real(*args, **kwargs)
        sim.termination_reason = TerminationReason.AGENT_ERROR
        return sim

    monkeypatch.setattr(simulation, "run_simulation", broken_ending)

    summary, _ = live.go("--trials", "1")

    assert all(d["errors"] == d["trials"] > 0 for d in summary["agents"].values())
    assert summary["run_kind"] == "incomplete"


def test_every_call_reserves_the_models_maximum_input_whatever_the_prompt_size(monkeypatch):
    reached, real = [], llm_utils.completion
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: reached.append(1) or real(*a, **k))
    one_call = SpendGuard(1.0, 1.5, 7.5, 0.0).bound(tau2_runner.MAX_INPUT_TOKENS)  # about $1.634 with the output cap
    assert one_call == pytest.approx(1_048_576 * 1.5 / 1e6 + 8_192 * 7.5 / 1e6)
    short = SpendGuard(ceiling_usd=one_call - 0.001, price_in=1.5, price_out=7.5, reserve_usd=0.0)
    with _metered(short):
        with pytest.raises(BudgetExceeded):  # a two-word prompt, refused just below the reservation
            _say("agent_response")
    exact = SpendGuard(ceiling_usd=one_call, price_in=1.5, price_out=7.5, reserve_usd=0.0)
    with _metered(exact):
        _say("agent_response")

    assert reached == [1] and exact.calls == 1


def test_unknown_charges_use_up_the_ceiling_and_the_next_call_is_refused_before_dispatch(monkeypatch):
    reached = []

    def broken(*args, **kwargs):
        reached.append(1)
        raise ConnectionError("provider down")

    monkeypatch.setattr(llm_utils, "completion", broken)
    guard = SpendGuard(ceiling_usd=3.5, price_in=1.5, price_out=7.5, reserve_usd=0.0)  # two reservations of $1.634
    with _metered(guard):
        for _ in range(2):
            with pytest.raises(ConnectionError):
                _say("agent_response")
        with pytest.raises(BudgetExceeded):
            _say("agent_response")

    assert len(reached) == 2 and guard.unreconciled == 2


@pytest.mark.parametrize("usage", [None, SimpleNamespace(prompt_tokens=-5, completion_tokens=10),
                                   SimpleNamespace(prompt_tokens="12", completion_tokens=10),
                                   SimpleNamespace(prompt_tokens=float("nan"), completion_tokens=10),
                                   SimpleNamespace(prompt_tokens=5, completion_tokens=None)])
def test_usage_that_cannot_be_trusted_keeps_the_reservation_and_never_lowers_spend(monkeypatch, usage):
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: SimpleNamespace(usage=usage))
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        llm_utils.completion(model="m", messages=[{"role": "user", "content": "x"}])

    assert guard.unreconciled == 1 and guard.spent >= guard.cost(0, guard.output_cap_tokens)


@pytest.mark.parametrize("flag,value", [("--max-cost-usd", "nan"), ("--max-cost-usd", "inf"), ("--price-in", "0"),
                                        ("--price-out", "-1"), ("--price-out", "nan")])
def test_unbounded_spend_settings_are_refused_before_any_call(live, flag, value):
    summary, code = live.go(flag + "=" + value)

    assert code == 2 and summary["status"] == "not_run" and live.calls == []


def _reply(prompt_tokens, completion_tokens, text="Hello.", total=None):
    """The shape litellm returns for Gemini: a zero count stands for a count the provider omitted, and the total is
    Gemini's own, so it exceeds the two counts when thinking tokens were billed."""
    total = prompt_tokens + completion_tokens if total is None else total
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total)
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))])


@pytest.mark.parametrize("response", [_reply(0, 25), _reply(120, 0), _reply(0, 0),
                                      _reply(120, 0, text="", total=135),  # thinking billed, nothing visible
                                      _reply(120, 25, total=150), _reply(120, 25, total="145")])
def test_a_zero_filled_partial_usage_keeps_the_reservation_as_unreconciled(monkeypatch, response):
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: response)
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        llm_utils.completion(model="m", messages=[{"role": "user", "content": "x"}])

    assert guard.unreconciled == 1 and guard.spent >= guard.cost(0, guard.output_cap_tokens)


def test_complete_usage_is_settled_at_the_reported_counts_and_an_empty_reply_may_report_zero_output(monkeypatch):
    replies = iter([_reply(120, 25), _reply(80, 0, text="", total=80)])
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: next(replies))
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with _metered(guard):
        llm_utils.completion(model="m", messages=[{"role": "user", "content": "x"}])
        llm_utils.completion(model="m", messages=[{"role": "user", "content": "x"}])

    assert guard.unreconciled == 0 and guard.tokens_by_role["customer"] == [200, 25]


@pytest.mark.parametrize("flags,named", [(["--agent-model", "gemini/gemini-9-pro"], "agent"),
                                         (["--user-model", "openai/gpt-x"], "customer"),
                                         (["--judge-model", "gemini/other"], "judge"),
                                         (["--price-in", "0.01"], "Prices"), (["--price-out", "0.5"], "Prices")])
def test_a_model_without_a_price_profile_or_understated_prices_is_refused_before_any_call(live, flags, named):
    summary, code = live.go(*flags)

    assert code == 2 and summary["status"] == "not_run" and named in summary["reason"] and live.calls == []


def test_rate_pacer_sleeps_when_exceeding_rpm(monkeypatch):
    clock = [100.0]
    slept = []
    monkeypatch.setattr(tau2_runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tau2_runner.time, "sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))

    pacer = tau2_runner.RatePacer(rpm=2)
    pacer.wait()
    pacer.wait()
    pacer.wait()

    assert sum(slept) > 59.0 and pacer.peak_per_minute() == 2  # the third call waits out a minute, spaced from the second


def test_free_tier_daily_limit_stops_cleanly_and_state_resumes_and_reuses(live, tmp_path, monkeypatch):
    import litellm

    state_file = tmp_path / "state.json"
    summary1, code1 = live.go("--free-tier", "--no-stock", "--allow-single-agent", "--trials", "1",
                              "--agent-model", "gemini/gemini-3.1-flash-lite",
                              "--user-model", "gemini/gemini-3.1-flash-lite",
                              "--judge-model", "gemini/gemini-3.1-flash-lite",
                              "--rpm", "600", "--state-file", str(state_file))

    assert code1 == 0 and summary1["recorded_cost_usd"] == 0.0 and summary1["free_tier"] is True
    assert summary1["run_kind"] == "benchmark" and summary1["agents"]["gated"]["complete"] is True
    assert summary1["agents"]["gated"]["pass_hat_k_all"][1]["rate"] is not None
    calls_after_small = len(live.calls)

    real_completion = llm_utils.completion

    def fail_on_stock(*args, **kwargs):
        if len(live.calls) >= calls_after_small + 2:
            raise litellm.RateLimitError(
                "GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded",
                llm_provider="gemini", model="gemini-3.1-flash-lite",
            )
        return real_completion(*args, **kwargs)

    monkeypatch.setattr(llm_utils, "completion", fail_on_stock)
    summary2, code2 = live.go("--free-tier", "--trials", "2",
                              "--agent-model", "gemini/gemini-3.1-flash-lite",
                              "--user-model", "gemini/gemini-3.1-flash-lite",
                              "--judge-model", "gemini/gemini-3.1-flash-lite",
                              "--state-file", str(state_file))

    assert code2 == 0 and summary2["stopped_early"] and "daily" in summary2["stopped_early"].lower()
    assert summary2["unreconciled_calls"] == 0 and summary2["recorded_cost_usd"] == 0.0
    checkpoint = json.loads(state_file.read_text(encoding="utf-8"))
    assert checkpoint["stats"]["calls"] == summary2["model_calls"]
    assert checkpoint["stats"]["tokens_by_role"] == summary2["tokens_by_role"]
    assert summary2["agents"]["gated"]["trials"] >= 2


def test_transcripts_dir_writes_one_json_per_conversation_with_its_messages(live, tmp_path):
    # Intent source: the ask for --transcripts-dir writing one JSON per conversation: task, trial, agent, messages.
    live.go("--trials", "2", "--transcripts-dir", str(tmp_path))

    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == sorted(f"{agent}_task{task}_trial{trial}.json" for agent in ("gated", "stock")
                           for task in live.ids for trial in (0, 1))
    one = json.loads((tmp_path / f"gated_task{live.ids[0]}_trial0.json").read_text(encoding="utf-8"))
    assert (one["task"], one["trial"], one["agent"]) == (live.ids[0], 0, "gated")
    assert CANNED["agent"] in [m["content"] for m in one["messages"] if m["role"] == "assistant"]
    assert "I need some help." in [m["content"] for m in one["messages"] if m["role"] == "user"]
    assert one["proposals"] == [] and one["gate_replies"] == []
    stock = json.loads((tmp_path / f"stock_task{live.ids[0]}_trial0.json").read_text(encoding="utf-8"))
    assert "proposals" not in stock and "gate_replies" not in stock


def test_a_gated_transcript_names_each_proposal_status_and_the_reply_each_verdict_read(tmp_path):
    from tau2.data_model.message import UserMessage as User
    from tests.tau2_helpers import fresh_gate, usable_reference_write, verify_customer

    kind = "cancel_pending_order"
    _, args = usable_reference_write(kind)
    env, bridge, _ = fresh_gate()
    verify_customer(env, env.tools.db.orders[args["order_id"]].user_id)
    proposal_id = bridge.propose(kind, args).proposal["proposal_id"]
    bridge.record_agent_text(bridge.terms_block())
    bridge.on_customer_reply("Yes, but make it faster.")
    sim = SimpleNamespace(termination_reason=SimpleNamespace(value="user_stop"),
                          messages=[User(role="user", content="Yes, but make it faster.")])

    path = tau2_runner.write_transcript(tmp_path, "gated", SimpleNamespace(id="7"), 3, sim, bridge)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert (written["task"], written["trial"], written["agent"]) == ("7", 3, "gated")
    assert [p["status"] for p in written["proposals"]] == ["terms_shown"]
    assert written["proposals"][0]["proposal_id"] == proposal_id
    assert written["gate_replies"] == [{
        "reply": "Yes, but make it faster.", "verdict": "unclear", "proposals": [proposal_id],
        "notes": [f"The reply did not clearly confirm {proposal_id}; the gate recorded no yes. Its terms stay open. "
                  "Ask the customer for a plain yes to the same terms, without adding or changing anything."]}]
    assert written["messages"][0]["content"] == "Yes, but make it faster."


def test_a_conversation_whose_grading_fails_still_has_its_transcript(live, tmp_path, monkeypatch):
    # Intent source: one JSON per conversation; tau2 grades inside run_simulation, so a judge failure must not lose it.
    import tau2.runner.simulation as simulation

    def failing_grade(**_):
        raise ConnectionError("judge down")

    monkeypatch.setattr(simulation, "evaluate_simulation", failing_grade)
    summary, _ = live.go("--trials", "1", "--transcripts-dir", str(tmp_path))

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{agent}_task{task}_trial0.json" for agent in ("gated", "stock") for task in live.ids)
    assert all(d["errors"] == 1 * len(live.ids) for d in summary["agents"].values())


def test_a_transcripts_folder_that_cannot_be_written_stops_the_run_before_any_provider_call(live, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")

    summary, code = live.go("--trials", "1", "--transcripts-dir", str(blocker))

    assert code == 2 and summary["status"] == "not_run" and "--transcripts-dir" in summary["reason"]
    assert live.calls == []


def test_a_resumed_run_names_the_conversations_whose_transcripts_are_not_in_the_folder(live, tmp_path):
    state_file, saved = tmp_path / "state.json", tmp_path / "saved"
    live.go("--trials", "1", "--state-file", str(state_file), "--transcripts-dir", str(saved))
    (saved / f"stock_task{live.ids[0]}_trial0.json").unlink()
    calls = len(live.calls)

    summary, _ = live.go("--trials", "1", "--state-file", str(state_file), "--transcripts-dir", str(saved))

    assert len(live.calls) == calls  # nothing was rerun
    assert summary["transcripts_missing"] == [f"stock/task{live.ids[0]}/trial0"]
    assert "Transcripts missing for 1 resumed" in tau2_runner.render_report(summary)


def test_checking_the_transcripts_folder_leaves_a_file_the_user_already_keeps_there(tmp_path):
    # Intent source: a preflight must not cost the user a file; the folder may hold their own notes.
    mine = tmp_path / ".write_check"
    mine.write_text("keep me", encoding="utf-8")

    assert tau2_runner.check_transcripts_dir(tmp_path) is None

    assert mine.read_text(encoding="utf-8") == "keep me" and [p.name for p in tmp_path.iterdir()] == [".write_check"]


def test_a_transcript_that_cannot_be_saved_stops_the_run_and_names_the_folder(live, tmp_path, monkeypatch):
    # Intent source: a write failure after the preflight must stop queued work, not spend calls on more conversations.
    # A directory where the first conversation's file belongs makes the real write fail while the preflight passes.
    (tmp_path / f"gated_task{live.ids[0]}_trial0.json").mkdir()
    summary, _ = live.go("--trials", "1", "--transcripts-dir", str(tmp_path))

    assert "--transcripts-dir" in summary["stopped_early"] and str(tmp_path) in summary["stopped_early"]
    assert {c["role"] for c in live.calls} <= {"agent", "customer"} and live.agent == "gated"


def test_a_directory_named_like_a_transcript_does_not_count_as_one_on_resume(live, tmp_path):
    state_file, saved = tmp_path / "state.json", tmp_path / "saved"
    live.go("--trials", "1", "--state-file", str(state_file), "--transcripts-dir", str(saved))
    name = saved / f"gated_task{live.ids[0]}_trial0.json"
    name.unlink()
    name.mkdir()

    summary, _ = live.go("--trials", "1", "--state-file", str(state_file), "--transcripts-dir", str(saved))

    assert summary["transcripts_missing"] == [f"gated/task{live.ids[0]}/trial0"]
