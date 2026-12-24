"""pass^k scoring, the spend guard and the runner's NOT RUN behavior for the tau2 retail score.

Intent source: the ask for a spend-guarded runner and a report with pass^1 to pass^k on the 40 test tasks and on the
32 outside the original development set, printing NOT RUN and calling no model without the spend flag; and the review's
rulings that the ceiling bounds calls in flight and that a partial or canned run is never reported as the split score.
"""

from __future__ import annotations

import json

import pytest

from evals import tau2_runner
from exchange_replay.tau2_gate.scoring import (
    AGENT_GATED,
    NOT_FINISHED,
    BudgetExceeded,
    SpendGuard,
    Trial,
    classify,
    pass_hat_k,
    per_action_counts,
    render_report,
    summarize,
)


def _t(task, n, ok, agent=AGENT_GATED, tokens=(0, 0, 0, 0)):
    return Trial(agent, task, n, ok, 1.0 if ok else 0.0, "user_stop", None, *tokens)


def test_pass_hat_k_matches_the_definition_for_three_passes_in_four_trials():
    # C(3,k) / C(4,k): 3/4, 3/6, 1/4, 0/1
    results = {"a": [True, True, False, True]}
    assert [pass_hat_k(results, k) for k in (1, 2, 3, 4)] == [0.75, 0.5, 0.25, 0.0]


def test_pass_hat_k_averages_over_tasks_and_is_none_without_enough_trials():
    results = {"a": [True, True], "b": [True, False]}
    assert pass_hat_k(results, 1) == 0.75
    assert pass_hat_k(results, 2) == 0.5
    assert pass_hat_k(results, 3) is None


def test_pass_hat_k_agrees_with_tau2():
    tau2_metrics = pytest.importorskip("tau2.metrics.agent_metrics")
    for passes in range(5):
        for k in range(1, 5):
            expected = tau2_metrics.pass_hat_k(4, passes, k)
            assert pass_hat_k({"a": [True] * passes + [False] * (4 - passes)}, k) == pytest.approx(expected)


def test_summary_scores_tasks_outside_the_development_set_apart_from_the_inspected_ones():
    test_ids = ["9", "5", "12"]
    trials = [_t("9", 0, False), _t("9", 1, False), _t("5", 0, True), _t("5", 1, True), _t("12", 0, True), _t("12", 1, False)]
    out = summarize(trials, test_ids=test_ids, outside_dev_ids={"5", "12"}, inspected_ids={"9"}, write_kinds={},
                    k_max=2)[AGENT_GATED]
    assert out["pass_hat_k_all"][1]["rate"] == round((0 + 1 + 0.5) / 3, 4)
    assert out["pass_hat_k_outside_development"][1] == {"rate": 0.75, "tasks": 2, "covered": 2}
    assert out["pass_hat_k_outside_development"][2] == {"rate": 0.5, "tasks": 2, "covered": 2}
    assert out["pass_hat_k_inspected"][1] == {"rate": 0.0, "tasks": 1, "covered": 1}


def test_a_task_with_no_finished_trial_leaves_pass_k_unreported_rather_than_dropping_the_task():
    trials = [_t("5", 0, True), _t("5", 1, True), Trial(AGENT_GATED, "12", 0, False, 0.0, "budget", NOT_FINISHED)]
    out = summarize(trials, test_ids=["5", "12"], outside_dev_ids={"5", "12"}, inspected_ids=set(), write_kinds={},
                    k_max=2)[AGENT_GATED]
    assert out["pass_hat_k_all"][1] == {"rate": None, "tasks": 2, "covered": 1}
    assert out["unfinished"] == 1 and out["errors"] == 0


def test_per_action_counts_group_trials_by_the_writes_a_task_uses():
    kinds = {"1": ["cancel_pending_order", "cancel_pending_order"], "2": ["cancel_pending_order", "modify_user_address"]}
    counts = per_action_counts([_t("1", 0, True), _t("2", 0, False)], kinds)
    assert counts == {"cancel_pending_order": {"trials": 2, "passes": 1}, "modify_user_address": {"trials": 1, "passes": 0}}


def test_spend_guard_costs_a_call_at_the_plan_prices_and_attributes_it_to_its_role():
    guard = SpendGuard(ceiling_usd=1.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    held = guard.begin_call(input_tokens=200_000)
    assert held == pytest.approx(200_000 * 1.5 / 1e6 + 8_192 * 7.5 / 1e6)  # worst case: 8,192 output tokens
    guard.settle_call(held, "judge", 200_000, 10_000)
    # 200,000 input and 10,000 output tokens at $1.50 and $7.50 per million: $0.30 + $0.075.
    assert guard.spent == pytest.approx(0.375) and guard.held == pytest.approx(0.0)
    assert guard.by_role == {"judge": pytest.approx(0.375)} and guard.calls == 1


def test_spend_guard_counts_calls_in_flight_against_the_ceiling():
    guard = SpendGuard(ceiling_usd=1.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    first = guard.begin_call(input_tokens=200_000)  # holds $0.361
    second = guard.begin_call(input_tokens=200_000)  # $0.722 held
    assert not guard.may_start()  # $0.722 held plus the $0.30 reserve passes $1.00
    with pytest.raises(BudgetExceeded):
        guard.begin_call(input_tokens=200_000)  # a third would hold $1.083
    guard.release_call(second)
    guard.settle_call(first, "customer", 1_000, 100)
    assert guard.may_start() and guard.held == pytest.approx(0.0)


def _summary(selected, agents, mock=False):
    return {"status": "run", "mock_llm": mock, "selected_tasks": selected, "intended_tasks": 40,
            "outside_development": 32, "trials_per_task": 2, "ceiling_usd": 93.0, "recorded_cost_usd": 1.5,
            "model_calls": 10, "cost_by_role": {"agent": 1.0, "judge": 0.5}, "prices": {"input": 1.5, "output": 7.5},
            "models": {"agent": "a", "user": "u", "judge": "j"}, "stopped_early": None, "agents": agents,
            "versions": {"tau2_revision": "r", "tasks_sha256": "t", "db_sha256": "d", "split_sha256": "s",
                         "policy_sha256": "p", "python": "3", "litellm": "1", "exchange_replay": "0"}}


def test_report_for_a_canned_or_partial_run_never_prints_a_split_score():
    agents = summarize([_t("5", 0, True), _t("5", 1, True)], test_ids=["5"], outside_dev_ids={"5"}, inspected_ids=set(),
                       write_kinds={}, k_max=2)
    canned = _summary(1, agents, mock=True)
    assert classify(canned) == "smoke"
    text = render_report(canned)
    assert "Pipeline check, not a score" in text and "Canned replies" in text and "| All test tasks" not in text
    ids = [str(i) for i in range(40)]
    one_task = summarize([_t("5", 0, True), _t("5", 1, True)], test_ids=ids, outside_dev_ids=set(ids), inspected_ids=set(),
                         write_kinds={}, k_max=2)
    partial = _summary(40, one_task)  # all 40 selected, but only one of them has trials
    assert classify(partial) == "incomplete"
    assert "Incomplete run" in render_report(partial)


def test_report_for_a_full_finished_run_is_a_benchmark_with_the_split_rates():
    ids = [str(i) for i in range(40)]
    trials = [_t(i, n, n == 0 or int(i) % 2 == 0) for i in ids for n in range(2)]
    agents = summarize(trials, test_ids=ids, outside_dev_ids=set(ids[8:]), inspected_ids=set(ids[:8]), write_kinds={},
                       k_max=2)
    summary = _summary(40, agents)
    assert classify(summary) == "benchmark"
    text = render_report(summary)
    # 20 even ids pass both trials and 20 odd ids pass only the first: pass^1 = (20 + 20 * 0.5) / 40 = 0.75.
    assert "| All test tasks | 0.750 (40 tasks) | 0.500 (40 tasks) |" in text
    assert "agent $1.00, judge $0.50" in text and "outside the original eight-case development set" in text


def test_report_without_a_run_says_not_run_and_no_model_was_called():
    text = render_report({"status": "not_run", "reason": "No spend approval was given."})
    assert "NOT RUN" in text and "No model was called" in text


def test_runner_without_the_live_flag_is_not_run(capsys, tmp_path):
    out = tmp_path / "report.md"
    assert tau2_runner.main(["--report", str(out), "--json", str(tmp_path / "s.json")]) == 0
    assert "NOT RUN" in out.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["status"] == "not_run"
    assert "NOT RUN" in capsys.readouterr().out


def test_runner_refuses_live_without_a_spend_approval(capsys):
    assert tau2_runner.main(["--live"]) == 2
    assert "No spend approval" in capsys.readouterr().out


def test_runner_refuses_four_trials_without_the_extra_trials_approval(capsys):
    assert tau2_runner.main(["--live", "--spend-approval", "ref", "--trials", "4"]) == 2
    assert "needs a separate approval" in capsys.readouterr().out


def test_runner_defaults_to_four_trials_and_the_planned_ceiling():
    cfg = tau2_runner.parse_args([])
    assert cfg.trials == 4 and cfg.max_cost_usd == 93.0 and cfg.with_stock
