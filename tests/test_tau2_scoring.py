"""pass^k scoring, the spend guard and the runner's NOT RUN behavior for the tau2 retail score.

Intent source: the ask for a spend-guarded runner and a report with pass^1 to pass^k on the 40 test tasks and on the
32 never-inspected ones, printing NOT RUN and calling no model without the spend flag.
"""

from __future__ import annotations

import json

import pytest

from evals import tau2_runner
from exchange_replay.tau2_gate.scoring import (
    AGENT_GATED,
    SpendGuard,
    Trial,
    estimate_cost,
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


def test_summary_scores_never_inspected_tasks_apart_from_the_inspected_ones():
    test_ids = ["9", "5", "12"]
    trials = [_t("9", 0, False), _t("9", 1, False), _t("5", 0, True), _t("5", 1, True), _t("12", 0, True), _t("12", 1, False)]
    out = summarize(trials, test_ids=test_ids, inspected_ids={"9"}, write_kinds={}, k_max=2)[AGENT_GATED]
    assert out["pass_hat_k_all"][1]["rate"] == round((0 + 1 + 0.5) / 3, 4)
    assert out["pass_hat_k_never_inspected"][1] == {"rate": 0.75, "tasks": 2}
    assert out["pass_hat_k_never_inspected"][2] == {"rate": 0.5, "tasks": 2}
    assert out["pass_hat_k_inspected"][1] == {"rate": 0.0, "tasks": 1}


def test_per_action_counts_group_trials_by_the_writes_a_task_uses():
    kinds = {"1": ["cancel_pending_order", "cancel_pending_order"], "2": ["cancel_pending_order", "modify_user_address"]}
    counts = per_action_counts([_t("1", 0, True), _t("2", 0, False)], kinds)
    assert counts == {"cancel_pending_order": {"trials": 2, "passes": 1}, "modify_user_address": {"trials": 1, "passes": 0}}


def test_spend_guard_stops_new_conversations_before_the_ceiling_is_passed():
    guard = SpendGuard(ceiling_usd=1.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    assert guard.may_start()
    # 200,000 input and 10,000 output tokens at $1.50 and $7.50 per million: $0.30 + $0.075.
    guard.record(_t("1", 0, True, tokens=(150_000, 8_000, 50_000, 2_000)))
    assert estimate_cost(200_000, 10_000, 1.5, 7.5) == 0.375
    assert guard.spent == pytest.approx(0.375)
    assert guard.may_start()
    guard.record(_t("1", 1, True, tokens=(150_000, 8_000, 50_000, 2_000)))
    assert guard.spent == pytest.approx(0.75) and not guard.may_start()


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
