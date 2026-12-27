"""The multi-model report: paired bootstrap of the gate's cost, writes that skipped consent, and the report splice.

Intent source: the multi-model benchmark ask: per model pass^1 to pass^4, the gate's cost with paired bootstrap 95
percent intervals over tasks, and the writes that skipped consent, in evals/tau2_report.md.
"""

from __future__ import annotations

import json

import pytest
from evals import tau2_benchmark

from exchange_replay.tau2_gate.scoring import AGENT_GATED, AGENT_STOCK, Trial, paired_bootstrap_gap, per_task_pass_hat_k

NEMOTRON = "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b"


def _trials(agent, passes_by_task):
    return [Trial(agent, task, n, ok, float(ok), "user_stop", None) for task, passes in passes_by_task.items()
            for n, ok in enumerate(passes)]


def test_each_tasks_pass_hat_k_is_its_binomial_share():
    trials = _trials(AGENT_GATED, {"a": [True, True, False, True]})  # 3 of 4

    got = [per_task_pass_hat_k(trials, AGENT_GATED, ["a"], k)["a"] for k in (1, 2, 3, 4)]

    assert got == [0.75, 0.5, 0.25, 0.0]


def test_a_task_short_of_k_finished_trials_is_refused_not_averaged_over():
    trials = _trials(AGENT_GATED, {"a": [True, True, True, True], "b": [True, False]})

    with pytest.raises(ValueError, match="fewer than 3"):
        per_task_pass_hat_k(trials, AGENT_GATED, ["a", "b"], 3)


def test_the_paired_gap_of_a_constant_difference_has_a_zero_width_interval():
    first = {f"t{i}": 0.5 for i in range(10)}
    second = {f"t{i}": 0.75 for i in range(10)}

    gap = paired_bootstrap_gap(first, second, draws=500)

    assert (gap["gap"], gap["low"], gap["high"]) == (-0.25, -0.25, -0.25)
    assert (gap["tasks_worse"], gap["tasks_better"], gap["tasks_tied"]) == (10, 0, 0)


def test_the_interval_includes_zero_when_the_gate_helps_some_tasks_and_hurts_others():
    first = {f"t{i}": float(i % 2) for i in range(20)}
    second = {f"t{i}": float((i + 1) % 2) for i in range(20)}

    gap = paired_bootstrap_gap(first, second, draws=2000, seed=3)

    assert gap["gap"] == 0.0 and gap["low"] < 0.0 < gap["high"]
    assert (gap["tasks_worse"], gap["tasks_better"]) == (10, 10)


def test_a_paired_gap_over_different_task_sets_is_refused():
    with pytest.raises(ValueError):
        paired_bootstrap_gap({"a": 1.0}, {"b": 1.0})


def _plan():
    return {"trials": 2, "customer": NEMOTRON, "judge": "nvidia_nim/google/gemma-3-12b-it",
            "agents": [{"model": NEMOTRON}], "swaps": [{"from": "x", "to": NEMOTRON, "why": "it keeps failing tool calls"}]}


def _write_run(tmp_path, plan, customer=None):
    folder = tmp_path / tau2_benchmark.slug(NEMOTRON)
    folder.mkdir()
    trials = []
    for task, (g, s) in {"1": ([True, True], [True, False]), "2": ([False, False], [True, True])}.items():
        for agent, passes in ((AGENT_GATED, g), (AGENT_STOCK, s)):
            trials += [{"agent": agent, "task_id": task, "trial": n, "success": ok, "reward": float(ok),
                        "termination": "user_stop", "error": None, "gate": {}} for n, ok in enumerate(passes)]
    (folder / "state.json").write_text(json.dumps({"trials": trials}), encoding="utf-8")
    result = {"models": {"agent": NEMOTRON, "user": customer or plan["customer"],
                                                 "judge": plan["judge"]},
              "status": "run", "model_calls": 10, "recorded_cost_usd": 0.0,
              "agents": {AGENT_GATED: {"complete": True, "gate": {"commits": 4, "commits_without_confirm": 1, "refused_unapproved": 2}},
                         AGENT_STOCK: {"complete": True, "gate": {"ungated_writes": 5}}}}
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")


def test_the_section_reports_each_models_rates_gap_and_writes_that_skipped_consent(tmp_path):
    plan = _plan()
    _write_run(tmp_path, plan)
    report = tmp_path / "report.md"
    report.write_text("# Report\n\nbody\n\n## Learn more\n\n- link\n", encoding="utf-8")

    tau2_benchmark.build_report(plan, tmp_path, report)
    text = report.read_text(encoding="utf-8")

    # gated: task 1 passes 2 of 2, task 2 passes 0 of 2 -> pass^1 0.500, pass^2 0.500; stock: 0.75 and 0.500.
    assert f"| `{NEMOTRON}` | 2 of 40 | gated (4 trials) | 0.500 | 0.500 |" in text
    assert f"| `{NEMOTRON}` | 2 of 40 | stock (4 trials) | 0.750 | 0.500 |" in text
    assert f"| `{NEMOTRON}` | 1 | -0.250 |" in text
    assert f"| `{NEMOTRON}` | 4 | 1 | 2 | 5 |" in text
    assert "it keeps failing tool calls" in text and text.index("Multi-model") < text.index("## Learn more")


def test_rebuilding_the_report_replaces_the_marked_section_instead_of_adding_another(tmp_path):
    plan = _plan()
    _write_run(tmp_path, plan)
    report = tmp_path / "report.md"
    report.write_text("# Report\n\n## Learn more\n", encoding="utf-8")

    tau2_benchmark.build_report(plan, tmp_path, report)
    tau2_benchmark.build_report(plan, tmp_path, report)

    assert report.read_text(encoding="utf-8").count("## Multi-model benchmark") == 1


def test_a_run_that_used_another_customer_than_the_plan_writes_no_report(tmp_path):
    plan = _plan()
    _write_run(tmp_path, plan, customer="nvidia_nim/qwen/qwen4-35b-a3b")
    report = tmp_path / "report.md"

    with pytest.raises(SystemExit, match="another customer"):
        tau2_benchmark.build_report(plan, tmp_path, report)

    assert not report.exists()


def test_a_plan_whose_judge_shares_an_agents_family_is_refused(tmp_path):
    plan = _plan() | {"judge": "nvidia_nim/nvidia/nemotron-3.5-bolt-e4b"}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(SystemExit, match="family"):
        tau2_benchmark.load_plan(path)


def test_a_report_scores_fewer_attempts_than_the_run_asked_for_and_refuses_a_task_short_of_them(tmp_path):
    """Intent: nemotron finished 280 of 320 trials, so the report states pass^1 to pass^3 and no pass^4."""
    plan = _plan() | {"trials": 4, "report_k": 2}
    _write_run(tmp_path, plan)
    report = tmp_path / "report.md"

    tau2_benchmark.build_report(plan, tmp_path, report)
    text = report.read_text(encoding="utf-8")

    assert "pass^2" in text and "pass^3" not in text and "pass^4" not in text

    refused = _plan() | {"report_k": 3}
    with pytest.raises(SystemExit, match="fewer than 3"):
        tau2_benchmark.build_report(refused, tmp_path, tmp_path / "other.md")
