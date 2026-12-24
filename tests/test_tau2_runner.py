"""The tau2 runner's provider boundary, pinned-data check and no-key pipeline.

Intent source: the ask for a spend-guarded runner whose report scores the pinned retail test split, and the review's
rulings that every billable role is metered at the call, a pass needs a complete judge result, and the split, policy
and task ids are checked against the pinned revision.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("tau2")

import tau2.evaluator.evaluator_nl_assertions as nl  # noqa: E402
import tau2.utils.llm_utils as llm_utils  # noqa: E402
from tau2.data_model.message import UserMessage  # noqa: E402
from tau2.domains.retail.environment import get_tasks  # noqa: E402

from evals import tau2_runner  # noqa: E402
from exchange_replay.tau2_gate.scoring import BudgetExceeded, SpendGuard, classify  # noqa: E402
from tests import tau2_helpers  # noqa: E402,F401  (silences tau2's debug log)


def _say(call_name, **kwargs):
    return llm_utils.generate(model="gemini/stand-in", messages=[UserMessage(role="user", content="hello")],
                              call_name=call_name, mock_response="Hi there.", **kwargs)


def test_every_billable_role_is_metered_at_the_provider_call_by_role():
    guard = SpendGuard(ceiling_usd=10.0, price_in=1.5, price_out=7.5, reserve_usd=0.3)
    with tau2_runner.metered_provider(guard):
        _say("agent_response")
        _say(None)  # tau2's customer simulator names no call
        _say("nl_assertions_eval")
        _say("communicate_info_eval")

    assert guard.calls == 4 and guard.held == pytest.approx(0.0)
    assert set(guard.by_role) == {"agent", "customer", "judge"}
    assert guard.spent > 0


def test_a_call_that_could_pass_the_ceiling_is_stopped_before_the_provider_and_flags_the_trial():
    guard = SpendGuard(ceiling_usd=0.01, price_in=1.5, price_out=7.5, reserve_usd=0.0)  # one call's estimate is $0.06
    with tau2_runner.metered_provider(guard):
        tau2_runner._BUDGET_HIT.hit = False
        with pytest.raises(BudgetExceeded):
            _say("agent_response")
        assert tau2_runner._BUDGET_HIT.hit

    assert guard.calls == 0 and guard.spent == 0.0 and guard.held == 0.0


def test_the_pinned_data_check_covers_tasks_database_split_and_policy(monkeypatch):
    found = tau2_runner.verify_pinned_data()
    assert set(found) == {"tasks", "db", "split", "policy"}
    assert found["split"] == tau2_runner.SPLIT_SHA256 and found["policy"] == tau2_runner.POLICY_SHA256
    monkeypatch.setattr(tau2_runner, "POLICY_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="policy"):
        tau2_runner.verify_pinned_data()


def test_a_pass_needs_a_judge_result_for_each_natural_language_assertion():
    task = next(t for t in get_tasks("test") if t.evaluation_criteria.nl_assertions)
    wanted = len(task.evaluation_criteria.nl_assertions)
    graded = SimpleNamespace(nl_assertions=[object()] * wanted, communicate_checks=None)
    empty = SimpleNamespace(nl_assertions=[], communicate_checks=None)
    assert "NL_ASSERTION" in {getattr(b, "value", b) for b in task.evaluation_criteria.reward_basis}
    assert tau2_runner.graded_completely(task, graded)
    assert not tau2_runner.graded_completely(task, empty)


def _run(monkeypatch, *flags):
    monkeypatch.setattr(nl, "DEFAULT_LLM_NL_ASSERTIONS", nl.DEFAULT_LLM_NL_ASSERTIONS)
    monkeypatch.setattr(nl, "DEFAULT_LLM_NL_ASSERTIONS_ARGS", getattr(nl, "DEFAULT_LLM_NL_ASSERTIONS_ARGS", {}),
                        raising=False)
    cfg = tau2_runner.parse_args(["--live", "--mock-llm", "--spend-approval", "ref", "--extra-trials-approval", "ref",
                                  "--no-stock", *flags])
    return tau2_runner.run_live(cfg)


def test_a_canned_run_of_two_tasks_runs_the_gated_agent_end_to_end_and_reports_a_pipeline_check(monkeypatch):
    ids = [str(t.id) for t in get_tasks("test")][:2]

    summary, code = _run(monkeypatch, "--trials", "2", "--task-ids", *ids, "--workers", "2")

    assert code == 0 and summary["status"] == "run" and summary["mock_llm"] is True
    assert summary["selected_tasks"] == 2 and summary["intended_tasks"] == 40
    assert summary["model_calls"] > 0 and set(summary["cost_by_role"]) <= {"agent", "customer", "judge"}
    assert summary["agents"]["gated"]["trials"] == 4 and classify(summary) == "smoke"


def test_a_ceiling_below_one_call_leaves_every_trial_unfinished_and_no_cell_scored(monkeypatch):
    ids = [str(t.id) for t in get_tasks("test")][:2]

    summary, _ = _run(monkeypatch, "--trials", "1", "--task-ids", *ids, "--max-cost-usd", "0.01", "--reserve-usd", "0")

    gated = summary["agents"]["gated"]
    assert gated["unfinished"] == 2 and summary["recorded_cost_usd"] == 0.0
    assert gated["pass_hat_k_all"][1]["rate"] is None and summary["stopped_early"]


def test_an_id_outside_the_test_split_is_refused(monkeypatch):
    train_only = next(str(t.id) for t in get_tasks(None) if str(t.id) not in {str(x.id) for x in get_tasks("test")})

    summary, code = _run(monkeypatch, "--task-ids", train_only)

    assert code == 2 and summary["status"] == "not_run" and train_only in summary["reason"]
