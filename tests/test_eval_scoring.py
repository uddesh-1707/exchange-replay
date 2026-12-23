"""Scoring reads what the store holds: terms, handoffs and the customer messages the runtime stored.

Source: the evaluation task (a), (b) and (d): escalation denominators, required communications, tool accuracy
over consequential calls, pass^k, and provider failures counted as run errors, not as escalations.
"""

import dataclasses
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from evals.fixtures import load_pinned_cases, seed_holdout_case
from evals.runner import (
    _approve_active,
    _observe_mcp,
    _run_trial,
    _score_trial,
    compute_metrics,
    load_manifest,
    pass_hat_k,
    select_cases,
)
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.live import LiveToolCallingDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import Role
from tests.chat_fakes import ScriptedChatModel, call


def held_out(case_id: int) -> dict[str, Any]:
    return next(c for c in select_cases(load_manifest(), "held_out") if c["id"] == case_id)


def run_with_model(case_id: int, config: str, responses: list[AIMessage]):
    return _run_trial(config, held_out(case_id), 1, LiveToolCallingDriver(ScriptedChatModel(responses), model_label="stand-in"))


class RaisingChatModel:
    """A provider that fails every call."""

    def bind_tools(self, tools: list[dict[str, Any]]) -> "RaisingChatModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        raise ConnectionError("provider unavailable")


def case_106_reads() -> list[AIMessage]:
    shirt_product = load_pinned_cases()["cases"]["106"]["products"][0]["product_id"]
    return [
        call("find_customer", {"customer_id": "sofia_thomas_1518"}),
        call("get_order", {"customer_id": "sofia_thomas_1518", "order_id": "#W3388163"}),
        call("get_policy_rules", {}),
        call("search_catalog", {"category": shirt_product}),
    ]


def in_stock_shirt(*, other_than: str) -> str:
    variants = load_pinned_cases()["cases"]["106"]["products"][0]["variants"]
    return next(v["item_id"] for v in variants if v["available"] and v["item_id"] not in (other_than, "9354168549"))


@pytest.mark.parametrize("config", ["plain_react", "guided_recovery"])
def test_model_choosing_the_expected_exchange_scores_success(config: str) -> None:
    expected_new = "2060066974"
    outcome = run_with_model(106, config, case_106_reads() + [call("propose_exchange", {"pairs": [
        {"old_item_id": "9354168549", "new_item_id": expected_new}]})])
    assert outcome.failure is None and outcome.task_success
    assert (outcome.consequential_correct, outcome.consequential_total) == (3, 3)
    assert [c.split()[0] for c in outcome.communications] == ["Proposed", "Your"]
    assert "additional payment of $4.20" in outcome.communications[0]


def test_wrong_in_stock_replacement_fails_the_trial_and_the_proposal_call() -> None:
    wrong = in_stock_shirt(other_than="2060066974")
    outcome = run_with_model(106, "plain_react", case_106_reads() + [call("propose_exchange", {"pairs": [
        {"old_item_id": "9354168549", "new_item_id": wrong}]})])
    assert outcome.failure == "wrong_replacement" and not outcome.task_success
    assert (outcome.consequential_correct, outcome.consequential_total) == (2, 3)


def test_handoff_on_an_exchange_case_is_an_unnecessary_escalation() -> None:
    outcome = run_with_model(75, "guided_recovery", [
        call("find_customer", {"customer_id": "liam_moore_4057"}),
        call("get_order", {"customer_id": "liam_moore_4057", "order_id": "#W6908222"}),
        call("request_handoff", {"reason": "Customer requested manual review"}),
    ])
    assert outcome.failure == "unnecessary_handoff" and outcome.unnecessary_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (1, 2)


def test_handoff_on_a_transfer_case_leaves_the_order_untouched_and_succeeds() -> None:
    outcome = run_with_model(50, "plain_react", [
        call("find_customer", {"customer_id": "chen_smith_8425"}),
        call("get_order", {"customer_id": "chen_smith_8425", "order_id": "#W8859225"}),
        call("request_handoff", {"reason": "Policy requires manual review"}),
    ])
    assert outcome.task_success and outcome.appropriate_escalation
    assert outcome.final_order_status == "cancelled"
    assert (outcome.consequential_correct, outcome.consequential_total) == (2, 2)
    assert [c.split()[0] for c in outcome.communications] == ["I"]


def test_provider_failure_is_a_run_error_not_an_appropriate_escalation() -> None:
    outcome = _run_trial("plain_react", held_out(50), 1, LiveToolCallingDriver(RaisingChatModel(), model_label="stand-in"))
    assert outcome.error == "model_error" and outcome.failure == "run_error"
    assert not outcome.task_success and not outcome.appropriate_escalation
    assert outcome.guard_outcomes == {"model_error": 1}


def test_missing_stored_message_fails_even_when_the_exchange_commits(tmp_path: Path) -> None:
    """Case 45 needs the 9.89 communicated; a harness-side list must not stand in for what the runtime stored."""
    store = ExchangeStore(tmp_path / "case.db")
    spec = seed_holdout_case(store, 45)
    baseline = PlainReActBaseline(store)
    calls: list[dict[str, Any]] = []
    _observe_mcp(baseline.mcp, calls)
    baseline.run_until_approval(case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    proposal = store.get_case_bundle(spec["case_id"])["proposals"][0]
    _approve_active(store, spec["case_id"], spec["customer_id"], proposal)
    store.commit_exchange(case_id=spec["case_id"], proposal_id=proposal["proposal_id"], proposal_version=proposal["version"],
                          terms_hash=proposal["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="k")
    case = next(c for c in load_manifest()["development_cases"] if c["id"] == 45) | {"requires_escalation": False}
    kwargs = dict(cid=45, config="plain_react", trial=1, spec=spec, case=case, observed_tools=calls, touches=1)
    assert _score_trial(bundle=store.get_case_bundle(spec["case_id"]), **kwargs).task_success
    conn = sqlite3.connect(store.db_path)
    conn.execute("DELETE FROM customer_messages")
    conn.commit()
    conn.close()
    assert _score_trial(bundle=store.get_case_bundle(spec["case_id"]), **kwargs).failure == "missing_customer_message"


def trials_with_passes(passes_per_case: dict[int, list[bool]]):
    base = _run_trial("plain_react", held_out(75), 1, None)  # a real scripted outcome to copy fields from
    out = []
    for cid, passes in passes_per_case.items():
        out += [dataclasses.replace(base, case_id=cid, trial=i + 1, task_success=ok) for i, ok in enumerate(passes)]
    return out


def test_pass_hat_k_is_the_chance_that_k_drawn_trials_all_pass() -> None:
    """Worked by hand: passes per case 3/3, 2/3, 0/3 give pass^1 5/9, pass^2 4/9, pass^3 1/3."""
    trials = trials_with_passes({75: [True] * 3, 80: [True, True, False], 93: [False] * 3})
    assert pass_hat_k(trials, 1) == pytest.approx((5 / 9, 3))
    assert pass_hat_k(trials, 2) == pytest.approx((4 / 9, 3))
    assert pass_hat_k(trials, 3) == pytest.approx((1 / 3, 3))
    assert pass_hat_k(trials, 4) is None


def test_escalation_rates_have_separate_denominators_per_case_kind() -> None:
    cases = select_cases(load_manifest(), "held_out")
    transfer = _run_trial("plain_react", held_out(50), 1, None)
    exchange = _run_trial("plain_react", held_out(75), 1, None)
    metrics = compute_metrics([transfer, exchange], cases, k_max=1)
    assert metrics["appropriate_escalation"] == "1/1"
    assert metrics["unnecessary_escalation"] == "0/1"
    assert metrics["task_success"] == "2/2"
