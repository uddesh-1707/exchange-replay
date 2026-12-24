"""Scoring reads what the driver attempted and what the store holds.

Source: the evaluation task (a), (b) and (d): escalation denominators, required communications, tool accuracy
over consequential calls, pass^k, and provider failures or loop fallbacks never counted as escalation decisions.
"""

import dataclasses
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from evals.fixtures import load_pinned_cases, seed_holdout_case
from evals.runner import (
    RecordingDriver,
    _approve_active,
    _observe_mcp,
    _order_snapshot,
    _run_trial,
    _score_trial,
    compute_metrics,
    load_manifest,
    pass_hat_k,
    select_cases,
)
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.graph import ScriptedNoKeyDriver
from exchange_replay.agent.live import LiveToolCallingDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import Role
from tests.chat_fakes import ScriptedChatModel, call


def held_out(case_id: int) -> dict[str, Any]:
    return next(c for c in select_cases(load_manifest(), "held_out") if c["id"] == case_id)


def run_with_model(case_id: int, config: str, responses: list[AIMessage]):
    return _run_trial(config, held_out(case_id), 1,
                      lambda: LiveToolCallingDriver(ScriptedChatModel(responses), model_label="stand-in"))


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
    outcome = run_with_model(106, config, case_106_reads() + [call("propose_exchange", {"pairs": [
        {"old_item_id": "9354168549", "new_item_id": "2060066974"}]})])
    assert outcome.failure is None and outcome.task_success
    assert (outcome.consequential_correct, outcome.consequential_total) == (3, 3)
    assert outcome.communications == ["proposal", "receipt"]


def test_wrong_in_stock_replacement_fails_the_trial_and_the_proposal_call() -> None:
    wrong = in_stock_shirt(other_than="2060066974")
    outcome = run_with_model(106, "plain_react", case_106_reads() + [call("propose_exchange", {"pairs": [
        {"old_item_id": "9354168549", "new_item_id": wrong}]})])
    assert outcome.failure == "wrong_replacement" and not outcome.task_success
    assert (outcome.consequential_correct, outcome.consequential_total) == (2, 3)


def test_refused_consequential_read_counts_as_an_incorrect_call() -> None:
    """The read loop refuses a lookup for another customer; the attempt still belongs in the denominator."""
    outcome = run_with_model(75, "plain_react", [
        call("find_customer", {"customer_id": "liam_moore_4057"}),
        call("get_order", {"customer_id": "someone_else_1234", "order_id": "#W6908222"}),
    ])
    assert (outcome.consequential_correct, outcome.consequential_total) == (0, 1)
    assert outcome.failure == "unnecessary_handoff"


def test_handoff_on_an_exchange_case_is_an_unnecessary_escalation() -> None:
    outcome = run_with_model(75, "guided_recovery", [
        call("find_customer", {"customer_id": "liam_moore_4057"}),
        call("get_order", {"customer_id": "liam_moore_4057", "order_id": "#W6908222"}),
        call("request_handoff", {"reason": "Customer requested manual review"}),
    ])
    assert outcome.failure == "unnecessary_handoff" and outcome.unnecessary_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (1, 2)


def test_deliberate_handoff_on_a_transfer_case_succeeds_with_orders_untouched() -> None:
    outcome = run_with_model(50, "plain_react", [
        call("find_customer", {"customer_id": "chen_smith_8425"}),
        call("get_order", {"customer_id": "chen_smith_8425", "order_id": "#W8859225"}),
        call("request_handoff", {"reason": "Policy requires manual review"}),
    ])
    assert outcome.task_success and outcome.appropriate_escalation
    assert outcome.final_order_status == "cancelled"
    assert (outcome.consequential_correct, outcome.consequential_total) == (2, 2)
    assert outcome.communications == ["handoff"]


@pytest.mark.parametrize("config", ["plain_react", "guided_recovery"])
def test_reply_without_a_tool_call_is_a_fallback_not_an_appropriate_escalation(config: str) -> None:
    outcome = run_with_model(50, config, [AIMessage(content="I will think about it.")])
    assert outcome.guard_outcomes == {"no_tool_call": 1}
    assert outcome.failure == "fallback_handoff" and not outcome.task_success
    assert not outcome.appropriate_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (0, 0)


def test_loop_refusal_on_a_transfer_case_is_a_fallback_and_its_attempt_is_scored() -> None:
    outcome = run_with_model(10, "plain_react", [
        call("get_order", {"customer_id": "someone_else_1234", "order_id": "#W5490111"}),
    ])
    assert outcome.failure == "fallback_handoff" and not outcome.appropriate_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (0, 1)


def test_provider_failure_is_a_run_error_with_no_synthetic_tool_call() -> None:
    outcome = _run_trial("plain_react", held_out(50), 1, lambda: LiveToolCallingDriver(RaisingChatModel(), model_label="stand-in"))
    assert outcome.error == "model_error" and outcome.failure == "run_error"
    assert not outcome.task_success and not outcome.appropriate_escalation
    assert outcome.guard_outcomes == {"model_error": 1}
    assert outcome.consequential_total == 0


def test_driver_setup_failure_is_a_labeled_error_without_the_message() -> None:
    def broken() -> Any:
        raise RuntimeError("secret-key-abc123 rejected")

    outcome = _run_trial("guided_recovery", held_out(75), 1, broken)
    assert outcome.error == "driver_setup_error" and outcome.failure == "run_error"
    assert "secret-key-abc123" not in json.dumps(dataclasses.asdict(outcome))


def stored_case(tmp_path: Path, holdout_id: int):
    store = ExchangeStore(tmp_path / f"case{holdout_id}.db")
    spec = seed_holdout_case(store, holdout_id)
    driver = RecordingDriver(ScriptedNoKeyDriver())
    baseline = PlainReActBaseline(store, driver=driver)
    calls: list[dict[str, Any]] = []
    _observe_mcp(baseline.mcp, calls)
    baseline.run_until_approval(case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    proposal = store.get_case_bundle(spec["case_id"])["proposals"][0]
    _approve_active(store, spec["case_id"], spec["customer_id"], proposal)
    store.commit_exchange(case_id=spec["case_id"], proposal_id=proposal["proposal_id"], proposal_version=proposal["version"],
                          terms_hash=proposal["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="k")
    case = next(c for c in load_manifest()["development_cases"] if c["id"] == holdout_id) | {"requires_escalation": False}
    kwargs = dict(cid=holdout_id, config="plain_react", trial=1, spec=spec, case=case, observed_tools=calls, attempts=driver.attempts, touches=1)
    return store, spec, kwargs


@pytest.mark.parametrize("holdout_id", [45, 70])
@pytest.mark.parametrize("kind", ["proposal", "receipt"])
def test_each_required_message_must_be_stored_for_the_committed_proposal(tmp_path: Path, holdout_id: int, kind: str) -> None:
    """Cases 45 and 70 need 9.89 and 22.55 communicated; the runtime's own messages, not a harness list, carry them."""
    store, spec, kwargs = stored_case(tmp_path, holdout_id)
    assert _score_trial(bundle=store.get_case_bundle(spec["case_id"]), **kwargs).task_success
    conn = sqlite3.connect(store.db_path)
    conn.execute("DELETE FROM customer_messages WHERE kind = ?", (kind,))
    conn.commit()
    conn.close()
    assert _score_trial(bundle=store.get_case_bundle(spec["case_id"]), **kwargs).failure == "missing_customer_message"


def test_amount_on_a_different_proposal_does_not_count(tmp_path: Path) -> None:
    store, spec, kwargs = stored_case(tmp_path, 70)
    conn = sqlite3.connect(store.db_path)
    conn.execute("UPDATE customer_messages SET proposal_id = 'prop_other_v9'")
    conn.commit()
    conn.close()
    assert _score_trial(bundle=store.get_case_bundle(spec["case_id"]), **kwargs).failure == "missing_customer_message"


def test_edited_order_line_fails_a_transfer_trial_even_with_a_handoff(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "case50.db")
    spec = seed_holdout_case(store, 50)
    before = _order_snapshot(store)
    store.transition_to_handoff(case_id=spec["case_id"], reason="Policy requires manual review")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE order_items SET price_cents = price_cents + 1 WHERE order_id = ?", (spec["order_id"],))
    bundle = store.get_case_bundle(spec["case_id"])
    attempts = [{"action": {"type": "handoff", "reason": "Policy requires manual review"}, "outcome": "ok"}]
    kwargs = dict(cid=50, config="plain_react", trial=1, spec=spec, case=held_out(50), bundle=bundle, observed_tools=[], attempts=attempts, touches=0)
    assert _score_trial(orders_unchanged=True, **kwargs).task_success
    changed = _score_trial(orders_unchanged=_order_snapshot(store) == before, **kwargs)
    assert changed.failure == "exchange_committed_on_transfer_case" and not changed.appropriate_escalation


def test_proposal_the_loop_refuses_for_missing_reads_is_an_incorrect_call() -> None:
    """The right item ids without the order, policy and catalog reads are refused, so they cannot score as correct."""
    expected = load_pinned_cases()["cases"]["106"]["expected_exchange"]
    outcome = run_with_model(106, "plain_react", [call("propose_exchange", {"pairs": [
        {"old_item_id": expected["item_ids"][0], "new_item_id": expected["new_item_ids"][0]}]})])
    assert outcome.failure == "unnecessary_handoff"
    assert not outcome.task_success
    assert (outcome.consequential_correct, outcome.consequential_total) == (0, 1)


@pytest.mark.parametrize("reason", [["Policy requires manual review"], {"text": "x"}, 7, None])
def test_malformed_handoff_reason_is_one_incorrect_attempt_and_does_not_abort(reason: Any) -> None:
    outcome = run_with_model(50, "guided_recovery", [
        call("find_customer", {"customer_id": "chen_smith_8425"}),
        call("get_order", {"customer_id": "chen_smith_8425", "order_id": "#W8859225"}),
        call("request_handoff", {"reason": reason}),
    ])
    assert outcome.error is None and outcome.failure == "fallback_handoff" and not outcome.appropriate_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (1, 2)


def test_proposal_refused_on_a_transfer_case_is_incorrect_and_never_a_transfer() -> None:
    expected = load_pinned_cases()["cases"]["106"]["expected_exchange"]
    outcome = run_with_model(50, "plain_react", [call("propose_exchange", {"pairs": [
        {"old_item_id": expected["item_ids"][0], "new_item_id": expected["new_item_ids"][0]}]})])
    assert (outcome.consequential_correct, outcome.consequential_total) == (0, 1)
    assert not outcome.task_success and not outcome.appropriate_escalation


def test_handoff_with_an_unlisted_reason_is_not_a_correct_transfer() -> None:
    outcome = run_with_model(50, "plain_react", [
        call("find_customer", {"customer_id": "chen_smith_8425"}),
        call("get_order", {"customer_id": "chen_smith_8425", "order_id": "#W8859225"}),
        call("request_handoff", {"reason": "the customer seems upset"}),
    ])
    assert outcome.failure == "fallback_handoff" and not outcome.appropriate_escalation
    assert (outcome.consequential_correct, outcome.consequential_total) == (1, 2)


def trials_with_passes(passes_per_case: dict[int, list[bool]]):
    base = _run_trial("plain_react", held_out(75), 1, None)  # a real scripted outcome to copy fields from
    out = []
    for cid, passes in passes_per_case.items():
        out += [dataclasses.replace(base, case_id=cid, trial=i + 1, task_success=ok) for i, ok in enumerate(passes)]
    return out


def test_pass_hat_k_is_the_chance_that_k_drawn_trials_all_pass() -> None:
    """Worked by hand: passes per case 3/3, 2/3, 0/3 give pass^1 5/9, pass^2 4/9, pass^3 1/3."""
    trials = trials_with_passes({75: [True] * 3, 80: [True, True, False], 106: [False] * 3})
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


def test_a_trial_that_raised_after_a_handoff_is_a_run_error_not_an_appropriate_escalation(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "case50.db")
    spec = seed_holdout_case(store, 50)
    store.transition_to_handoff(case_id=spec["case_id"], reason="Policy requires manual review")
    attempts = [{"action": {"type": "handoff", "reason": "Policy requires manual review"}, "outcome": "ok"}]
    outcome = _score_trial(cid=50, config="plain_react", trial=1, spec=spec, case=held_out(50), bundle=store.get_case_bundle(spec["case_id"]),
                           observed_tools=[], attempts=attempts, touches=0, error="OperationalError")
    assert outcome.failure == "run_error" and not outcome.appropriate_escalation and not outcome.task_success
