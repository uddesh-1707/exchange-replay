"""The agent chooses bounded read-only MCP actions from observed results."""

from pathlib import Path

import pytest

from evals.fixtures import seed_holdout_case
from evals.runner import _observe_mcp
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.graph import ConfigurableModelDriver, ExchangeWorkflowRunner
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, CASE0_PREFERENCES, seed_case0


@pytest.mark.parametrize("guided", [False, True])
def test_configured_local_driver_can_choose_a_read_then_handoff(tmp_path: Path, guided: bool) -> None:
    """SCR-45: a configurable driver chooses typed reads or handoff without writer access."""
    store = ExchangeStore(tmp_path / "ex.db")
    seed_case0(store)

    def local_driver(context, observations):
        if not observations:
            return {"type": "tool", "name": "get_order", "arguments": {"order_id": context["order_id"], "customer_id": context["customer_id"]}}
        return {"type": "handoff", "reason": "Customer requested manual review"}

    driver = ConfigurableModelDriver("local-test", authorized=True, model_fn=local_driver)
    worker = ExchangeWorkflowRunner(store, str(tmp_path / "ckpt.db"), driver=driver) if guided else PlainReActBaseline(store, driver=driver)
    calls = []
    _observe_mcp(worker.mcp, calls)
    if guided:
        worker.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID)
        worker.close()
    else:
        worker.run_until_approval(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    assert [call["name"] for call in calls] == ["get_order"]
    assert calls[0]["result"]["order_id"] == CASE0_ORDER_ID
    bundle = store.get_case_bundle(CASE0_ID)
    assert bundle["case"]["status"] == "manual_handoff"
    assert bundle["order"]["status"] == "delivered"
    assert bundle["order"]["version"] == 1
    assert not bundle["proposals"]


@pytest.mark.parametrize("guided", [False, True])
def test_budget_counts_actual_mcp_calls(tmp_path: Path, guided: bool) -> None:
    """SCR-45: the read-call budget is enforced before each MCP call."""
    store = ExchangeStore(tmp_path / "budget.db")
    seed_case0(store)
    worker = ExchangeWorkflowRunner(store, str(tmp_path / "ckpt.db")) if guided else PlainReActBaseline(store, max_steps=2)
    calls = []
    _observe_mcp(worker.mcp, calls)
    if guided:
        out = worker.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, max_steps=2)
        assert out["step_count"] == 2
        worker.close()
    else:
        out = worker.run_until_approval(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
        assert out["status"] == "escalated"
        assert out["steps"] == 2
    assert [call["name"] for call in calls] == ["find_customer", "get_order"]
    assert not store.get_case_bundle(CASE0_ID)["proposals"]


def test_scripted_read_loop_proposes_only_requested_item(tmp_path: Path) -> None:
    """SCR-45: case 9 changes its request to only the desk lamp."""
    store = ExchangeStore(tmp_path / "case9.db")
    spec = seed_holdout_case(store, 9)
    worker = PlainReActBaseline(store)
    out = worker.run_until_approval(case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    assert out["status"] == "awaiting_approval"
    pairs = store.get_case_bundle(spec["case_id"])["proposals"][0]["item_pairs"]
    assert [(pair["old_item_id"], pair["new_item_id"]) for pair in pairs] == [("8384507844", "7624783998")]
