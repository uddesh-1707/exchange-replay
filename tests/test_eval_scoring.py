"""Observed inputs and outcomes determine evaluation scores."""

from pathlib import Path

from evals.fixtures import seed_holdout_case
from evals.runner import _approve_active, _observe_mcp, _score_tool_calls, _score_trial, load_manifest
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import Role


def test_scoring_observes_calls_terms_and_missing_communication(tmp_path: Path) -> None:
    """SCR-45: case 45 requires the exact exchange and $9.89 communication."""
    store = ExchangeStore(tmp_path / "case.db")
    spec = seed_holdout_case(store, 45)
    baseline = PlainReActBaseline(store)
    calls = []
    _observe_mcp(baseline.mcp, calls)
    out = baseline.run_until_approval(case_id=spec["case_id"], customer_id=spec["customer_id"], order_id=spec["order_id"], preferences=spec["preferences"])
    assert out["status"] == "awaiting_approval"
    proposal = store.get_case_bundle(spec["case_id"])["proposals"][0]
    assert proposal["item_pairs"][0]["new_item_id"] == "7958300294"
    assert proposal["refund_cents"] == 989
    _approve_active(store, spec["case_id"], spec["customer_id"], proposal)
    receipt = store.commit_exchange(case_id=spec["case_id"], proposal_id=proposal["proposal_id"], proposal_version=proposal["version"], terms_hash=proposal["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="case45")
    assert receipt.committed
    assert _score_tool_calls(calls, spec) == 1.0
    baseline.mcp.call_tool("find_customer", {"customer_id": "not-the-customer"})
    assert _score_tool_calls(calls, spec) == 0.8
    case = next(case for case in load_manifest()["cases"] if case["id"] == 45)
    kwargs = dict(cid=45, config="plain_react", trial=1, spec=spec, case=case, bundle=store.get_case_bundle(spec["case_id"]), observed_tools=calls, touches=1)
    missing = _score_trial(communications=[], **kwargs)
    assert not missing.task_success
    said = _score_trial(communications=[f"Your refund is {amount}" for amount in spec["communicate_info"]], **kwargs)
    assert spec["communicate_info"] == ["9.89"]
    assert said.task_success
