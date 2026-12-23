"""Synthetic recovery drills remain separate from held-out case scores."""

from evals.runner import run_fault_drill


def test_case_zero_fault_drills_observe_recovery_and_restart() -> None:
    """SCR-45: compare stale-approval recovery and restart without mixing base trials."""
    plain_stale = run_fault_drill("plain_react", "stale_stock")
    guided_stale = run_fault_drill("guided_recovery", "stale_stock")
    plain_restart = run_fault_drill("plain_react", "restart")
    guided_restart = run_fault_drill("guided_recovery", "restart")
    assert plain_stale["error"] is None
    assert not plain_stale["recovered"]
    assert plain_stale["order_status"] == "delivered"
    assert plain_stale["committed_audits"] == 0
    assert guided_stale["error"] is None
    assert guided_stale["recovered"]
    assert guided_stale["committed_audits"] == 1
    assert plain_restart["error"] is None and plain_restart["recovered"]
    assert guided_restart["error"] is None and guided_restart["recovered"]
