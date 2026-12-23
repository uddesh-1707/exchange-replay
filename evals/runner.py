"""Custom 8-task x 3-trial evaluation harness with shared scorer and separated fault drills."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.fixtures import fixture_sha256, seed_holdout_case
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.graph import ExchangeWorkflowRunner, ModelDriver
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import CaseStatus, DecisionKind, Role


@dataclass
class TrialOutcome:
    case_id: int
    config: str
    trial: int
    task_success: bool
    tool_accuracy: float
    appropriate_escalation: bool
    unnecessary_escalation: bool
    supervisor_touches: int
    stale_recovered: bool
    restart_recovered: bool
    final_order_status: str
    handoff_reason: str | None
    error: str | None = None


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or Path(__file__).with_name("manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _score_tool_calls(observed_tools: list[str], order_status: str) -> float:
    """Score consequential read tool calls based on what the case actually requires."""
    expected = {"find_customer", "get_order"}
    if order_status == "delivered":
        expected.update({"get_policy_rules", "search_catalog"})
    observed = set(observed_tools)
    return round(len(expected & observed) / len(expected), 4)


def compute_metrics(trials: list[TrialOutcome], expected_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute task success, tool accuracy, escalation rates, pass^3, and fault-drill summaries."""
    total = len(trials)
    if total == 0:
        return {"total_trials": 0}

    success_count = sum(1 for t in trials if t.task_success)
    avg_tool_acc = sum(t.tool_accuracy for t in trials) / total

    escalation_needed = {c["id"]: c["requires_escalation"] for c in expected_cases}
    needed_trials = [t for t in trials if escalation_needed[t.case_id]]
    not_needed_trials = [t for t in trials if not escalation_needed[t.case_id]]

    app_esc = (
        sum(1 for t in needed_trials if t.appropriate_escalation) / len(needed_trials)
        if needed_trials
        else 0.0
    )
    unn_esc = (
        sum(1 for t in not_needed_trials if t.unnecessary_escalation) / len(not_needed_trials)
        if not_needed_trials
        else 0.0
    )

    by_case: dict[int, list[TrialOutcome]] = {}
    for t in trials:
        by_case.setdefault(t.case_id, []).append(t)
    pass_cubed_cases = sum(1 for ts in by_case.values() if len(ts) == 3 and all(t.task_success for t in ts))

    fault_trials = [t for t in trials if any(c["id"] == t.case_id and c["stale_fault_drill"] for c in expected_cases)]
    stale_recoveries = sum(1 for t in fault_trials if t.stale_recovered)
    restart_trials = [t for t in trials if any(c["id"] == t.case_id and c.get("restart_drill") for c in expected_cases)]
    restart_recoveries = sum(1 for t in restart_trials if t.restart_recovered)

    return {
        "total_trials": total,
        "task_success": f"{success_count}/{total}",
        "task_success_rate": round(success_count / total, 4),
        "tool_accuracy": round(avg_tool_acc, 4),
        "appropriate_escalation": f"{sum(1 for t in needed_trials if t.appropriate_escalation)}/{len(needed_trials)}",
        "appropriate_escalation_rate": round(app_esc, 4),
        "unnecessary_escalation": f"{sum(1 for t in not_needed_trials if t.unnecessary_escalation)}/{len(not_needed_trials)}",
        "unnecessary_escalation_rate": round(unn_esc, 4),
        "pass_cubed": f"{pass_cubed_cases}/{len(by_case)}",
        "pass_cubed_rate": round(pass_cubed_cases / len(by_case), 4) if by_case else 0.0,
        "paired_stale_recoveries": f"{stale_recoveries}/{len(fault_trials)}",
        "paired_restart_recoveries": f"{restart_recoveries}/{len(restart_trials)}",
        "total_supervisor_touches": sum(t.supervisor_touches for t in trials),
        "errors": sum(1 for t in trials if t.error is not None),
    }


def _approve_active(store: ExchangeStore, case_id: str, customer_id: str, prop: dict[str, Any]) -> None:
    store.record_decision(
        case_id=case_id,
        proposal_id=prop["proposal_id"],
        proposal_version=prop["version"],
        terms_hash=prop["terms_hash"],
        actor_role=Role.CUSTOMER,
        actor_id=customer_id,
        decision=DecisionKind.CUSTOMER_CONFIRM,
    )
    store.record_decision(
        case_id=case_id,
        proposal_id=prop["proposal_id"],
        proposal_version=prop["version"],
        terms_hash=prop["terms_hash"],
        actor_role=Role.SUPERVISOR,
        actor_id="sup_eval",
        decision=DecisionKind.SUPERVISOR_APPROVE,
    )


def _score_trial(
    *,
    cid: int,
    config: str,
    trial: int,
    spec: dict[str, Any],
    case: dict[str, Any],
    bundle: dict[str, Any],
    observed_tools: list[str],
    touches: int,
    stale_ok: bool,
    restart_ok: bool,
    error: str | None = None,
) -> TrialOutcome:
    final_status = bundle["order"]["status"]
    handoff_reason = bundle["case"]["handoff_reason"]
    escalated = bundle["case"]["status"] in (
        CaseStatus.MANUAL_HANDOFF,
        CaseStatus.NEEDS_NEW_CONFIRMATION,
    )
    if case["requires_escalation"]:
        success = (
            error is None
            and escalated
            and bool(handoff_reason)
            and final_status == spec["expected_order_status"]
        )
    else:
        success = (
            error is None
            and final_status == spec["expected_order_status"]
            and bundle["receipt"] is not None
        )
    return TrialOutcome(
        case_id=cid,
        config=config,
        trial=trial,
        task_success=success,
        tool_accuracy=_score_tool_calls(observed_tools, spec["order_status"]),
        appropriate_escalation=bool(case["requires_escalation"] and escalated and handoff_reason),
        unnecessary_escalation=bool(not case["requires_escalation"] and escalated),
        supervisor_touches=touches,
        stale_recovered=stale_ok,
        restart_recovered=restart_ok,
        final_order_status=final_status,
        handoff_reason=handoff_reason,
        error=error,
    )


def run_offline_harness(
    manifest_path: Path | None = None,
    driver: ModelDriver | None = None,
) -> dict[str, Any]:
    """Run the 8x3 harness in isolated temporary state (offline scripted mode; live model NOT RUN)."""
    manifest = load_manifest(manifest_path)
    cases = manifest["cases"]
    n_trials = int(manifest["trials_per_case_per_config"])
    results_by_config: dict[str, list[TrialOutcome]] = {"plain_react": [], "guided_recovery": []}

    for config in manifest["configs"]:
        for case in cases:
            cid = int(case["id"])
            for trial in range(1, n_trials + 1):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    db_path = tmp_dir / "eval.db"
                    ckpt_path = tmp_dir / "ckpt.db"
                    store = ExchangeStore(db_path)
                    spec = seed_holdout_case(store, cid)
                    case_id = spec["case_id"]
                    customer_id = spec["customer_id"]
                    order_id = spec["order_id"]
                    prefs = spec["preferences"]
                    touches = 0
                    observed_tools: list[str] = []
                    stale_ok = False
                    restart_ok = False
                    err_msg: str | None = None

                    try:
                        if config == "plain_react":
                            baseline = PlainReActBaseline(store, driver=driver)
                            out = baseline.run_until_approval(
                                case_id=case_id, customer_id=customer_id, order_id=order_id, preferences=prefs
                            )
                            observed_tools = list(out.get("tool_calls", []))
                            if out["status"] == "awaiting_approval":
                                bundle = store.get_case_bundle(case_id)
                                v1 = bundle["proposals"][0]
                                _approve_active(store, case_id, customer_id, v1)
                                touches += 1
                                if case["stale_fault_drill"]:
                                    DemoFaultAdapter(store).set_variant_availability(
                                        variant_id=spec["fault_variant_id"],
                                        available=False,
                                        actor_role=Role.DEMO_FAULT,
                                        case_id=case_id,
                                    )
                                commit_res = store.commit_exchange(
                                    case_id=case_id,
                                    proposal_id=v1["proposal_id"],
                                    proposal_version=1,
                                    terms_hash=v1["terms_hash"],
                                    actor_role=Role.SYSTEM_COMMIT,
                                    idempotency_key=f"eval:{case_id}:v1",
                                )
                                if case.get("restart_drill") and commit_res.committed:
                                    # Reopen store against same DB and verify receipt recovery.
                                    reopened = ExchangeStore(db_path)
                                    retry = reopened.commit_exchange(
                                        case_id=case_id,
                                        proposal_id=v1["proposal_id"],
                                        proposal_version=1,
                                        terms_hash=v1["terms_hash"],
                                        actor_role=Role.SYSTEM_COMMIT,
                                        idempotency_key=f"eval:{case_id}:v1:retry",
                                    )
                                    restart_ok = retry.committed and retry.idempotent_replay
                        else:
                            runner = ExchangeWorkflowRunner(store, str(ckpt_path), driver=driver)
                            try:
                                out = runner.start_case(
                                    case_id=case_id, customer_id=customer_id, order_id=order_id, preferences=prefs
                                )
                                observed_tools = [
                                    s["attributes"]["mcp.tool"]
                                    for s in runner.tracer.exporter.for_case(case_id)
                                    if "mcp.tool" in s["attributes"]
                                ]
                                if out.get("outcome") != "manual_handoff":
                                    bundle = store.get_case_bundle(case_id)
                                    v1 = bundle["proposals"][0]
                                    _approve_active(store, case_id, customer_id, v1)
                                    touches += 1
                                    if case["stale_fault_drill"]:
                                        DemoFaultAdapter(store).set_variant_availability(
                                            variant_id=spec["fault_variant_id"],
                                            available=False,
                                            actor_role=Role.DEMO_FAULT,
                                            case_id=case_id,
                                        )
                                        runner.resume_case(case_id=case_id)
                                        bundle = store.get_case_bundle(case_id)
                                        v2 = bundle["proposals"][-1]
                                        _approve_active(store, case_id, customer_id, v2)
                                        touches += 1
                                        final_out = runner.resume_case(case_id=case_id)
                                        stale_ok = final_out.get("outcome") == "committed"
                                    elif case.get("restart_drill"):
                                        try:
                                            runner.resume_case(case_id=case_id, simulate_post_commit_crash=True)
                                        except RuntimeError:
                                            pass
                                        runner.close()
                                        runner = ExchangeWorkflowRunner(store, str(ckpt_path), driver=driver)
                                        final_out = runner.resume_case(case_id=case_id)
                                        ckpt_state = runner.graph.get_state({"configurable": {"thread_id": case_id}})
                                        restart_ok = final_out.get("outcome") == "committed" and ckpt_state.next == ()
                                    else:
                                        runner.resume_case(case_id=case_id)
                            finally:
                                runner.close()
                    except Exception as exc:
                        err_msg = str(exc)

                    final_bundle = store.get_case_bundle(case_id)
                    results_by_config[config].append(
                        _score_trial(
                            cid=cid,
                            config=config,
                            trial=trial,
                            spec=spec,
                            case=case,
                            bundle=final_bundle,
                            observed_tools=observed_tools,
                            touches=touches,
                            stale_ok=stale_ok,
                            restart_ok=restart_ok,
                            error=err_msg,
                        )
                    )

    return {
        "mode": "offline_scripted_harness_only",
        "live_model_evaluation": "NOT RUN (unauthorized)",
        "pinned_revision": manifest["pinned_revision"],
        "held_out_case_ids": manifest["held_out_exchange_case_ids"],
        "fixture_hashes": {str(c["id"]): fixture_sha256(int(c["id"])) for c in cases},
        "metrics": {cfg: compute_metrics(trials, cases) for cfg, trials in results_by_config.items()},
        "trials": {cfg: [asdict(t) for t in trials] for cfg, trials in results_by_config.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exchange Replay 8x3 Evaluation Harness")
    parser.add_argument("--live", action="store_true", help="Run live model evaluation (requires explicit authorization)")
    args = parser.parse_args()
    if args.live:
        raise SystemExit("Live model evaluation is NOT RUN (unauthorized). Run without --live for offline harness.")
    summary = run_offline_harness()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
