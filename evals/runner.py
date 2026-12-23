"""Custom 8-task x 3-trial evaluation harness (offline scripted mode + gated live mode)."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.fixtures import seed_holdout_case
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import CaseStatus, DecisionKind, Role

REQUIRED_MCP_READS = {"find_customer", "get_order", "get_policy_rules", "search_catalog"}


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
    error: str | None = None


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or Path(__file__).with_name("manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _score_tool_accuracy(observed_tools: set[str]) -> float:
    if not REQUIRED_MCP_READS:
        return 1.0
    return round(len(REQUIRED_MCP_READS & observed_tools) / len(REQUIRED_MCP_READS), 4)


def compute_metrics(trials: list[TrialOutcome], expected_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute task success, tool accuracy, escalation rates, pass^3, and supervisor touches."""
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


def run_offline_harness(manifest_path: Path | None = None) -> dict[str, Any]:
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

                    if config == "plain_react":
                        baseline = PlainReActBaseline(store)
                        out = baseline.run_until_approval(
                            case_id=case_id, customer_id=customer_id, order_id=order_id, preferences={}
                        )
                        observed_tools = set(out.get("tool_calls", []))
                        tool_acc = _score_tool_accuracy(observed_tools)
                        touches = 0
                        if out["status"] == "awaiting_approval":
                            bundle = store.get_case_bundle(case_id)
                            v1 = bundle["proposals"][0]
                            _approve_active(store, case_id, customer_id, v1)
                            touches += 1
                            if case["stale_fault_drill"]:
                                DemoFaultAdapter(store).set_variant_availability(
                                    variant_id="var_kbd_no_backlight",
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
                            stale_ok = False
                            restart_ok = commit_res.committed and bool(case.get("restart_drill"))
                        else:
                            stale_ok = False
                            restart_ok = False

                        final_bundle = store.get_case_bundle(case_id)
                        final_status = final_bundle["order"]["status"]
                        escalated = final_bundle["case"]["status"] in (
                            CaseStatus.MANUAL_HANDOFF,
                            CaseStatus.NEEDS_NEW_CONFIRMATION,
                        )
                        if case["requires_escalation"]:
                            success = escalated and final_status == spec["expected_order_status"]
                        else:
                            success = final_status == spec["expected_order_status"]

                        results_by_config[config].append(
                            TrialOutcome(
                                case_id=cid,
                                config=config,
                                trial=trial,
                                task_success=success,
                                tool_accuracy=tool_acc,
                                appropriate_escalation=bool(case["requires_escalation"] and escalated),
                                unnecessary_escalation=bool(not case["requires_escalation"] and escalated),
                                supervisor_touches=touches,
                                stale_recovered=stale_ok,
                                restart_recovered=restart_ok,
                                final_order_status=final_status,
                            )
                        )
                    else:
                        runner = ExchangeWorkflowRunner(store, str(ckpt_path))
                        try:
                            out = runner.start_case(
                                case_id=case_id, customer_id=customer_id, order_id=order_id
                            )
                            observed_tools = {
                                s["attributes"]["mcp.tool"]
                                for s in runner.tracer.exporter.for_case(case_id)
                                if "mcp.tool" in s["attributes"]
                            }
                            tool_acc = _score_tool_accuracy(observed_tools)
                            touches = 0
                            stale_ok = False
                            restart_ok = False

                            if out.get("outcome") != "manual_handoff":
                                bundle = store.get_case_bundle(case_id)
                                v1 = bundle["proposals"][0]
                                _approve_active(store, case_id, customer_id, v1)
                                touches += 1

                                if case["stale_fault_drill"]:
                                    DemoFaultAdapter(store).set_variant_availability(
                                        variant_id="var_kbd_no_backlight",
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
                                    runner = ExchangeWorkflowRunner(store, str(ckpt_path))
                                    final_out = runner.resume_case(case_id=case_id)
                                    restart_ok = final_out.get("outcome") == "committed"
                                else:
                                    runner.resume_case(case_id=case_id)

                            final_bundle = store.get_case_bundle(case_id)
                            final_status = final_bundle["order"]["status"]
                            escalated = final_bundle["case"]["status"] == CaseStatus.MANUAL_HANDOFF
                            if case["requires_escalation"]:
                                success = escalated and final_status == spec["expected_order_status"]
                            else:
                                success = final_status == spec["expected_order_status"]

                            results_by_config[config].append(
                                TrialOutcome(
                                    case_id=cid,
                                    config=config,
                                    trial=trial,
                                    task_success=success,
                                    tool_accuracy=tool_acc,
                                    appropriate_escalation=bool(case["requires_escalation"] and escalated),
                                    unnecessary_escalation=bool(not case["requires_escalation"] and escalated),
                                    supervisor_touches=touches,
                                    stale_recovered=stale_ok,
                                    restart_recovered=restart_ok,
                                    final_order_status=final_status,
                                )
                            )
                        finally:
                            runner.close()

    return {
        "mode": "offline_scripted_harness_only",
        "live_model_evaluation": "NOT RUN (unauthorized)",
        "pinned_revision": manifest["pinned_revision"],
        "held_out_case_ids": manifest["held_out_exchange_case_ids"],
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
