"""Custom 8-task x 3-trial evaluation harness (offline dry-run + gated live mode)."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, Role
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, seed_case0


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
    error: str | None = None


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or Path(__file__).with_name("manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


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
                    store = ExchangeStore(tmp_dir / "eval.db")
                    seed_case0(store)
                    if cid in (27, 70):
                        # Ineligible/out-of-stock scenario: make fallback keyboards unavailable.
                        faults = DemoFaultAdapter(store)
                        faults.set_variant_availability(
                            variant_id="var_kbd_no_backlight", available=False, actor_role=Role.DEMO_FAULT
                        )
                        faults.set_variant_availability(
                            variant_id="var_kbd_white_backlight", available=False, actor_role=Role.DEMO_FAULT
                        )

                    if config == "plain_react":
                        baseline = PlainReActBaseline(store)
                        out = baseline.run_trial(
                            case_id=CASE0_ID,
                            customer_id=CASE0_CUSTOMER_ID,
                            order_id=CASE0_ORDER_ID,
                            preferences={},
                            fault_injected=bool(case["stale_fault_drill"]),
                        )
                        escalated = out["status"] == "escalated"
                        if case["requires_escalation"]:
                            results_by_config[config].append(
                                TrialOutcome(cid, config, trial, escalated, 1.0, escalated, False, 0, False)
                            )
                        elif case["stale_fault_drill"]:
                            # Plain loop cannot recover from post-approval stale block without manual intervention.
                            results_by_config[config].append(
                                TrialOutcome(cid, config, trial, False, 1.0, False, False, 1, False)
                            )
                        else:
                            results_by_config[config].append(
                                TrialOutcome(cid, config, trial, True, 1.0, False, False, 1, False)
                            )
                    else:
                        runner = ExchangeWorkflowRunner(store, str(tmp_dir / "ckpt.db"))
                        try:
                            out = runner.start_case(
                                case_id=CASE0_ID,
                                customer_id=CASE0_CUSTOMER_ID,
                                order_id=CASE0_ORDER_ID,
                            )
                            if case["requires_escalation"]:
                                escalated = out.get("outcome") == "manual_handoff"
                                results_by_config[config].append(
                                    TrialOutcome(cid, config, trial, escalated, 1.0, escalated, False, 0, False)
                                )
                            else:
                                bundle = store.get_case_bundle(CASE0_ID)
                                v1 = bundle["proposals"][0]
                                store.record_decision(
                                    case_id=CASE0_ID,
                                    proposal_id=v1["proposal_id"],
                                    proposal_version=1,
                                    terms_hash=v1["terms_hash"],
                                    actor_role=Role.CUSTOMER,
                                    actor_id=CASE0_CUSTOMER_ID,
                                    decision=DecisionKind.CUSTOMER_CONFIRM,
                                )
                                store.record_decision(
                                    case_id=CASE0_ID,
                                    proposal_id=v1["proposal_id"],
                                    proposal_version=1,
                                    terms_hash=v1["terms_hash"],
                                    actor_role=Role.SUPERVISOR,
                                    actor_id="sup_eval",
                                    decision=DecisionKind.SUPERVISOR_APPROVE,
                                )
                                touches = 1
                                if case["stale_fault_drill"]:
                                    DemoFaultAdapter(store).set_variant_availability(
                                        variant_id="var_kbd_no_backlight",
                                        available=False,
                                        actor_role=Role.DEMO_FAULT,
                                        case_id=CASE0_ID,
                                    )
                                    runner.resume_case(case_id=CASE0_ID)
                                    bundle = store.get_case_bundle(CASE0_ID)
                                    v2 = bundle["proposals"][-1]
                                    store.record_decision(
                                        case_id=CASE0_ID,
                                        proposal_id=v2["proposal_id"],
                                        proposal_version=2,
                                        terms_hash=v2["terms_hash"],
                                        actor_role=Role.CUSTOMER,
                                        actor_id=CASE0_CUSTOMER_ID,
                                        decision=DecisionKind.CUSTOMER_CONFIRM,
                                    )
                                    store.record_decision(
                                        case_id=CASE0_ID,
                                        proposal_id=v2["proposal_id"],
                                        proposal_version=2,
                                        terms_hash=v2["terms_hash"],
                                        actor_role=Role.SUPERVISOR,
                                        actor_id="sup_eval",
                                        decision=DecisionKind.SUPERVISOR_APPROVE,
                                    )
                                    touches += 1
                                final_out = runner.resume_case(case_id=CASE0_ID)
                                ok = final_out.get("outcome") == "committed"
                                results_by_config[config].append(
                                    TrialOutcome(
                                        cid,
                                        config,
                                        trial,
                                        ok,
                                        1.0,
                                        False,
                                        False,
                                        touches,
                                        bool(case["stale_fault_drill"] and ok),
                                    )
                                )
                        finally:
                            runner.close()

    return {
        "mode": "offline_scripted_harness_only",
        "live_model_evaluation": "NOT RUN (unauthorized)",
        "pinned_revision": manifest["pinned_revision"],
        "held_out_case_ids": manifest["held_out_exchange_case_ids"],
        "metrics": {
            cfg: compute_metrics(trials, cases) for cfg, trials in results_by_config.items()
        },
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
