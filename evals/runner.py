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
    restart_recovered: bool
    final_order_status: str
    handoff_reason: str | None
    error: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    communications: list[str] | None = None


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or Path(__file__).with_name("manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _score_tool_calls(calls: list[dict[str, Any]], spec: dict[str, Any]) -> float:
    def correct(call: dict[str, Any]) -> bool:
        name, args, result = call["name"], call["arguments"], call["result"]
        if call.get("error") or (isinstance(result, dict) and "error" in result):
            return False
        if name == "find_customer":
            return args == {"customer_id": spec["customer_id"]} and result.get("customer_id") == spec["customer_id"]
        if name == "get_order":
            return (args.get("customer_id") == spec["customer_id"] and args.get("order_id") in spec["order_ids"]
                    and result.get("order_id") == args.get("order_id"))
        if name == "search_catalog":
            return (args.get("category") in spec["product_ids"] and isinstance(result, list)
                    and all(row.get("category") == args["category"] for row in result))
        if name == "get_variant_availability":
            return args.get("variant_id") in spec["variant_ids"] and result.get("variant_id") == args.get("variant_id")
        return name == "get_policy_rules" and args == {} and result.get("policy_version") == "retail-v1"

    return round(sum(correct(call) for call in calls) / len(calls), 4) if calls else 0.0


def _observe_mcp(mcp: Any, calls: list[dict[str, Any]]) -> None:
    original = mcp.call_tool

    def observed(name: str, arguments: dict[str, Any]) -> Any:
        try:
            result = original(name, arguments)
        except Exception as exc:
            calls.append({"name": name, "arguments": dict(arguments), "result": None, "error": str(exc)})
            raise
        calls.append({"name": name, "arguments": dict(arguments), "result": result, "error": None})
        return result

    mcp.call_tool = observed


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
    observed_tools: list[dict[str, Any]],
    communications: list[str],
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
        receipt = bundle["receipt"]
        proposal = next((p for p in bundle["proposals"] if receipt and p["proposal_id"] == receipt["proposal_id"]), None)
        expected = spec["expected_exchange"]
        success = (
            error is None and final_status == spec["expected_order_status"] and proposal is not None
            and [p["old_item_id"] for p in proposal["item_pairs"]] == expected["item_ids"]
            and [p["new_item_id"] for p in proposal["item_pairs"]] == expected["new_item_ids"]
            and proposal["payment_method_id"] == expected["payment_method_id"]
            and proposal["refund_cents"] == spec["expected_refund_cents"]
            and receipt["refund_cents"] == spec["expected_refund_cents"]
            and spec["identity_consistent"]
            and all(any(required in message for message in communications) for required in spec["communicate_info"])
        )
    return TrialOutcome(
        case_id=cid,
        config=config,
        trial=trial,
        task_success=success,
        tool_accuracy=_score_tool_calls(observed_tools, spec),
        appropriate_escalation=bool(case["requires_escalation"] and escalated and handoff_reason),
        unnecessary_escalation=bool(not case["requires_escalation"] and escalated),
        supervisor_touches=touches,
        stale_recovered=stale_ok,
        restart_recovered=restart_ok,
        final_order_status=final_status,
        handoff_reason=handoff_reason,
        error=error,
        tool_calls=observed_tools,
        communications=communications,
    )


def run_fault_drill(config: str, kind: str) -> dict[str, Any]:
    """Run a synthetic case-0 fault separately from the held-out base trials."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path, ckpt_path = Path(tmp) / "exchange.db", Path(tmp) / "checkpoint.db"
        store = ExchangeStore(db_path)
        seed_case0(store)
        runner = None
        touches = 0
        try:
            if config == "guided_recovery":
                runner = ExchangeWorkflowRunner(store, str(ckpt_path))
                runner.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID)
            else:
                PlainReActBaseline(store).run_until_approval(
                    case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences={}
                )
            v1 = store.get_case_bundle(CASE0_ID)["proposals"][0]
            _approve_active(store, CASE0_ID, CASE0_CUSTOMER_ID, v1)
            touches += 1
            if kind == "stale_stock":
                DemoFaultAdapter(store).set_variant_availability(
                    variant_id="var_kbd_no_backlight", available=False, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID
                )
                if runner:
                    runner.resume_case(case_id=CASE0_ID)
                else:
                    store.commit_exchange(case_id=CASE0_ID, proposal_id=v1["proposal_id"], proposal_version=1,
                                          terms_hash=v1["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="drill-v1")
                blocked = store.get_case_bundle(CASE0_ID)
                blocked_ok = (blocked["order"]["status"] == "delivered" and blocked["order"]["version"] == 1
                              and any(a["event_type"] == "blocked" for a in blocked["audit_events"]))
                if runner and len(blocked["proposals"]) == 2:
                    v2 = blocked["proposals"][-1]
                    _approve_active(store, CASE0_ID, CASE0_CUSTOMER_ID, v2)
                    touches += 1
                    runner.resume_case(case_id=CASE0_ID)
                final = store.get_case_bundle(CASE0_ID)
                recovered = bool(blocked_ok and final["receipt"] and final["receipt"]["refund_cents"] == 4088
                                 and final["receipt"]["proposal_version"] == 2)
            elif kind == "restart":
                if runner:
                    try:
                        runner.resume_case(case_id=CASE0_ID, simulate_post_commit_crash=True)
                    except RuntimeError as exc:
                        if str(exc) != "Simulated crash after DB commit before checkpoint completion":
                            raise
                    before = store.get_case_bundle(CASE0_ID)["receipt"]
                    runner.close()
                    runner = ExchangeWorkflowRunner(ExchangeStore(db_path), str(ckpt_path))
                    after = runner.resume_case(case_id=CASE0_ID)
                    terminal = runner.graph.get_state({"configurable": {"thread_id": CASE0_ID}}).next == ()
                    recovered = bool(before and after.get("receipt_id") == before["receipt_id"] and terminal)
                else:
                    first = store.commit_exchange(case_id=CASE0_ID, proposal_id=v1["proposal_id"], proposal_version=1,
                                                  terms_hash=v1["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="drill-v1")
                    reopened = ExchangeStore(db_path)
                    retry = reopened.commit_exchange(case_id=CASE0_ID, proposal_id=v1["proposal_id"], proposal_version=1,
                                                     terms_hash=v1["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key="drill-v1")
                    recovered = bool(first.receipt and retry.receipt and retry.idempotent_replay
                                     and first.receipt.receipt_id == retry.receipt.receipt_id)
            else:
                raise ValueError(f"Unknown drill: {kind}")
            final = ExchangeStore(db_path).get_case_bundle(CASE0_ID)
            commits = sum(a["event_type"] == "committed" for a in final["audit_events"])
            return {"config": config, "kind": kind, "recovered": recovered and commits == 1,
                    "order_status": final["order"]["status"], "committed_audits": commits, "supervisor_touches": touches, "error": None}
        except Exception as exc:
            return {"config": config, "kind": kind, "recovered": False, "supervisor_touches": touches,
                    "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if runner:
                runner.close()


def run_offline_harness(
    manifest_path: Path | None = None,
    driver: ModelDriver | None = None,
) -> dict[str, Any]:
    """Run the 8x3 harness in isolated temporary state (offline scripted mode; live model NOT RUN)."""
    manifest = load_manifest(manifest_path)
    cases = manifest["cases"]
    for case in cases:
        if fixture_sha256(case["id"]) != case["fixture_sha256"]:
            raise ValueError(f"Pinned fixture digest mismatch for case {case['id']}")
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
                    observed_tools: list[dict[str, Any]] = []
                    communications: list[str] = []
                    stale_ok = False
                    restart_ok = False
                    err_msg: str | None = None

                    try:
                        if config == "plain_react":
                            baseline = PlainReActBaseline(store, driver=driver)
                            _observe_mcp(baseline.mcp, observed_tools)
                            out = baseline.run_until_approval(
                                case_id=case_id, customer_id=customer_id, order_id=order_id, preferences=prefs
                            )
                            if out["status"] == "awaiting_approval":
                                bundle = store.get_case_bundle(case_id)
                                v1 = bundle["proposals"][0]
                                _approve_active(store, case_id, customer_id, v1)
                                touches += 1
                                store.commit_exchange(
                                    case_id=case_id,
                                    proposal_id=v1["proposal_id"],
                                    proposal_version=1,
                                    terms_hash=v1["terms_hash"],
                                    actor_role=Role.SYSTEM_COMMIT,
                                    idempotency_key=f"eval:{case_id}:v1",
                                )
                        else:
                            runner = ExchangeWorkflowRunner(store, str(ckpt_path), driver=driver)
                            _observe_mcp(runner.mcp, observed_tools)
                            try:
                                out = runner.start_case(
                                    case_id=case_id, customer_id=customer_id, order_id=order_id, preferences=prefs
                                )
                                if out.get("outcome") != "manual_handoff":
                                    bundle = store.get_case_bundle(case_id)
                                    v1 = bundle["proposals"][0]
                                    _approve_active(store, case_id, customer_id, v1)
                                    touches += 1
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
                            communications=communications,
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
        "fault_drills": [
            {**run_fault_drill(config, kind), "trial": trial}
            for config in manifest["configs"]
            for kind in ("stale_stock", "restart")
            for trial in range(1, n_trials + 1)
        ],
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
