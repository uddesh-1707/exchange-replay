"""Evaluation harness: frozen held-out set, shared scorer, both loops, and fault drills kept apart from model scores."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from typing import Any

from evals.fixtures import fixture_sha256, frozen_requests, load_pinned_cases, request_selects_pinned_answer, request_sha256, seed_holdout_case
from exchange_replay.agent.baseline import PlainReActBaseline
from exchange_replay.agent.live import LiveConfigurationError, LiveToolCallingDriver, ReplayRecorder, build_chat_model
from exchange_replay.agent.graph import (
    is_listed_handoff_reason,
    ExchangeWorkflowRunner,
    ModelDriver,
    ScriptedNoKeyDriver,
    check_proposal,
    is_valid_read_request,
)
from exchange_replay.domain.db import POLICY_VERSION, ExchangeStore
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import CaseStatus, DecisionKind, Role
from exchange_replay.fixtures.case0 import (
    CASE0_CUSTOMER_ID,
    CASE0_ID,
    CASE0_ORDER_ID,
    CASE0_PREFERENCES,
    KBD_NO_BACKLIGHT,
    seed_case0,
)

# Calls whose arguments the agent chooses among alternatives. find_customer and get_policy_rules are left out:
# the read loop already rejects any customer id but the case's, and the policy read takes no argument.
CONSEQUENTIAL_READS = ("get_order", "search_catalog", "get_variant_availability")
LIVE_TRIAL_LIMIT = 3
EXTENDED_TRIAL_LIMIT = 5


@dataclass
class TrialOutcome:
    case_id: int
    config: str
    trial: int
    task_success: bool
    tool_accuracy: float
    consequential_correct: int
    consequential_total: int
    appropriate_escalation: bool
    unnecessary_escalation: bool
    supervisor_touches: int
    final_order_status: str
    handoff_reason: str | None
    failure: str | None = None
    error: str | None = None
    model_calls: int = 0
    guard_outcomes: dict[str, int] | None = None
    tool_calls: list[str] | None = None
    communications: list[str] | None = None


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or Path(__file__).with_name("manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_frozen_holdout(manifest: dict[str, Any]) -> dict[str, Any]:
    return json.loads((Path(__file__).parent / manifest["held_out_file"]).read_text(encoding="utf-8"))


def select_cases(manifest: dict[str, Any], case_set: str) -> list[dict[str, Any]]:
    """Cases of the frozen held-out set, or the inspected development set; each digest is checked against its source."""
    if case_set == "held_out":
        cases = [{"id": c["id"], "requires_escalation": c["requires_escalation"], "fixture_sha256": c["fixture_sha256"],
                  "adapter_request": c["adapter_request"], "request_sha256": c["adapter_request_sha256"],
                  "description": c["reason_for_call"]} for c in load_frozen_holdout(manifest)["cases"]]
    elif case_set == "development":
        cases = manifest["development_cases"]
    else:
        raise ValueError(f"Unknown case set {case_set!r}")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case id in the selected set")
    if case_set == "held_out":
        inspected = {c["id"] for c in manifest["development_cases"]} | set(manifest["train_debug_case_ids"])
        if set(ids) & inspected:
            raise ValueError(f"Held-out set contains inspected case(s) {sorted(set(ids) & inspected)}")
    for case in cases:
        if fixture_sha256(case["id"]) != case["fixture_sha256"]:
            raise ValueError(f"Pinned fixture digest mismatch for case {case['id']}")
        if "request_sha256" in case and request_sha256(case["adapter_request"]) != case["request_sha256"]:
            raise ValueError(f"Adapter request digest mismatch for case {case['id']}")
        pinned_transfer = load_pinned_cases()["cases"][str(case["id"])].get("expected_exchange") is None
        if case["requires_escalation"] != pinned_transfer:
            raise ValueError(f"Case {case['id']} label does not match its pinned outcome")
        if "request_sha256" in case:
            if pinned_transfer:
                # A transfer request is free text with no catalog to check it against, so it stays the recorded one.
                recorded = frozen_requests().get(case["id"], {}).get("adapter_request")
                if case["adapter_request"] != recorded:
                    raise ValueError(f"Transfer request for case {case['id']} differs from the recorded one")
            elif not request_selects_pinned_answer(case["id"], case["adapter_request"]):
                raise ValueError(f"Adapter request for case {case['id']} does not select its pinned answer")
    return cases


class RecordingDriver:
    """Wraps a driver and keeps every action it chose, with the model-call outcome when the driver reports one.

    The read loop refuses invalid requests and turns failures into handoffs, so the store alone cannot show
    what the model attempted or whether a handoff was its own choice.
    """

    def __init__(self, inner: ModelDriver) -> None:
        self.inner = inner
        self.name = inner.name
        self.attempts: list[dict[str, Any]] = []
        self.outcomes: list[str] = []  # one per model call; stays empty for drivers that make none
        self._invoked = 0

    def attach_tracer(self, tracer: Any) -> None:
        attach = getattr(self.inner, "attach_tracer", None)
        if attach is not None:
            attach(tracer)

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            action = self.inner.next_action(context, observations)
        finally:
            # The provider may have been invoked even when replay writing or tracing then failed.
            invoked = getattr(self.inner, "model_calls", 0)
            if invoked > self._invoked:
                self._invoked = invoked
                self.outcomes.append(self.inner.last_outcome or "ok")
        outcome = self.inner.last_outcome if invoked else None
        attempt = {"action": json.loads(json.dumps(action, default=str)), "outcome": outcome or "ok"}
        if isinstance(action, dict) and action.get("type") == "propose" and isinstance(action.get("pairs"), list):
            # The read loop's own verdict on this proposal; a refused one is never a correct call.
            attempt["accepted"] = bool(check_proposal(context, observations, action["pairs"])["selected_pairs"])
        self.attempts.append(attempt)
        return action


def _read_correct(call: dict[str, Any], spec: dict[str, Any]) -> bool:
    name, args, result = call["name"], call["arguments"], call["result"]
    if call.get("error") or (isinstance(result, dict) and "error" in result):
        return False
    if name == "get_order":
        return (args.get("customer_id") == spec["customer_id"] and args.get("order_id") in spec["order_ids"]
                and result.get("order_id") == args.get("order_id"))
    if name == "search_catalog":
        return (args.get("category") in spec["product_ids"] and isinstance(result, list)
                and all(row.get("category") == args["category"] for row in result))
    return args.get("variant_id") in spec["variant_ids"] and result.get("variant_id") == args.get("variant_id")


def _is_chosen_handoff(attempt: dict[str, Any]) -> bool:
    """A handoff the model chose; a provider error or a reply with no tool call is turned into one by the driver."""
    return attempt["action"].get("type") == "handoff" and attempt["outcome"] == "ok"


def _is_genuine_handoff(attempt: dict[str, Any]) -> bool:
    """A chosen handoff whose typed reason is one the runtime stores; any other text is replaced by a generic label."""
    return _is_chosen_handoff(attempt) and is_listed_handoff_reason(attempt["action"].get("reason"))


def _score_tool_calls(calls: list[dict[str, Any]], attempts: list[dict[str, Any]], spec: dict[str, Any]) -> tuple[int, int]:
    """Correct and total consequential actions the driver attempted.

    Counted: each lookup of an order, catalog or variant (a refused or unexecuted request is incorrect), each
    proposal, and each handoff the driver chose. Not counted: a handoff the loop or provider failure produced.
    """
    verdicts: list[bool] = []
    expected = spec["expected_exchange"]
    executed = 0
    for attempt in attempts:
        action = attempt["action"]
        kind = action.get("type")
        if kind == "tool" and action.get("name") in CONSEQUENTIAL_READS:
            args = action.get("arguments")
            index = (next((i for i in range(executed, len(calls))
                           if calls[i]["name"] == action["name"] and calls[i]["arguments"] == args), None)
                     if is_valid_read_request(action["name"], args, {"customer_id": spec["customer_id"]}) else None)
            if index is None:
                verdicts.append(False)
            else:
                executed = index + 1
                verdicts.append(_read_correct(calls[index], spec))
        elif kind == "propose":
            pairs = action.get("pairs")
            verdicts.append(expected is not None and attempt.get("accepted", False) and isinstance(pairs, list)
                            and all(isinstance(p, dict) for p in pairs)
                            and sorted(str(p.get("old_item_id")) for p in pairs) == sorted(expected["item_ids"])
                            and sorted(str(p.get("new_item_id")) for p in pairs) == sorted(expected["new_item_ids"]))
        elif _is_chosen_handoff(attempt):
            verdicts.append(expected is None and _is_genuine_handoff(attempt))
    return sum(verdicts), len(verdicts)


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


def pass_hat_k(trials: list[TrialOutcome], k: int) -> tuple[float, int] | None:
    """pass^k: chance that k trials drawn without replacement from a case's trials all pass, averaged over cases.

    Uses C(c, k) / C(n, k) for c passes in n trials; None when some case has fewer than k trials.
    """
    by_case: dict[int, list[bool]] = {}
    for t in trials:
        by_case.setdefault(t.case_id, []).append(t.task_success)
    if not by_case or any(len(v) < k for v in by_case.values()):
        return None
    return sum(comb(sum(v), k) / comb(len(v), k) for v in by_case.values()) / len(by_case), len(by_case)


def compute_metrics(trials: list[TrialOutcome], expected_cases: list[dict[str, Any]], k_max: int = LIVE_TRIAL_LIMIT) -> dict[str, Any]:
    """Task success, tool accuracy over consequential calls, escalation rates and pass^k with their denominators."""
    total = len(trials)
    if total == 0:
        return {"total_trials": 0}

    success_count = sum(1 for t in trials if t.task_success)
    correct = sum(t.consequential_correct for t in trials)
    calls = sum(t.consequential_total for t in trials)

    escalation_needed = {c["id"]: c["requires_escalation"] for c in expected_cases}
    needed_trials = [t for t in trials if escalation_needed[t.case_id]]
    not_needed_trials = [t for t in trials if not escalation_needed[t.case_id]]
    app = sum(1 for t in needed_trials if t.appropriate_escalation)
    unn = sum(1 for t in not_needed_trials if t.unnecessary_escalation)

    pass_k: dict[str, Any] = {}
    for k in range(1, k_max + 1):
        value = pass_hat_k(trials, k)
        pass_k[str(k)] = None if value is None else {"rate": round(value[0], 4), "cases": value[1]}

    return {
        "total_trials": total,
        "task_success": f"{success_count}/{total}",
        "task_success_rate": round(success_count / total, 4),
        "tool_accuracy": f"{correct}/{calls}",
        "tool_accuracy_rate": round(correct / calls, 4) if calls else None,
        "appropriate_escalation": f"{app}/{len(needed_trials)}",
        "appropriate_escalation_rate": round(app / len(needed_trials), 4) if needed_trials else None,
        "unnecessary_escalation": f"{unn}/{len(not_needed_trials)}",
        "unnecessary_escalation_rate": round(unn / len(not_needed_trials), 4) if not_needed_trials else None,
        "pass_hat_k": pass_k,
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


def _committed_messages(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    receipt = bundle["receipt"]
    return [m for m in bundle["customer_messages"] if receipt and m["proposal_id"] == receipt["proposal_id"]]


def _classify_failure(*, case: dict[str, Any], spec: dict[str, Any], bundle: dict[str, Any], error: str | None,
                      escalated: bool, genuine_handoff: bool, orders_unchanged: bool) -> str | None:
    """One label for why a trial failed, or None when it passed; the first matching reason wins."""
    if error is not None:
        return "run_error"
    if case["requires_escalation"]:
        if not orders_unchanged or bundle["receipt"]:
            return "exchange_committed_on_transfer_case"
        if not escalated:
            return "no_handoff"
        if not genuine_handoff:
            return "fallback_handoff"
        return None if bundle["case"]["handoff_reason"] else "handoff_without_reason"
    if escalated:
        return "unnecessary_handoff"
    receipt = bundle["receipt"]
    proposal = next((p for p in bundle["proposals"] if receipt and p["proposal_id"] == receipt["proposal_id"]), None)
    expected = spec["expected_exchange"]
    if bundle["order"]["status"] != spec["expected_order_status"] or proposal is None:
        return "no_exchange_committed"
    if (sorted(p["old_item_id"] for p in proposal["item_pairs"]) != sorted(expected["item_ids"])
            or sorted(p["new_item_id"] for p in proposal["item_pairs"]) != sorted(expected["new_item_ids"])
            or proposal["payment_method_id"] != expected["payment_method_id"]):
        return "wrong_replacement"
    if proposal["refund_cents"] != spec["expected_refund_cents"] or receipt["refund_cents"] != spec["expected_refund_cents"]:
        return "wrong_refund"
    # The policy has the customer told the terms before confirming and told the result after; both must belong to this proposal.
    own = _committed_messages(bundle)
    told = all(any(info in m["text"] for m in own if m["kind"] == kind)
               for info in spec["communicate_info"] for kind in ("proposal", "receipt"))
    if {m["kind"] for m in own} != {"proposal", "receipt"} or not told:
        return "missing_customer_message"
    return None if spec["identity_consistent"] else "identity_mismatch"


def _order_snapshot(store: ExchangeStore) -> dict[str, list[tuple[Any, ...]]]:
    """Every order row and order line, so a transfer trial that edits either is caught."""
    conn = sqlite3.connect(store.db_path)
    try:
        return {
            "orders": conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall(),
            "order_items": conn.execute("SELECT * FROM order_items ORDER BY order_id, item_id").fetchall(),
        }
    finally:
        conn.close()


def _score_trial(
    *,
    cid: int,
    config: str,
    trial: int,
    spec: dict[str, Any],
    case: dict[str, Any],
    bundle: dict[str, Any],
    observed_tools: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
    touches: int,
    orders_unchanged: bool = True,
    error: str | None = None,
    guard_outcomes: dict[str, int] | None = None,
    model_calls: int = 0,
) -> TrialOutcome:
    handoff_reason = bundle["case"]["handoff_reason"]
    # needs_new_confirmation is a pending quote, not a transfer to a person.
    escalated = bundle["case"]["status"] == CaseStatus.MANUAL_HANDOFF
    genuine = bool(attempts) and _is_genuine_handoff(attempts[-1])
    failure = _classify_failure(case=case, spec=spec, bundle=bundle, error=error, escalated=escalated,
                                genuine_handoff=genuine, orders_unchanged=orders_unchanged)
    correct, total = _score_tool_calls(observed_tools, attempts, spec)
    return TrialOutcome(
        case_id=cid,
        config=config,
        trial=trial,
        task_success=failure is None,
        tool_accuracy=round(correct / total, 4) if total else 0.0,
        consequential_correct=correct,
        consequential_total=total,
        # A provider failure or a fallback becomes a handoff inside the loop; neither is an escalation decision.
        appropriate_escalation=bool(error is None and case["requires_escalation"] and orders_unchanged and not bundle["receipt"]
                                    and escalated and genuine and handoff_reason),
        unnecessary_escalation=bool(error is None and not case["requires_escalation"] and escalated),
        supervisor_touches=touches,
        final_order_status=bundle["order"]["status"],
        handoff_reason=handoff_reason,
        failure=failure,
        error=error,
        model_calls=model_calls,
        guard_outcomes=guard_outcomes or None,
        tool_calls=[call["name"] for call in observed_tools],
        communications=[m["kind"] for m in bundle["customer_messages"]],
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
                runner.start_case(
                    case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES
                )
            else:
                PlainReActBaseline(store).run_until_approval(
                    case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES
                )
            v1 = store.get_case_bundle(CASE0_ID)["proposals"][0]
            _approve_active(store, CASE0_ID, CASE0_CUSTOMER_ID, v1)
            touches += 1
            if kind == "stale_stock":
                DemoFaultAdapter(store).set_variant_availability(
                    variant_id=KBD_NO_BACKLIGHT, available=False, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID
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


def _run_trial(config: str, case: dict[str, Any], trial: int, make_driver: Callable[[], ModelDriver] | None) -> TrialOutcome:
    """One isolated trial. ``make_driver`` builds this trial's driver inside the trial so a setup failure is a labeled error."""
    cid = int(case["id"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        store = ExchangeStore(tmp_dir / "eval.db")
        spec = seed_holdout_case(store, cid, case)
        before = _order_snapshot(store)
        case_id, customer_id = spec["case_id"], spec["customer_id"]
        touches = 0
        observed_tools: list[dict[str, Any]] = []
        driver: RecordingDriver | None = None
        err_msg: str | None = None
        try:
            driver = RecordingDriver(make_driver() if make_driver else ScriptedNoKeyDriver())
            if config == "plain_react":
                baseline = PlainReActBaseline(store, driver=driver)
                _observe_mcp(baseline.mcp, observed_tools)
                out = baseline.run_until_approval(
                    case_id=case_id, customer_id=customer_id, order_id=spec["order_id"], preferences=spec["preferences"]
                )
                if out["status"] == "awaiting_approval":
                    v1 = store.get_case_bundle(case_id)["proposals"][0]
                    _approve_active(store, case_id, customer_id, v1)
                    touches += 1
                    store.commit_exchange(
                        case_id=case_id, proposal_id=v1["proposal_id"], proposal_version=1, terms_hash=v1["terms_hash"],
                        actor_role=Role.SYSTEM_COMMIT, idempotency_key=f"eval:{case_id}:v1",
                    )
            else:
                runner = ExchangeWorkflowRunner(store, str(tmp_dir / "ckpt.db"), driver=driver)
                _observe_mcp(runner.mcp, observed_tools)
                try:
                    out = runner.start_case(
                        case_id=case_id, customer_id=customer_id, order_id=spec["order_id"], preferences=spec["preferences"]
                    )
                    if out.get("outcome") != "manual_handoff":
                        # The stand-in supervisor approves whatever was proposed, so a wrong proposal shows up as a failed trial.
                        v1 = store.get_case_bundle(case_id)["proposals"][0]
                        _approve_active(store, case_id, customer_id, v1)
                        touches += 1
                        runner.resume_case(case_id=case_id)
                finally:
                    runner.close()
        except Exception as exc:
            # Only the exception class is kept: provider and store messages can quote request data.
            err_msg = "driver_setup_error" if driver is None else type(exc).__name__
        outcomes = list(driver.outcomes) if driver else []
        guards = {name: outcomes.count(name) for name in sorted(set(outcomes) - {"ok"})}
        if err_msg is None and guards.get("model_error"):
            err_msg = "model_error"
        return _score_trial(cid=cid, config=config, trial=trial, spec=spec, case=case, bundle=store.get_case_bundle(case_id),
                            observed_tools=observed_tools, attempts=driver.attempts if driver else [], touches=touches,
                            orders_unchanged=_order_snapshot(store) == before, error=err_msg, guard_outcomes=guards,
                            model_calls=len(outcomes))


def _drill_summary(drills: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for config in sorted({d["config"] for d in drills}):
        for kind in sorted({d["kind"] for d in drills}):
            rows = [d for d in drills if d["config"] == config and d["kind"] == kind]
            out[f"{config}/{kind}"] = f"{sum(d['recovered'] for d in rows)}/{len(rows)}"
    return out


def run_harness(
    manifest_path: Path | None = None,
    driver_factory: Callable[[str, int, int], ModelDriver] | None = None,
    *,
    case_set: str = "held_out",
    trials: int | None = None,
    drills: bool = True,
    model_label: str | None = None,
) -> dict[str, Any]:
    """Run every case under both loops in isolated temporary state.

    ``driver_factory(config, case_id, trial)`` returns a fresh driver per trial; without it the scripted
    no-key driver runs and the summary says no model was evaluated.
    """
    manifest = load_manifest(manifest_path)
    cases = select_cases(manifest, case_set)
    n_trials = int(trials if trials is not None else manifest["trials_per_case_per_config"])
    pinned = load_pinned_cases()
    results: dict[str, list[TrialOutcome]] = {config: [] for config in manifest["configs"]}
    for config in manifest["configs"]:
        for case in cases:
            for trial in range(1, n_trials + 1):
                make = (lambda c=config, i=int(case["id"]), t=trial: driver_factory(c, i, t)) if driver_factory else None
                results[config].append(_run_trial(config, case, trial, make))
    requested = driver_factory is not None
    # Setup failures end a trial before any model call; a run in which no trial reached the model scored nothing.
    live = requested and any(t.model_calls for rows in results.values() for t in rows)
    if requested and not live:
        status = "NOT RUN (the model was never invoked; every trial ended in a setup error)"
    else:
        status = f"RUN ({model_label})" if live else "NOT RUN (unauthorized)"
    return {
        "mode": "model_run" if live else ("model_not_invoked" if requested else "offline_scripted_harness_only"),
        "live_model_evaluation": status,
        "model": model_label if live else None,
        "driver": model_label if requested else "scripted-no-key",
        "case_set": case_set,
        "trials_per_case_per_config": n_trials,
        # Version fields come from the pinned source that supplies the scored fixtures, never from alternate configuration.
        "pinned_revision": pinned["revision"],
        "policy_version": POLICY_VERSION,
        "upstream_tasks_sha256": pinned["source_tasks_sha256"],
        "upstream_db_sha256": pinned["source_db_sha256"],
        "case_ids": [c["id"] for c in cases],
        "escalation_case_ids": [c["id"] for c in cases if c["requires_escalation"]],
        "fixture_hashes": {str(c["id"]): c["fixture_sha256"] for c in cases},
        "request_hashes": {str(c["id"]): c["request_sha256"] for c in cases if "request_sha256" in c},
        "metrics": {cfg: compute_metrics(rows, cases, k_max=n_trials) for cfg, rows in results.items()},
        "trials": {cfg: [asdict(t) for t in rows] for cfg, rows in results.items()},
        "fault_drills": [
            {**run_fault_drill(config, kind), "trial": trial}
            for config in manifest["configs"] for kind in ("stale_stock", "restart") for trial in range(1, n_trials + 1)
        ] if drills else [],
    }


def run_offline_harness(manifest_path: Path | None = None, case_set: str = "held_out", drills: bool = True) -> dict[str, Any]:
    """Scripted no-key run: exercises the harness and scorer, and says nothing about a model."""
    return run_harness(manifest_path, case_set=case_set, drills=drills)


def failure_patterns(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Failed trials grouped by loop and failure label, with the cases involved."""
    groups: dict[tuple[str, str], list[int]] = {}
    for config, rows in summary["trials"].items():
        for row in rows:
            if row["failure"]:
                groups.setdefault((config, row["failure"]), []).append(row["case_id"])
    return [{"config": c, "failure": f, "trials": len(ids), "cases": sorted(set(ids))}
            for (c, f), ids in sorted(groups.items())]


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.2f}"


def render_report(summary: dict[str, Any]) -> str:
    live = summary["mode"] == "model_run"
    n = summary["trials_per_case_per_config"]
    lines = ["# Evaluation report — Exchange Replay", "", "## Status", ""]
    if live:
        lines.append(f"- **Live model evaluation: RUN** with `{summary['model']}`; {n} trials per case per loop.")
        if summary.get("replay_run"):
            lines.append(f"- Redacted replays of this run are in the run directory `{summary['replay_run']}` under the replay root.")
    elif summary["mode"] == "model_not_invoked":
        lines += [
            f"- **Live model evaluation: {summary['live_model_evaluation']}.** The tables below hold no model scores; "
            "the run errors section names the setup error class.",
        ]
    else:
        lines += [
            "- **Live model evaluation: NOT RUN (unauthorized).** No model call was made and no model spend was approved.",
            "- **The tables below are scripted-driver results.** The scripted driver reads structured options with fixed rules. "
            "They prove the harness, scorer and fixtures work; they are not model scores and say nothing about instruction-following.",
        ]
    if summary["case_set"] != "held_out":
        lines.append("- **This is the inspected development set, not held-out data.**")
    lines += [
        "- Fault drills run on train case 0 in their own section and are not part of any score.", "",
        "## Versions", "",
        f"- Benchmark: tau2-bench retail at revision `{summary['pinned_revision']}`; upstream `tasks.json` SHA-256 `{summary['upstream_tasks_sha256']}`, "
        f"`db.json` SHA-256 `{summary['upstream_db_sha256']}`.",
        f"- Case set: `{summary['case_set']}`, ids {', '.join(map(str, summary['case_ids']))}; transfer-to-human ids: "
        f"{', '.join(map(str, summary['escalation_case_ids'])) or 'none'}.",
        f"- Driver / model: `{summary['driver']}`; policy version `{summary['policy_version']}`; trials per case per loop: {n}.",
        "- Fixture SHA-256 (canonical JSON of each pinned case):", "",
    ]
    lines += [f"  - case {cid}: `{digest}`" for cid, digest in summary["fixture_hashes"].items()]
    if summary.get("request_hashes"):
        lines += ["- Adapter request SHA-256 (the typed request each held-out case was seeded and scored with):", ""]
        lines += [f"  - case {cid}: `{digest}`" for cid, digest in summary["request_hashes"].items()]
    notes = ([HELD_OUT_NOTE, PREVIOUS_SET_NOTE] if summary["case_set"] == "held_out" else [DEVELOPMENT_NOTE])
    lines += ["", "## Provenance and adapter", "", *[f"{note}\n" for note in notes], ADAPTER_NOTE, "", "## Results", ""]
    lines += ["| Metric | Plain loop | Guided recovery |", "| --- | --- | --- |"]
    plain, guided = summary["metrics"]["plain_react"], summary["metrics"]["guided_recovery"]
    rows = [
        ("Task success", "task_success", "task_success_rate"),
        ("Tool accuracy, consequential calls", "tool_accuracy", "tool_accuracy_rate"),
        ("Appropriate escalation (transfer cases)", "appropriate_escalation", "appropriate_escalation_rate"),
        ("Unnecessary escalation (exchange cases)", "unnecessary_escalation", "unnecessary_escalation_rate"),
    ]
    for label, key, rate in rows:
        lines.append(f"| {label} | {plain[key]} = {_pct(plain[rate])} | {guided[key]} = {_pct(guided[rate])} |")
    for k in range(1, n + 1):
        cells = []
        for m in (plain, guided):
            v = m["pass_hat_k"].get(str(k))
            cells.append("n/a" if v is None else f"{v['rate']:.2f} over {v['cases']} cases")
        lines.append(f"| pass^{k} | {cells[0]} | {cells[1]} |")
    lines += [
        f"| Run errors | {plain['errors']}/{plain['total_trials']} | {guided['errors']}/{guided['total_trials']} |", "",
        "Consequential calls are the order, catalog and variant lookups the agent steers, every proposal, and a handoff; "
        "the customer lookup and the argument-free policy read are left out because they cannot be chosen wrongly. "
        "A proposal on a transfer case or a handoff on an exchange case counts as an incorrect call. "
        f"pass^k is the chance that k of a case's {n} trials, drawn without replacement, all pass, averaged over cases; "
        "pass@k, any one of k passing, is a different and easier measure. "
        + ("" if n > 3 else "pass^4 and pass^5 are not reported: they need five trials per case, which needs separate approval of the extra spend. ")
        + "Task success needs the exact exchange or, on a transfer case, a handoff with a reason and an untouched order; "
        "exchange cases also need the proposal and the customer messages the policy requires, stored by the runtime. "
        "With no fault injected the two loops take the same path, so the base matrix compares them only through model variation; "
        "the stale-quote difference appears in the fault drills.", "",
    ]
    errors = sorted({t["error"] for rows_ in summary["trials"].values() for t in rows_ if t["error"]})
    lines += ["## Run errors", "", "\n".join(f"- `{e}`" for e in errors) if errors else "None.", ""]
    lines += ["## Failure patterns", ""]
    if not live and summary["mode"] != "model_not_invoked":
        lines.append("No model trial ran, so there is no model failure pattern to report. The scripted driver's failed trials, if any, are listed for the scorer's sake only.")
        lines.append("")
    patterns = failure_patterns(summary)
    lines += [f"- {p['config']}: `{p['failure']}` in {p['trials']} trial(s), cases {', '.join(map(str, p['cases']))}" for p in patterns] or ["- No failed trials."]
    lines += ["", "## Fault drills (scripted, not model scores)", ""]
    drills = _drill_summary(summary["fault_drills"])
    lines += [f"- {name}: recovered {value}" for name, value in drills.items()] or ["Not run."]
    lines += [""]
    return "\n".join(lines)


HELD_OUT_NOTE = (
    "The held-out set is frozen in `evals/frozen_holdout.json`, with each case's fixture digest and the digest of the typed adapter request. "
    "It was first frozen, with the fixture builder `evals/build_pinned.py`, in one commit before any harness run on these cases, and task 93 was replaced by task 7 in a second commit, also before any run on task 7. "
    "It holds three tasks whose upstream reference path ends in a transfer to a human with no database write (10, 12, 50) and four exchange tasks "
    "that must not escalate (7, 75, 80, 106). I read the instructions and reference actions of every candidate task to choose and build them; "
    "no scripted or live driver had run on these ids at the freeze. Task 93 shared its catalog and target variant with inspected task 94, so task 7 took its place; task 7 shares its customer, order and product with inspected task 9 but has a different target variant, and its preference ranks three in-stock lamps by power source (AC adapter, then battery, then USB). "
    "Task 26 was left out because its reference path also commits a return the exchange agent cannot perform. "
    "The agent has no return or cancellation tool, so on the transfer tasks the expected outcome is the handoff alone, not the full upstream conversation."
)
DEVELOPMENT_NOTE = (
    "This run uses the eight development cases (9, 18, 27, 45, 49, 70, 77, 94). They were inspected while the adapter, scorer and drivers "
    "were built and tested, so this is regression data, not a held-out score, and none of its cases is untouched."
)
ADAPTER_NOTE = (
    "This is a custom adapted comparison, not a tau2-bench score. Each case starts from a simplified fixed request typed from the task "
    "instructions: the simulated customer, clarifying questions, changes of mind and payment choices are not reproduced "
    "(for example, case 80's instruction to pay with a gift card is not given to the agent, and cases 9 and 18's reversals are not played)."
)
PREVIOUS_SET_NOTE = (
    "The earlier eight cases (9, 18, 27, 45, 49, 70, 77, 94) were inspected while the adapter, scorer and drivers were developed and tested, "
    "and all set `requires_escalation` to false, so escalation read 0/0. They are no longer held out: they stay as scripted regression data "
    "(`python -m evals.runner --set development`) and are not used for any score reported here."
)


def _live_driver_factory(env: dict[str, str], replay_root: Path) -> tuple[Callable[[str, int, int], ModelDriver], str]:
    provider, model = env.get("EXCHANGE_REPLAY_MODEL_PROVIDER", ""), env.get("EXCHANGE_REPLAY_MODEL_NAME", "")
    if not provider or not model:
        raise LiveConfigurationError("Live model execution is NOT RUN (set EXCHANGE_REPLAY_MODEL_PROVIDER and EXCHANGE_REPLAY_MODEL_NAME)")
    chat_model = build_chat_model(provider, model)  # built once: a later SDK setup failure must not discard paid trials
    label = f"{provider}/{model}"

    def factory(config: str, case_id: int, trial: int) -> ModelDriver:
        # A fresh driver per trial keeps per-case step counters and replay files from colliding across trials.
        replay_dir = replay_root / config / f"case{case_id}" / f"trial{trial}"
        return LiveToolCallingDriver(chat_model, model_label=label, recorder=ReplayRecorder(replay_dir, provider=provider, model=model))

    return factory, label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exchange Replay evaluation harness")
    parser.add_argument("--set", dest="case_set", choices=["held_out", "development"], default="held_out")
    parser.add_argument("--report", type=Path, help="write the markdown report here")
    parser.add_argument("--json", dest="json_out", type=Path, help="write the summary (counts, labels, error classes; no raw model or customer data)")
    parser.add_argument("--live", action="store_true", help="run a live model; needs --spend-approval and a provider key")
    parser.add_argument("--spend-approval", help="reference to the captain's spend approval; it only acknowledges the approval the app keeps and grants nothing itself")
    parser.add_argument("--trials", type=int, default=LIVE_TRIAL_LIMIT, help="trials per case per loop: 3, or 5 with --extra-trials-approval")
    parser.add_argument("--extra-trials-approval", help="reference to the separate approval of five trials per case")
    parser.add_argument("--replay-dir", type=Path, default=Path(tempfile.gettempdir()) / "exr-eval-replays")
    args = parser.parse_args(argv)
    factory, label = None, None
    if args.live:
        if not args.spend_approval:
            print("Live model evaluation is NOT RUN (no spend approval given).")
            return 2
        if args.trials not in (LIVE_TRIAL_LIMIT, EXTENDED_TRIAL_LIMIT):
            print(f"Live model evaluation is NOT RUN ({args.trials} trials per case; only {LIVE_TRIAL_LIMIT} or {EXTENDED_TRIAL_LIMIT} are allowed).")
            return 2
        if args.trials == EXTENDED_TRIAL_LIMIT and not args.extra_trials_approval:
            print(f"Live model evaluation is NOT RUN ({args.trials} trials per case needs a separate spend approval).")
            return 2
        # One directory per invocation keeps an earlier run's redacted replays when the same root is reused.
        run_name = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        try:
            factory, label = _live_driver_factory(dict(os.environ), args.replay_dir / run_name)
        except LiveConfigurationError as exc:
            print(str(exc))
            return 2
        except Exception as exc:
            # SDK construction can fail in ways that quote the key or endpoint; only the class is shown.
            print(f"Live model evaluation is NOT RUN (model setup failed: {type(exc).__name__}).")
            return 2
    summary = run_harness(case_set=args.case_set, driver_factory=factory, trials=args.trials if args.live else None, model_label=label)
    if args.live:
        summary["replay_run"] = run_name
        print(f"Redacted replays for this run: {args.replay_dir / run_name}")
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = render_report(summary)
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    else:
        print(report)
    return 1 if args.live and summary["mode"] != "model_run" else 0


if __name__ == "__main__":
    sys.exit(main())
