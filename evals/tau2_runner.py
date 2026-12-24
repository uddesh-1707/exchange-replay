"""tau2-bench retail score for Exchange Replay: no-key reference replay, and a spend-guarded pass^k run.

    python -m evals.tau2_runner --replay test            # no key, no model: reference actions through the gate
    python -m evals.tau2_runner --replay all             # the same on all 114 retail tasks
    python -m evals.tau2_runner --report evals/tau2_report.md   # NOT RUN: no spend flag, no model call
    python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --report evals/tau2_report.md

Needs the `tau2` extra and TAU2_DATA_DIR pointing at a checkout of tau2-bench at the pinned revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Any

from exchange_replay.tau2_gate.scoring import (
    AGENT_GATED,
    AGENT_STOCK,
    SpendGuard,
    Trial,
    render_report,
    summarize,
)

PINNED_REVISION = "9daa383b5fe51615248e320759c86a9e100ba5fa"
TASKS_SHA256 = "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8"
DB_SHA256 = "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765"
MANIFEST = Path(__file__).with_name("manifest.json")
DEFAULT_TRIALS = 4
PROJECT_TRIAL_LIMIT = 3  # the limit evals/manifest.json sets; more needs --extra-trials-approval
DEFAULT_MODEL = "gemini/gemini-3.8-flash"
# Plan ceilings for Gemini 3.8 Flash, USD per million tokens, no caching.
DEFAULT_PRICE_IN, DEFAULT_PRICE_OUT = 1.50, 7.50
DEFAULT_CEILING_USD = 93.0
# One conversation's ceiling cost at the plan's token use, so a run never starts one it cannot afford.
DEFAULT_RESERVE_USD = 0.30


def inspected_ids() -> set[str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {str(c["id"]) for c in manifest["development_cases"]}


def verify_pinned_data() -> dict[str, str]:
    """Refuse to score against data that is not the pinned revision's."""
    from tau2.domains.retail.utils import RETAIL_DB_PATH, RETAIL_TASK_SET_PATH

    def digest(path: Any) -> str:
        # A Windows checkout with autocrlf stores CRLF; the pinned digests are of the committed LF bytes.
        return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    found = {"tasks": digest(RETAIL_TASK_SET_PATH), "db": digest(RETAIL_DB_PATH)}
    if found["tasks"] != TASKS_SHA256 or found["db"] != DB_SHA256:
        raise SystemExit("tau2 data is not the pinned revision's (tasks.json or db.json digest differs); "
                         f"point TAU2_DATA_DIR at a checkout of {PINNED_REVISION}.")
    return found


def load_tasks(which: str) -> list[Any]:
    from tau2.domains.retail.environment import get_tasks

    return get_tasks("test" if which == "test" else None)


def write_kinds_of(tasks: list[Any]) -> dict[str, list[str]]:
    from exchange_replay.tau2_gate.actions import is_write

    return {str(t.id): [a.name for a in (t.evaluation_criteria.actions or []) if is_write(a.name)]
            if t.evaluation_criteria else [] for t in tasks}


def run_replay(which: str) -> int:
    from loguru import logger

    from exchange_replay.tau2_gate.replay import replay_task

    logger.remove()
    verify_pinned_data()
    tasks = load_tasks(which)
    results = [replay_task(t) for t in tasks]
    failed = [r for r in results if r.reward != 1.0 or r.db_match is not True or r.commits + r.invalid != r.writes]
    writes = sum(r.writes for r in results)
    print(f"Reference replay through the gate, {which} split: {len(results)} tasks, {writes} reference writes, "
          f"{sum(r.commits for r in results)} committed through the gate, "
          f"{sum(r.invalid for r in results)} refused because tau2's own tool rejects them (reference paths that "
          "tau2's checker also skips), no model called.")
    print(f"tau2 database check passed on {len(results) - len(failed)} of {len(results)} tasks.")
    for r in failed:
        print(f"  FAILED task {r.task_id}: reward {r.reward}, db_match {r.db_match}, commits {r.commits}/{r.writes}, "
              f"invalid {r.invalid}, blocks {r.blocks}, ended {r.termination}")
    return 1 if failed else 0


def _tokens(messages: list[Any]) -> tuple[int, int, int, int]:
    from tau2.data_model.message import AssistantMessage, UserMessage

    totals = {AssistantMessage: [0, 0], UserMessage: [0, 0]}
    for m in messages:
        for cls, bucket in totals.items():
            if isinstance(m, cls) and m.usage:
                bucket[0] += int(m.usage.get("prompt_tokens", 0) or 0)
                bucket[1] += int(m.usage.get("completion_tokens", 0) or 0)
    a, u = totals[AssistantMessage], totals[UserMessage]
    return a[0], a[1], u[0], u[1]


def _one_trial(agent_kind: str, task: Any, trial: int, cfg: argparse.Namespace) -> Trial:
    from tau2.agent.llm_agent import create_llm_agent
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.registry import registry
    from tau2.runner.build import build_user
    from tau2.runner.simulation import run_simulation

    from exchange_replay.tau2_gate.session import build_gated_simulation

    seed = 300 + trial
    user_args = {"temperature": 0.0}
    agent_args = {"temperature": 0.0}
    judge_args: dict[str, Any] = {}
    if cfg.mock_llm:
        # litellm answers from mock_response with no key and no network; this exercises the whole run, not the models.
        user_args["mock_response"] = "###STOP###"
        agent_args["mock_response"] = "Hello, how can I help?"
        judge_args["mock_response"] = '{"results": []}'

    def user_for(env: Any) -> Any:
        return build_user("user_simulator", env, task, llm=cfg.user_model, llm_args=user_args)

    gate: dict[str, Any] = {}
    try:
        if agent_kind == AGENT_GATED:
            orchestrator, bridge, _ = build_gated_simulation(task, user=user_for, llm=cfg.agent_model,
                                                             llm_args=agent_args, seed=seed)
        else:
            env = registry.get_env_constructor("retail")()
            agent = create_llm_agent(env.get_tools(), env.get_policy(), llm=cfg.agent_model, llm_args=agent_args)
            orchestrator = Orchestrator(domain="retail", agent=agent, user=user_for(env), environment=env, task=task,
                                        max_steps=200, seed=seed)
            bridge = None
        scoring = CommunicateScoring(judge=SemanticCommunicateSettings(model=cfg.judge_model, model_args=judge_args))
        sim = run_simulation(orchestrator, evaluation_type=EvaluationType.ALL, communicate_scoring=scoring)
        if bridge is not None:
            s = bridge.stats
            gate = {"proposals": s.proposals, "customer_confirms": s.customer_confirms,
                    "supervisor_rejects": s.supervisor_rejects, "commits": s.commits, "blocks": s.blocks,
                    "refused_unapproved": s.refused_unapproved, "invalid_proposals": s.invalid_proposals}
        ai, ao, ui, uo = _tokens(sim.messages or [])
        reward = float(sim.reward_info.reward) if sim.reward_info else 0.0
        return Trial(agent_kind, str(task.id), trial, abs(reward - 1.0) <= 1e-6, reward, sim.termination_reason.value,
                     None, ai, ao, ui, uo, gate)
    except Exception as exc:  # a provider or simulation failure counts as a failed trial and is reported as such
        return Trial(agent_kind, str(task.id), trial, False, 0.0, "error", type(exc).__name__)


def run_live(cfg: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from loguru import logger

    logger.remove()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key and not cfg.mock_llm:
        return {"status": "not_run", "reason": "No GEMINI_API_KEY or GOOGLE_API_KEY is set."}, 2
    if key:
        os.environ["GEMINI_API_KEY"] = key
    digests = verify_pinned_data()
    # tau2 reads the judge model as a module constant, so it is replaced in-process and reported in the summary.
    import tau2.evaluator.evaluator_nl_assertions as nl

    nl.DEFAULT_LLM_NL_ASSERTIONS = cfg.judge_model
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"mock_response": '{"results": []}'} if cfg.mock_llm else {}
    tasks = load_tasks("test")
    if cfg.task_ids:
        tasks = [t for t in tasks if str(t.id) in cfg.task_ids]
    test_ids = [str(t.id) for t in tasks]
    agents = [AGENT_GATED] + ([AGENT_STOCK] if cfg.with_stock else [])
    guard = SpendGuard(cfg.max_cost_usd, cfg.price_in, cfg.price_out, cfg.reserve_usd)
    lock = threading.Lock()
    trials: list[Trial] = []
    stopped: list[str] = []

    def job(agent_kind: str, task: Any, trial: int) -> None:
        with lock:
            if not guard.may_start():
                if not stopped:
                    stopped.append(f"the estimated spend ${guard.spent:.2f} reached the ${cfg.max_cost_usd:.2f} ceiling")
                return
        result = _one_trial(agent_kind, task, trial, cfg)
        with lock:
            guard.record(result)
            trials.append(result)

    # Trial-major order, so a run that stops early still has complete earlier trials for pass^1.
    work = [(a, t, n) for n in range(cfg.trials) for t in tasks for a in agents]
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        list(pool.map(lambda w: job(*w), work))
    inspected = inspected_ids()
    summary = {
        "status": "run", "test_tasks": len(test_ids), "never_inspected": len(set(test_ids) - inspected),
        "trials_per_task": cfg.trials, "ceiling_usd": cfg.max_cost_usd, "estimated_cost_usd": round(guard.spent, 2),
        "prices": {"input": cfg.price_in, "output": cfg.price_out},
        "models": {"agent": cfg.agent_model, "user": cfg.user_model, "judge": cfg.judge_model},
        "versions": {"tau2_revision": PINNED_REVISION, "tasks_sha256": digests["tasks"], "db_sha256": digests["db"],
                     "python": platform.python_version(), "litellm": metadata.version("litellm"),
                     "exchange_replay": metadata.version("exchange-replay")},
        "agents": summarize(trials, test_ids=test_ids, inspected_ids=inspected,
                            write_kinds=write_kinds_of(tasks), k_max=cfg.trials),
        "stopped_early": stopped[0] if stopped else None,
    }
    return summary, 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="tau2 retail score for Exchange Replay")
    p.add_argument("--replay", choices=["test", "all"], help="no-key reference replay through the gate")
    p.add_argument("--live", action="store_true", help="run models; needs --spend-approval and a Google AI Studio key")
    p.add_argument("--spend-approval", help="reference to the spend approval the app keeps; it grants nothing itself")
    p.add_argument("--extra-trials-approval", help=f"reference to the approval of more than {PROJECT_TRIAL_LIMIT} trials")
    p.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    p.add_argument("--no-stock", dest="with_stock", action="store_false", help="score the gated agent only")
    p.add_argument("--task-ids", nargs="*", help="smoke run on these test task ids only")
    p.add_argument("--agent-model", default=DEFAULT_MODEL)
    p.add_argument("--user-model", default=DEFAULT_MODEL)
    p.add_argument("--judge-model", default=DEFAULT_MODEL)
    p.add_argument("--max-cost-usd", type=float, default=DEFAULT_CEILING_USD)
    p.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN)
    p.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT)
    p.add_argument("--reserve-usd", type=float, default=DEFAULT_RESERVE_USD)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mock-llm", action="store_true", help="test the run pipeline with litellm's canned replies; scores nothing")
    p.add_argument("--report", type=Path)
    p.add_argument("--json", dest="json_out", type=Path)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.replay:
        return run_replay(cfg.replay)
    reason, code = None, 0
    if not cfg.live:
        reason, code = "Run with --live and a spend approval to score; no model was called.", 0
    elif not cfg.spend_approval:
        reason, code = "No spend approval was given.", 2
    elif cfg.trials > PROJECT_TRIAL_LIMIT and not cfg.extra_trials_approval:
        reason, code = f"{cfg.trials} trials per task needs a separate approval above {PROJECT_TRIAL_LIMIT}.", 2
    if reason is not None:
        summary: dict[str, Any] = {"status": "not_run", "reason": reason}
    else:
        summary, code = run_live(cfg)
        if summary["status"] != "run":
            summary["reason"] = summary.get("reason", "")
    text = render_report(summary)
    if cfg.report:
        cfg.report.write_text(text, encoding="utf-8")
    else:
        print(text)
    if cfg.json_out:
        cfg.json_out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if summary["status"] != "run":
        print(f"tau2 retail scoring is NOT RUN. {summary['reason']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
