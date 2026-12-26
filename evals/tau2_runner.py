"""tau2-bench retail score for Exchange Replay: no-key reference replay, and a spend-guarded pass^k run.

    python -m evals.tau2_runner --replay test            # no key, no model: reference actions through the gate
    python -m evals.tau2_runner --replay all             # the same on all 114 retail tasks
    python -m evals.tau2_runner --report evals/tau2_report.md   # NOT RUN: no spend flag, no model call
    python -m evals.tau2_runner --live --spend-approval REF --extra-trials-approval REF --report evals/tau2_report.md

Needs the `tau2` extra and TAU2_DATA_DIR pointing at a checkout of tau2-bench at the pinned revision.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextvars
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

from exchange_replay.pacer import RatePacer, is_daily_limit_error  # noqa: F401 - names tests and callers reach through this module
from exchange_replay.tau2_gate.scoring import (
    AGENT_GATED,
    AGENT_STOCK,
    DAILY_LIMIT,
    NOT_FINISHED,
    UNGRADED,
    BudgetExceeded,
    SpendGuard,
    Trial,
    classify,
    render_report,
    summarize,
)

PINNED_REVISION = "9daa383b5fe51615248e320759c86a9e100ba5fa"
TASKS_SHA256 = "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8"
DB_SHA256 = "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765"
SPLIT_SHA256 = "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20"
POLICY_SHA256 = "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467"
MANIFEST = Path(__file__).with_name("manifest.json")
DEFAULT_TRIALS = 4
PROJECT_TRIAL_LIMIT = 3  # the limit evals/manifest.json sets; more needs --extra-trials-approval
DEFAULT_MODEL = "gemini/gemini-3.8-flash"
# Plan ceilings for Gemini 3.8 Flash, USD per million tokens, no caching.
DEFAULT_PRICE_IN, DEFAULT_PRICE_OUT = 1.50, 7.50
# The only paid profile the ceiling is built for: model -> (input, output) USD per million tokens, as the plan's
# conservative ceiling. These are not read from the provider; a model outside this table, or prices entered below it,
# are refused before any paid call.
PRICED_MODELS = {DEFAULT_MODEL: (DEFAULT_PRICE_IN, DEFAULT_PRICE_OUT)}
FREE_TIER_MODELS = {
    DEFAULT_MODEL,
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-2.5-flash",
}
# NVIDIA's build.nvidia.com free catalog, served through litellm's nvidia_nim provider. Each role may use its own
# catalog model, and the score names all three; the key lives in NVIDIA_NIM_API_KEY, which is the variable litellm
# reads for this provider.
NVIDIA_PREFIX = "nvidia_nim/"
NVIDIA_KEY_ENV = "NVIDIA_NIM_API_KEY"
NVIDIA_MODELS = {
    "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia_nim/qwen/qwen4-35b-a3b",
    "nvidia_nim/poolside/laguna-xs-2.1",
    "nvidia_nim/thinkingmachines/inkling-2-mini",
}


def model_family(model: str) -> str:
    """The publisher segment of a catalog id, such as nvidia in nvidia_nim/nvidia/nemotron-...; one publisher's models
    share training lineage, so it is the unit a judge must differ from."""
    parts = model.removeprefix(NVIDIA_PREFIX).split("/")
    return parts[0] if len(parts) > 1 else model
# build.nvidia.com's published limit for a free account, requests per minute across everything the account sends.
NVIDIA_RPM_LIMIT = 40.0
# Google's published maximum input for Gemini 3.8 Flash, the only priced model. Every call reserves this many input
# tokens before dispatch, because the provider rejects a longer request without billing it and no estimate of the built
# request is a proven bound; the reservation settles to the call's trusted usage afterwards. A call is admitted only while
# about $1.64 (this input plus the output cap, at the plan's prices) still fits under the ceiling.
MAX_INPUT_TOKENS = 1_048_576


def unsupported_profile(cfg: Any) -> str | None:
    """Why this run's models and prices cannot be held to the ceiling, or None. Canned replies cost nothing."""
    if cfg.mock_llm:
        return None
    if getattr(cfg, "free_tier", False):
        for role, model in (("agent", cfg.agent_model), ("customer", cfg.user_model), ("judge", cfg.judge_model)):
            if model not in FREE_TIER_MODELS | NVIDIA_MODELS:
                return (f"The {role} model {model} is not in the free-tier allowlist: "
                        f"{', '.join(sorted(FREE_TIER_MODELS | NVIDIA_MODELS))}.")
        if cfg.price_in != 0.0 or cfg.price_out != 0.0:
            return "Free-tier runs must have $0 input and output prices."
        models = {cfg.agent_model, cfg.user_model, cfg.judge_model}
        if any(m.startswith(NVIDIA_PREFIX) for m in models):
            if not models <= NVIDIA_MODELS:
                return "An NVIDIA run takes every role's model from the NVIDIA catalog; its key cannot reach another provider."
            if getattr(cfg, "independent_judge", False) and model_family(cfg.judge_model) == model_family(cfg.agent_model):
                return (f"--independent-judge needs a judge from a different family than the agent; both are "
                        f"{model_family(cfg.agent_model)}.")
            if getattr(cfg, "rpm", 0.0) <= 0 or cfg.rpm > NVIDIA_RPM_LIMIT:
                return f"An NVIDIA run must set --rpm above 0 and at most {NVIDIA_RPM_LIMIT:g}, the free account's limit."
        return None
    for role, model in (("agent", cfg.agent_model), ("customer", cfg.user_model), ("judge", cfg.judge_model)):
        if model not in PRICED_MODELS:
            return f"The {role} model {model} has no verified price profile; paid runs support {', '.join(PRICED_MODELS)}."
        floor_in, floor_out = PRICED_MODELS[model]
        if cfg.price_in < floor_in or cfg.price_out < floor_out:
            return f"Prices for {model} must be at least ${floor_in}/M input and ${floor_out}/M output tokens."
    return None
DEFAULT_CEILING_USD = 93.0
# One conversation's ceiling cost at the plan's token use, so a run never starts one it cannot afford.
DEFAULT_RESERVE_USD = 0.30


def inspected_ids() -> set[str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {str(c["id"]) for c in manifest["development_cases"]}


def verify_pinned_data() -> dict[str, str]:
    """Refuse to score against data that is not the pinned revision's: the tasks, the database, the test split and the
    policy both agents read."""
    from tau2.domains.retail.utils import RETAIL_DB_PATH, RETAIL_POLICY_PATH, RETAIL_TASK_SET_PATH

    def digest(path: Any) -> str:
        # A Windows checkout with autocrlf stores CRLF; the pinned digests are of the committed LF bytes.
        return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    found = {"tasks": digest(RETAIL_TASK_SET_PATH), "db": digest(RETAIL_DB_PATH),
             "split": digest(Path(RETAIL_TASK_SET_PATH).with_name("split_tasks.json")),
             "policy": digest(RETAIL_POLICY_PATH)}
    expected = {"tasks": TASKS_SHA256, "db": DB_SHA256, "split": SPLIT_SHA256, "policy": POLICY_SHA256}
    wrong = sorted(name for name, value in expected.items() if found[name] != value)
    if wrong:
        raise SystemExit(f"tau2 data is not the pinned revision's (differs: {', '.join(wrong)}); "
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


_ROLE: contextvars.ContextVar[str] = contextvars.ContextVar("model_role", default="customer")
# Output-token cap sent with every call; the spend bound is built on it.
OUTPUT_CAP_TOKENS = 8192
# Ways tau2 ends a conversation when a model call or the simulation broke, rather than the agent finishing or failing.
BROKEN_TERMINATIONS = {"agent_error", "user_error", "infrastructure_error", "unexpected_error", "too_many_errors"}


def role_of(call_name: str | None) -> str:
    """tau2 names the agent's and the evaluators' calls and leaves the customer's name to its simulator."""
    if call_name is None or call_name.startswith("user"):
        return "customer"
    return "agent" if call_name.startswith("agent") else "judge"


class _Run:
    """What the metered provider tells one trial: whether a call hit the spend ceiling or daily quota. Each worker
    thread installs its own in _RUN, so concurrent trials never read each other's flags."""

    budget_hit = False
    daily_limit_hit = False
    daily_limit_reason = ""


class DailyLimitExceeded(Exception):
    """Raised when the provider reports the free-tier daily request quota is exhausted."""


_RUN: contextvars.ContextVar["_Run | None"] = contextvars.ContextVar("trial_run", default=None)


def _produced_output(response: Any) -> bool:
    for choice in getattr(response, "choices", None) or []:
        message = getattr(choice, "message", None)
        if getattr(message, "content", None) or getattr(message, "tool_calls", None):
            return True
    return False


def _usage_counts(response: Any) -> tuple[int, int] | None:
    """The reported token counts, or None when they cannot be trusted: missing, non-integer, negative, or zero where
    the call plainly used tokens. litellm fills a count the Gemini response omits with 0, so a zero prompt count, or a
    zero output count beside a reply, is an omission rather than a measurement. Gemini also bills thinking tokens that
    can leave the visible counts short, so the total must be present and equal the two counts; a zero output count
    stands only when the total affirmatively shows nothing else was billed."""
    usage = getattr(response, "usage", None)
    counts = []
    for name in ("prompt_tokens", "completion_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        counts.append(value)
    total = getattr(usage, "total_tokens", None)
    if isinstance(total, bool) or not isinstance(total, int) or total != counts[0] + counts[1]:
        return None
    if counts[0] == 0 or (counts[1] == 0 and _produced_output(response)):
        return None
    return counts[0], counts[1]


_TRANSIENT_BACKOFFS = (2.0, 4.0, 8.0)


@contextmanager
def metered_provider(guard: SpendGuard, default_run: _Run, pacer: RatePacer | None = None) -> Any:
    """Meter every model call tau2 makes (agent, customer and judge all go through one `completion`), from any worker.

    Each attempt has an output cap and disables library retries. Each call reserves the model's maximum input plus the
    cap while it is in flight, and is refused when that reservation, beside recorded spend and other calls'
    reservations, would pass the ceiling. Explicit provider rejections are treated as unbilled; transient 429/503
    responses are retried with backoff except for daily-limit 429s. Other errors and untrusted usage are charged at the
    reservation because they may have been billed."""
    import litellm
    import tau2.utils.llm_utils as llm_utils

    transient_errors = (litellm.ServiceUnavailableError, litellm.RateLimitError)
    unbilled_errors = (*transient_errors, litellm.AuthenticationError, litellm.PermissionDeniedError,
                       litellm.BadRequestError, litellm.NotFoundError)
    real_completion, real_generate_once = llm_utils.completion, llm_utils._generate_once

    def generate_once(model: str, messages: Any, *args: Any, call_name: Any = None, **kwargs: Any) -> Any:
        token = _ROLE.set(role_of(call_name))
        try:
            return real_generate_once(model, messages, *args, call_name=call_name, **kwargs)
        finally:
            _ROLE.reset(token)

    def completion(*args: Any, **kwargs: Any) -> Any:
        run = _RUN.get() or default_run
        input_tokens = MAX_INPUT_TOKENS
        try:
            bound = guard.begin_call(input_tokens)
        except BudgetExceeded:
            run.budget_hit = True
            raise
        # Every way out hands the reservation back exactly once: settled with the call's charge, or released when the
        # call was refused unbilled, so other workers' admissions never count a finished call.
        settled = False
        try:
            kwargs["max_tokens"] = min(int(kwargs.get("max_tokens") or OUTPUT_CAP_TOKENS), guard.output_cap_tokens)
            kwargs["num_retries"] = 0
            role = _ROLE.get()
            for attempt in range(len(_TRANSIENT_BACKOFFS) + 1):
                if pacer is not None:
                    pacer.wait()
                try:
                    response = real_completion(*args, **kwargs)
                    break
                except transient_errors as exc:
                    if is_daily_limit_error(exc):
                        run.daily_limit_hit = True
                        run.daily_limit_reason = str(exc).splitlines()[0][:200]
                        raise DailyLimitExceeded(run.daily_limit_reason) from exc
                    if attempt < len(_TRANSIENT_BACKOFFS):
                        pause = _TRANSIENT_BACKOFFS[attempt] * random.uniform(1.0, 1.5)
                        if pacer is not None:
                            pacer.penalize(pause)
                        else:
                            time.sleep(pause)
                        continue
                    raise
                except unbilled_errors:
                    raise
                except BaseException:
                    guard.charge_unknown(role, bound, input_tokens, reserved=bound)
                    settled = True
                    raise
            counts = _usage_counts(response)
            if counts is None:
                guard.charge_unknown(role, bound, input_tokens, reserved=bound)
            else:
                guard.settle_call(role, *counts, reserved=bound)
            settled = True
            return response
        finally:
            if not settled:
                guard.release(bound)

    llm_utils._generate_once, llm_utils.completion = generate_once, completion
    try:
        yield
    finally:
        llm_utils._generate_once, llm_utils.completion = real_generate_once, real_completion


def graded_completely(task: Any, info: Any) -> bool:
    """tau2 treats an empty judge result as every assertion met, so a pass counts only when the judge returned exactly
    one result for each natural-language assertion and each communicate item the task is graded on: the labels match
    one to one, with no extra, repeated or missing one."""
    criteria = task.evaluation_criteria
    if criteria is None:
        return True
    basis = {getattr(b, "value", b) for b in (criteria.reward_basis or [])}
    if "NL_ASSERTION" in basis:
        if sorted(c.nl_assertion for c in info.nl_assertions or []) != sorted(criteria.nl_assertions or []):
            return False
    if "COMMUNICATE" in basis:
        if sorted(c.info for c in info.communicate_checks or []) != sorted(criteria.communicate_info or []):
            return False
    return True


TRANSCRIPT_FAILED = "TranscriptWriteError"


class TranscriptWriteError(Exception):
    """A conversation finished but its transcript could not be saved; kept apart from provider and grading failures."""


def transcript_path(directory: Path, agent_kind: str, task_id: Any, trial: int) -> Path:
    return directory / f"{agent_kind}_task{task_id}_trial{trial}.json"


def check_transcripts_dir(directory: Path) -> str | None:
    """Why this folder cannot take transcripts, or None. Run before any provider call so no spend is wasted on it."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # mkstemp creates a new, uniquely named file, so a file the user already keeps here is never touched.
        handle, probe = tempfile.mkstemp(prefix=".write_check_", dir=directory)
        os.close(handle)
        os.unlink(probe)
    except OSError as exc:
        return f"--transcripts-dir {directory} cannot be written: {exc.strerror or type(exc).__name__}."
    return None


def write_transcript(directory: Path, agent_kind: str, task: Any, trial: int, sim: Any, bridge: Any) -> Path:
    """One JSON per conversation: every message, and for the gated agent each customer reply the gate read with its
    verdict and notes plus every proposal's final status. Kept out of the report and state file, which carry no text."""
    payload: dict[str, Any] = {"task": str(task.id), "trial": trial, "agent": agent_kind,
                               "termination": sim.termination_reason.value,
                               "messages": [m.model_dump(mode="json") for m in sim.messages]}
    if bridge is not None:
        payload["gate_replies"] = bridge.reply_log
        payload["proposals"] = [
            {"proposal_id": p["proposal_id"], "action_kind": p["action_kind"], "target": p["target"],
             "status": p["status"], "terms": p["terms_text"]}
            for p in bridge.store.list_proposals(bridge.conversation_id)]
    path = transcript_path(directory, agent_kind, task.id, trial)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    except OSError as exc:
        raise TranscriptWriteError(str(exc)) from exc
    return path


def ungated_writes(messages: list[Any]) -> int:
    """How many write calls the agent made. For the stock agent each one reached the shop with no customer yes."""
    from exchange_replay.tau2_gate.actions import is_write

    return sum(1 for m in messages if getattr(m, "role", None) == "assistant"
               for c in getattr(m, "tool_calls", None) or [] if is_write(c.name))


def _one_trial(agent_kind: str, task: Any, trial: int, cfg: argparse.Namespace, run: _Run) -> Trial:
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
    run.budget_hit = False
    run.daily_limit_hit = False
    run.daily_limit_reason = ""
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
        if getattr(cfg, "transcripts_dir", None) is not None:
            # tau2 grades inside run_simulation, so a judge failure would discard a finished conversation; saving
            # right after the conversation ends keeps it whatever grading does.
            conversation = orchestrator.run

            def run_and_save() -> Any:
                finished = conversation()
                write_transcript(cfg.transcripts_dir, agent_kind, task, trial, finished, bridge)
                return finished

            orchestrator.run = run_and_save
        sim = run_simulation(orchestrator, evaluation_type=EvaluationType.ALL, communicate_scoring=scoring)
        if run.daily_limit_hit:
            return Trial(agent_kind, str(task.id), trial, False, 0.0, "daily_limit", DAILY_LIMIT)
        if run.budget_hit:
            return Trial(agent_kind, str(task.id), trial, False, 0.0, "budget", NOT_FINISHED)
        if bridge is not None:
            s = bridge.stats
            gate = {"proposals": s.proposals, "customer_confirms": s.customer_confirms,
                    "supervisor_rejects": s.supervisor_rejects, "commits": s.commits, "blocks": s.blocks,
                    "refused_unapproved": s.refused_unapproved, "invalid_proposals": s.invalid_proposals,
                    "commits_without_confirm": s.commits_without_confirm}
        else:
            # Every write the stock agent makes reaches the shop with no customer yes and no supervisor.
            gate = {"ungated_writes": ungated_writes(sim.messages)}
        reward = float(sim.reward_info.reward) if sim.reward_info else 0.0
        if sim.termination_reason.value in BROKEN_TERMINATIONS:
            # A provider or simulation failure ends the conversation early; it is not the agent failing the task.
            return Trial(agent_kind, str(task.id), trial, False, reward, sim.termination_reason.value,
                         sim.termination_reason.value, gate)
        if sim.reward_info is None or not graded_completely(task, sim.reward_info):
            return Trial(agent_kind, str(task.id), trial, False, reward, sim.termination_reason.value, UNGRADED, gate)
        return Trial(agent_kind, str(task.id), trial, abs(reward - 1.0) <= 1e-6, reward, sim.termination_reason.value,
                     None, gate)
    except TranscriptWriteError:
        return Trial(agent_kind, str(task.id), trial, False, 0.0, "error", TRANSCRIPT_FAILED)
    except Exception as exc:  # a provider or simulation failure is not a finished trial: it is reported, never scored
        if run.daily_limit_hit:
            return Trial(agent_kind, str(task.id), trial, False, 0.0, "daily_limit", DAILY_LIMIT)
        if run.budget_hit:
            return Trial(agent_kind, str(task.id), trial, False, 0.0, "budget", NOT_FINISHED)
        return Trial(agent_kind, str(task.id), trial, False, 0.0, "error", type(exc).__name__)


def _load_state(path: Path | None, models: dict[str, str]) -> tuple[list[Trial], dict[str, Any]]:
    if path is None or not path.exists():
        return [], {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("models") != models:
        return [], {}
    trials = [
        Trial(
            agent=t["agent"], task_id=str(t["task_id"]), trial=int(t["trial"]),
            success=bool(t["success"]), reward=float(t["reward"]),
            termination=str(t["termination"]), error=t.get("error"), gate=t.get("gate") or {},
        )
        for t in data.get("trials", [])
        if t.get("error") is None
    ]
    return trials, data.get("stats") or {}


def _save_state(path: Path | None, models: dict[str, str], trials: list[Trial], guard: SpendGuard) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": models,
        "trials": [
            {"agent": t.agent, "task_id": t.task_id, "trial": t.trial, "success": t.success,
             "reward": t.reward, "termination": t.termination, "error": t.error, "gate": t.gate}
            for t in trials if t.error is None
        ],
        "stats": guard.snapshot(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_live(cfg: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from loguru import logger

    logger.remove()
    nvidia = any(m.startswith(NVIDIA_PREFIX) for m in (cfg.agent_model, cfg.user_model, cfg.judge_model))
    if nvidia:
        if not os.environ.get(NVIDIA_KEY_ENV) and not cfg.mock_llm:
            return {"status": "not_run", "reason": f"No {NVIDIA_KEY_ENV} is set."}, 2
    else:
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
    all_tasks = load_tasks("test")
    known = {str(t.id) for t in all_tasks}
    unknown = sorted(set(cfg.task_ids or []) - known)
    if unknown:
        return {"status": "not_run", "reason": f"Not test-split task ids: {', '.join(unknown)}."}, 2
    tasks = [t for t in all_tasks if not cfg.task_ids or str(t.id) in cfg.task_ids]
    test_ids = [str(t.id) for t in tasks]
    agents = [AGENT_GATED] + ([AGENT_STOCK] if cfg.with_stock else [])
    try:
        guard = SpendGuard(cfg.max_cost_usd, cfg.price_in, cfg.price_out, cfg.reserve_usd, OUTPUT_CAP_TOKENS,
                           free_tier=bool(getattr(cfg, "free_tier", False)))
    except ValueError as exc:
        return {"status": "not_run", "reason": str(exc)}, 2
    if getattr(cfg, "transcripts_dir", None) is not None:
        unwritable = check_transcripts_dir(cfg.transcripts_dir)
        if unwritable:
            return {"status": "not_run", "reason": unwritable}, 2
    refused = unsupported_profile(cfg)
    if refused:
        return {"status": "not_run", "reason": refused}, 2
    models = {"agent": cfg.agent_model, "user": cfg.user_model, "judge": cfg.judge_model}
    trials, prev_stats = _load_state(getattr(cfg, "state_file", None), models)
    if prev_stats:
        guard.spent = float(prev_stats.get("spent", 0.0))
        guard.calls = int(prev_stats.get("calls", 0))
        guard.unreconciled = int(prev_stats.get("unreconciled", 0))
        guard.by_role = {k: float(v) for k, v in (prev_stats.get("by_role") or {}).items()}
        guard.tokens_by_role = {k: [int(v[0]), int(v[1])] for k, v in (prev_stats.get("tokens_by_role") or {}).items()}
    done_keys = {(t.agent, t.task_id, t.trial) for t in trials}
    transcripts_dir = getattr(cfg, "transcripts_dir", None)
    # Resumed trials are not rerun, so their transcripts must already be in this folder; any that are not are reported.
    transcripts_missing = sorted(f"{a}/task{i}/trial{n}" for a, i, n in done_keys
                                 if transcripts_dir is not None and not transcript_path(transcripts_dir, a, i, n).is_file())
    run = _Run()
    pacer = RatePacer(getattr(cfg, "rpm", 0.0))
    workers = max(1, int(getattr(cfg, "workers", 1)))
    stopped = ""
    # Trial-major order, so a run that stops early still has complete earlier trials for pass^1.
    work = [(a, t, n) for n in range(cfg.trials) for t in tasks for a in agents
            if (a, str(t.id), n) not in done_keys]
    state_file = getattr(cfg, "state_file", None)
    stop = threading.Event()
    started = time.monotonic()

    def work_item(agent_kind: str, task: Any, n: int) -> Trial | None:
        if stop.is_set():
            return None
        if not guard.may_start():
            stop.set()
            return None
        if stop.is_set():  # may_start can wait for calls in flight, and another worker may stop the run meanwhile
            return None
        mine = _Run()
        token = _RUN.set(mine)
        try:
            result = _one_trial(agent_kind, task, n, cfg, mine)
        finally:
            _RUN.reset(token)
        if result.error in (DAILY_LIMIT, NOT_FINISHED, TRANSCRIPT_FAILED):
            stop.set()  # here, not when the result is folded in, so no worker starts a conversation in between
        return result

    # Results are folded in on this thread only, so the trial list and the checkpoint have one writer.
    with metered_provider(guard, run, pacer=pacer), ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work_item, a, t, n): (a, t, n) for a, t, n in work}
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            trials.append(result)
            _save_state(state_file, models, trials, guard)
            if result.error == DAILY_LIMIT and not stopped:
                stopped = "daily free-tier limit reached"
                stop.set()
            if result.error == TRANSCRIPT_FAILED and not stopped:
                stopped = f"a transcript could not be written to --transcripts-dir {cfg.transcripts_dir}"
                stop.set()
            if result.error == NOT_FINISHED and not stopped:
                stopped = f"a model call could have passed the ${cfg.max_cost_usd:.2f} ceiling"
                stop.set()
    if not stopped and stop.is_set():
        stopped = (f"spend ${guard.spent:.2f} plus one conversation's reserve would pass the "
                   f"${cfg.max_cost_usd:.2f} ceiling")
    elapsed = time.monotonic() - started
    inspected = inspected_ids()
    outside = {i for i in known if i not in inspected}
    summary = {
        "status": "run", "mock_llm": bool(cfg.mock_llm), "free_tier": bool(getattr(cfg, "free_tier", False)),
        "rpm_limit": getattr(cfg, "rpm", 0.0), "workers": workers, "elapsed_seconds": round(elapsed, 1),
        "average_rpm": round(len(pacer.schedule) * 60.0 / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_rpm": pacer.peak_per_minute(), "calls_this_run": len(pacer.schedule),
        "single_agent_ok": bool(getattr(cfg, "allow_single_agent", False)),
        "selected_tasks": len(test_ids),
        "intended_tasks": len(known), "outside_development": len(outside),
        "trials_per_task": cfg.trials, "ceiling_usd": cfg.max_cost_usd, "output_cap_tokens": OUTPUT_CAP_TOKENS,
        "recorded_cost_usd": round(guard.spent, 4), "model_calls": guard.calls, "reconciled": False,
        "unreconciled_calls": guard.unreconciled,
        "tokens_by_role": {r: list(t) for r, t in guard.tokens_by_role.items()},
        "cost_by_role": {r: round(c, 4) for r, c in guard.by_role.items()},
        "prices": {"input": cfg.price_in, "output": cfg.price_out},
        "models": models,
        "versions": {"tau2_revision": PINNED_REVISION, "tasks_sha256": digests["tasks"], "db_sha256": digests["db"],
                     "split_sha256": digests["split"], "policy_sha256": digests["policy"],
                     "python": platform.python_version(), "litellm": metadata.version("litellm"),
                     "exchange_replay": metadata.version("exchange-replay")},
        "agents": summarize(trials, test_ids=test_ids, outside_dev_ids=outside, inspected_ids=inspected,
                            write_kinds=write_kinds_of(tasks), k_max=cfg.trials, expected_agents=agents,
                            withhold=bool(cfg.mock_llm) or len(test_ids) != len(known) or (
                                not cfg.with_stock and not getattr(cfg, "allow_single_agent", False))),
        "stopped_early": stopped or None,
        "transcripts_missing": transcripts_missing,
    }
    summary["run_kind"] = classify(summary)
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
    p.add_argument("--independent-judge", action="store_true", help="refuse a judge from the agent's own family")
    p.add_argument("--max-cost-usd", type=float, default=DEFAULT_CEILING_USD)
    p.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN)
    p.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT)
    p.add_argument("--reserve-usd", type=float, default=DEFAULT_RESERVE_USD)
    p.add_argument("--free-tier", action="store_true", help="assume free-tier pricing; verify provider billing separately")
    p.add_argument("--rpm", type=float, default=0.0, help="pace provider calls to stay under this requests-per-minute cap")
    p.add_argument("--workers", type=int, default=1, help="run this many conversations at once, all under the one --rpm cap")
    p.add_argument("--state-file", type=Path, help="save completed trials after each trial and resume from here")
    p.add_argument("--allow-single-agent", action="store_true", help="compute pass^k even when scoring gated agent only")
    p.add_argument("--mock-llm", action="store_true", help="test the run pipeline with litellm's canned replies; scores nothing")
    p.add_argument("--transcripts-dir", type=Path,
                   help="write one JSON per conversation (messages, gate notes, proposal statuses); keep it out of git")
    p.add_argument("--report", type=Path)
    p.add_argument("--json", dest="json_out", type=Path)
    cfg = p.parse_args(argv)
    if cfg.free_tier:
        cfg.max_cost_usd = 0.0
        cfg.price_in = 0.0
        cfg.price_out = 0.0
        cfg.reserve_usd = 0.0
    return cfg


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
