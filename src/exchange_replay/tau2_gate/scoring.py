"""pass^k, per-action counts, the spend guard and the report for the tau2 retail score. No tau2 import, no model call."""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass, field
from math import comb
from typing import Any

AGENT_GATED = "gated"
AGENT_STOCK = "stock"
# A trial the spend ceiling stopped before it finished.
NOT_FINISHED = "BudgetExceeded"
# The judge's results did not match the task's required checks one to one, so tau2's reward is not trusted for it.
UNGRADED = "JudgeIncomplete"


DAILY_LIMIT = "DailyLimitExceeded"


@dataclass
class Trial:
    agent: str
    task_id: str
    trial: int
    success: bool
    reward: float
    termination: str
    error: str | None = None
    gate: dict[str, Any] = field(default_factory=dict)


def pass_hat_k(successes_by_task: dict[str, list[bool]], k: int) -> float | None:
    """pass^k as tau2 defines it: C(c, k) / C(n, k) for c passes in n trials, averaged over tasks.
    None when a task has fewer than k trials."""
    if not successes_by_task or any(len(v) < k for v in successes_by_task.values()):
        return None
    return sum(comb(sum(v), k) / comb(len(v), k) for v in successes_by_task.values()) / len(successes_by_task)


def per_task_pass_hat_k(trials: list[Trial], agent: str, task_ids: list[str], k: int) -> dict[str, float]:
    """Each task's own C(c, k) / C(n, k) for one agent, the term pass^k averages. Only finished trials count, and every
    task must have at least k of them: a gap over fewer tasks would not be the gap the table reports."""
    outcomes: dict[str, list[bool]] = {task_id: [] for task_id in task_ids}
    for t in trials:
        if t.agent == agent and t.task_id in outcomes and t.error is None:
            outcomes[t.task_id].append(t.success)
    if any(len(v) < k for v in outcomes.values()):
        raise ValueError(f"{agent} has a task with fewer than {k} finished trials")
    return {task_id: comb(sum(v), k) / comb(len(v), k) for task_id, v in outcomes.items()}


def paired_bootstrap_gap(first: dict[str, float], second: dict[str, float], *, draws: int = 10_000,
                         seed: int = 0) -> dict[str, float]:
    """The mean of first minus second over tasks, with a percentile 95% interval from resampling whole tasks with
    replacement. Both agents' scores for one task move together in a draw, which is what pairing means."""
    if first.keys() != second.keys() or not first:
        raise ValueError("a paired gap needs the same non-empty set of tasks on both sides")
    diffs = [first[t] - second[t] for t in sorted(first)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {"gap": sum(diffs) / n, "low": means[int(0.025 * draws)], "high": means[int(0.975 * draws) - 1],
            "tasks_worse": sum(1 for d in diffs if d < -1e-9), "tasks_better": sum(1 for d in diffs if d > 1e-9),
            "tasks_tied": sum(1 for d in diffs if abs(d) <= 1e-9)}


def pass_table(trials: list[Trial], task_ids: set[str], k_max: int) -> dict[int, dict[str, Any]]:
    """Every intended task is in the average. A trial that errored or never finished is not a finished trial, so a
    task short of k of them leaves pass^k n/a instead of lowering or inflating it."""
    by_task: dict[str, list[bool]] = {task_id: [] for task_id in task_ids}
    for t in sorted(trials, key=lambda t: t.trial):
        if t.task_id in task_ids and t.error is None:
            by_task[t.task_id].append(t.success)
    table: dict[int, dict[str, Any]] = {}
    for k in range(1, k_max + 1):
        value = pass_hat_k(by_task, k)
        table[k] = {"rate": None if value is None else round(value, 4), "tasks": len(by_task),
                    "covered": sum(1 for v in by_task.values() if len(v) >= k)}
    return table


def per_action_counts(trials: list[Trial], write_kinds: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """For each write kind, how many finished trials on tasks whose reference path uses it passed. A task using a kind
    twice counts once; a task using several kinds counts under each."""
    counts: dict[str, dict[str, int]] = {}
    for t in trials:
        if t.error is not None:
            continue
        for kind in set(write_kinds.get(t.task_id, [])):
            entry = counts.setdefault(kind, {"trials": 0, "passes": 0})
            entry["trials"] += 1
            entry["passes"] += int(t.success)
    return dict(sorted(counts.items()))


class BudgetExceeded(Exception):
    """Raised at the provider boundary when a call's cap could take the run past its ceiling."""


class SpendGuard:
    """Meters model calls against a ceiling shared by every worker.

    Each call is bounded only under two assumptions the guard cannot check: the caller passes the model's published
    maximum input as the call's input tokens, and the prices are the provider's real ones (the plan's prices are unverified). Given those, the
    runner's output-token cap and zero retries keep a call's cost under input bound plus cap. `begin_call` reserves that
    bound under the lock, and settlement swaps the reservation for the call's cost in the same step, so recorded spend
    plus the bounds of calls still in flight never passes the ceiling, however many workers call at once. A call whose
    bound does not fit waits while other calls are in flight, since they usually settle well under their bounds, and is
    refused once none is. A call that raises, or whose usage cannot be trusted, is charged at its bound and counted as
    unreconciled. Cost is token use times those prices: an estimate of the bill, to reconcile before publishing."""

    def __init__(self, ceiling_usd: float, price_in: float, price_out: float, reserve_usd: float,
                 output_cap_tokens: int = 8192, *, free_tier: bool = False) -> None:
        settings = {"ceiling": ceiling_usd, "input price": price_in, "output price": price_out, "reserve": reserve_usd}
        bad = sorted(name for name, v in settings.items()
                     if not math.isfinite(v) or v < 0 or (not free_tier and v == 0 and name != "reserve"))
        if bad or output_cap_tokens <= 0:
            raise ValueError(f"spend settings must be finite and positive (reserve may be 0): {', '.join(bad)}")
        self.ceiling, self.price_in, self.price_out, self.reserve = ceiling_usd, price_in, price_out, reserve_usd
        self.output_cap_tokens = output_cap_tokens
        self.free_tier = free_tier
        self.spent = 0.0
        self.unreconciled = 0
        self.by_role: dict[str, float] = {}
        self.tokens_by_role: dict[str, list[int]] = {}
        self.calls = 0
        self.reserved = 0.0
        self.in_flight = 0
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.price_in / 1e6 + output_tokens * self.price_out / 1e6

    def _fits(self, amount: float) -> bool:
        """With the lock held: whether `amount` fits beside recorded spend and every in-flight reservation, waiting for
        in-flight calls to settle while it does not. Waiting keys on the in-flight count, not on `reserved`, because
        float subtraction can leave `reserved` a hair above zero with nothing in flight."""
        while self.spent + self.reserved + amount > self.ceiling and self.in_flight:
            self._settled.wait()
        return self.spent + self.reserved + amount <= self.ceiling

    def may_start(self) -> bool:
        """Start a conversation only while one conversation's reserve fits under the ceiling beside calls in flight."""
        with self._lock:
            return self._fits(self.reserve)

    def bound(self, input_tokens: int) -> float:
        return self.cost(input_tokens, self.output_cap_tokens)

    def begin_call(self, input_tokens: int) -> float:
        """Reserve the call's bound and return it; the caller hands it back through exactly one of `settle_call`,
        `charge_unknown` (both with `reserved=`) or `release`."""
        bound = self.bound(input_tokens)
        with self._lock:
            if not self._fits(bound):
                raise BudgetExceeded(f"a call could pass the ${self.ceiling:.2f} ceiling (${self.spent:.2f} spent)")
            self.reserved += bound
            self.in_flight += 1
        return bound

    def release(self, reserved: float) -> None:
        """Return a reservation for a call that was not billed."""
        with self._lock:
            self._unreserve(reserved)

    def settle_call(self, role: str, input_tokens: int, output_tokens: int, *,
                    reserved: float | None = None) -> None:
        self._add(role, self.cost(input_tokens, output_tokens), input_tokens, output_tokens, reserved)

    def charge_unknown(self, role: str, bound: float, input_tokens: int, *,
                       reserved: float | None = None) -> None:
        with self._lock:
            self.unreconciled += 1
        self._add(role, bound, input_tokens, self.output_cap_tokens, reserved)

    def _unreserve(self, reserved: float | None) -> None:
        if reserved is not None:
            self.in_flight -= 1
            self.reserved = self.reserved - reserved if self.in_flight else 0.0
            self._settled.notify_all()

    def _add(self, role: str, cost: float, input_tokens: int, output_tokens: int,
             reserved: float | None) -> None:
        # Spend rises and the reservation falls under one lock hold, so no admission sees the call counted twice or not at all.
        with self._lock:
            self.spent += cost
            self.by_role[role] = self.by_role.get(role, 0.0) + cost
            tokens = self.tokens_by_role.setdefault(role, [0, 0])
            tokens[0] += input_tokens
            tokens[1] += output_tokens
            self.calls += 1
            self._unreserve(reserved)

    def snapshot(self) -> dict[str, Any]:
        """A consistent copy of the totals, for a checkpoint written while workers still add calls."""
        with self._lock:
            return {"spent": self.spent, "calls": self.calls, "unreconciled": self.unreconciled,
                    "by_role": dict(self.by_role), "tokens_by_role": {r: list(t) for r, t in self.tokens_by_role.items()}}


def summarize(trials: list[Trial], *, test_ids: list[str], outside_dev_ids: set[str], inspected_ids: set[str],
              write_kinds: dict[str, list[str]], k_max: int, expected_agents: list[str],
              withhold: bool = False) -> dict[str, Any]:
    """Per expected agent: pass^1..k on the selected test tasks, on those outside the original development set and on
    the inspected ones. When any expected agent lacks k_max finished trials on a selected task, or `withhold` is set
    (canned, hand-picked or single-agent runs), every agent's rates are blanked in this one place, so the report and
    the JSON cannot disagree."""
    selected = set(test_ids)
    out: dict[str, Any] = {}
    tables_of: dict[str, dict[str, Any]] = {}
    for agent in expected_agents:
        mine = [t for t in trials if t.agent == agent]
        gate_totals: dict[str, int] = {}
        for t in mine:
            for key, value in t.gate.items():
                if isinstance(value, int):
                    gate_totals[key] = gate_totals.get(key, 0) + value
        tables = {
            "pass_hat_k_all": pass_table(mine, selected, k_max),
            "pass_hat_k_outside_development": pass_table(mine, outside_dev_ids & selected, k_max),
            "pass_hat_k_inspected": pass_table(mine, inspected_ids & selected, k_max),
        }
        complete = bool(tables["pass_hat_k_all"][k_max]["tasks"]) and \
            tables["pass_hat_k_all"][k_max]["covered"] == tables["pass_hat_k_all"][k_max]["tasks"]
        tables_of[agent] = tables
        out[agent] = {
            "trials": len(mine),
            "unfinished": sum(1 for t in mine if t.error == NOT_FINISHED),
            "errors": sum(1 for t in mine if t.error and t.error != NOT_FINISHED),
            "complete": complete,
            **tables,
            "per_action": per_action_counts(mine, write_kinds),
            "gate": gate_totals,
        }
    # One decision for the whole comparison: a rate of one agent only means something beside a valid run of the other.
    if withhold or not all(a["complete"] for a in out.values()):
        for tables in tables_of.values():
            for table in tables.values():
                for cell in table.values():
                    cell["rate"] = None
    return out


def classify(summary: dict[str, Any]) -> str:
    """'smoke' for a canned-reply or hand-picked-task run, 'incomplete' when any expected agent lacks finished trials,
    else 'benchmark'. The JSON carries the same value, so a numeric cell never outlives a failed batch."""
    if summary.get("mock_llm") or summary["selected_tasks"] != summary["intended_tasks"]:
        return "smoke"
    if summary.get("single_agent_ok") and AGENT_STOCK not in summary["agents"]:
        gated = summary["agents"].get(AGENT_GATED)
        return "benchmark" if gated and gated["complete"] else "incomplete"
    both = AGENT_GATED in summary["agents"] and AGENT_STOCK in summary["agents"]
    return "benchmark" if both and all(a["complete"] for a in summary["agents"].values()) else "incomplete"


def _rate(cell: dict[str, Any]) -> str:
    if cell["rate"] is None:
        return f"n/a ({cell['covered']} of {cell['tasks']} tasks have enough finished trials)"
    return f"{cell['rate']:.3f} ({cell['tasks']} tasks)"


def render_report(summary: dict[str, Any]) -> str:
    lines = ["# tau2-bench retail test split: Exchange Replay score", ""]
    if summary["status"] != "run":
        lines += [f"**Live scoring: NOT RUN.** {summary['reason']}", "", "No model was called and nothing was spent."]
        return "\n".join(lines) + "\n"
    kind = classify(summary)
    v = summary["versions"]
    if kind == "smoke":
        lines += ["**Pipeline check, not a score.** " + ("Canned replies stood in for every model. "
                                                         if summary.get("mock_llm") else "") +
                  f"It ran {summary['selected_tasks']} of the {summary['intended_tasks']} test tasks, so no "
                  "split-wide rate is reported.", ""]
    elif kind == "incomplete":
        lines += ["**Incomplete run: no score.** An agent is missing or has a task without enough finished trials "
                  "(provider, judge or budget failures do not count as finished); its rates read n/a.", ""]
    roles = ", ".join(f"{r} ${c:.2f}" for r, c in sorted(summary["cost_by_role"].items())) or "none"
    tokens = "; ".join(f"{r} {t[0]:,} in / {t[1]:,} out" for r, t in sorted(summary["tokens_by_role"].items())) or "none"
    lines += [
        "This is a custom tau2 score, not a leaderboard result: the gated agent runs inside tau2's simulator and "
        "evaluator, and the simulated customer and the judge use the models listed below.", "",
        f"- Benchmark: tau2-bench retail test split ({summary['intended_tasks']} tasks) at revision "
        f"`{v['tau2_revision']}`; SHA-256 of `tasks.json` `{v['tasks_sha256']}`, `db.json` `{v['db_sha256']}`, "
        f"`split_tasks.json` `{v['split_sha256']}`, `policy.md` `{v['policy_sha256']}`.",
        f"- Versions: Python {v['python']}, litellm {v['litellm']}, exchange-replay {v['exchange_replay']}.",
        f"- Models: agent `{summary['models']['agent']}`, customer `{summary['models']['user']}`, "
        f"judge `{summary['models']['judge']}`.",
        f"- Trials per task: {summary['trials_per_task']}. "
        + ("Free-tier mode (billing not verified by the runner); " if summary.get("free_tier") else f"Spend ceiling ${summary['ceiling_usd']:.2f}; ")
        + f"calls run one at a time with an output cap of {summary['output_cap_tokens']:,} tokens"
        + (f", paced at {summary['rpm_limit']:g} RPM by {summary.get('workers', 1)} "
           f"{'worker' if summary.get('workers', 1) == 1 else 'workers'} sharing the one cap "
           f"(average {summary.get('average_rpm', 0)} RPM, busiest minute {summary.get('peak_rpm', 0)} calls)."
           if summary.get("rpm_limit") else "."),
        f"- Cost, estimated from token use at ${summary['prices']['input']}/M input and "
        f"${summary['prices']['output']}/M output tokens, not read from a bill: ${summary['recorded_cost_usd']:.2f} over "
        f"{summary['model_calls']} calls ({roles}). {summary['unreconciled_calls']} calls raised or returned no "
        "usage and are charged at their bound. **Reconcile with the provider's bill before publishing this as actual "
        "cost.**",
        f"- Tokens by role: {tokens}.",
        f"- Cohort: {summary['outside_development']} of the {summary['intended_tasks']} test tasks are outside the "
        f"original eight-case development set; the other "
        f"{summary['intended_tasks'] - summary['outside_development']} were inspected while the agent was built. "
        "Reference paths of all of them were replayed without a model.", ""]
    if summary.get("transcripts_missing"):
        lines += [f"**Transcripts missing for {len(summary['transcripts_missing'])} resumed conversations** "
                  "(keep the state file and the transcripts folder together): "
                  + ", ".join(summary["transcripts_missing"]), ""]
    if summary.get("stopped_early"):
        lines += [f"**The run stopped early:** {summary['stopped_early']}", ""]
    for agent, data in summary["agents"].items():
        label = "Gated agent (Exchange Replay)" if agent == AGENT_GATED else "Stock tau2 agent"
        ks = data["pass_hat_k_all"]
        lines += [f"## {label}", "",
                  f"Trials: {data['trials']}; unfinished at the spend ceiling: {data['unfinished']}; errored or "
                  f"ungraded (not finished): {data['errors']}.", ""]
        if kind != "smoke":
            lines += ["| Task set | " + " | ".join(f"pass^{k}" for k in ks) + " |",
                      "| --- | " + " | ".join("---" for _ in ks) + " |"]
            for title, key in (("All test tasks", "pass_hat_k_all"),
                               ("Tasks outside the development set", "pass_hat_k_outside_development"),
                               ("Inspected exchange tasks", "pass_hat_k_inspected")):
                lines.append(f"| {title} | " + " | ".join(_rate(c) for c in data[key].values()) + " |")
            lines += ["", "Per-action passes (finished trials on tasks whose reference path uses the action):", "",
                      "| Action | Passed | Trials |", "| --- | --- | --- |"]
            lines += [f"| `{k}` | {c['passes']} | {c['trials']} |" for k, c in data["per_action"].items()]
        if data["gate"]:
            lines += ["", "Gate counts: " + ", ".join(f"{k} {data['gate'][k]}" for k in sorted(data["gate"])) + "."]
        lines.append("")
    return "\n".join(lines) + "\n"
