"""pass^k, per-action counts, the spend guard and the report for the tau2 retail score. No tau2 import, no model call."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from math import comb
from typing import Any

AGENT_GATED = "gated"
AGENT_STOCK = "stock"
# A trial the spend ceiling stopped before it finished: not a pass and not a counted failure.
NOT_FINISHED = "BudgetExceeded"
# The judge returned fewer results than the task has assertions, so tau2's reward is not trusted for it.
UNGRADED = "JudgeIncomplete"


@dataclass
class Trial:
    agent: str
    task_id: str
    trial: int
    success: bool
    reward: float
    termination: str
    error: str | None = None
    agent_input_tokens: int = 0
    agent_output_tokens: int = 0
    user_input_tokens: int = 0
    user_output_tokens: int = 0
    gate: dict[str, Any] = field(default_factory=dict)


def pass_hat_k(successes_by_task: dict[str, list[bool]], k: int) -> float | None:
    """pass^k as tau2 defines it: C(c, k) / C(n, k) for c passes in n trials, averaged over tasks.
    None when a task has fewer than k trials."""
    if not successes_by_task or any(len(v) < k for v in successes_by_task.values()):
        return None
    return sum(comb(sum(v), k) / comb(len(v), k) for v in successes_by_task.values()) / len(successes_by_task)


def pass_table(trials: list[Trial], task_ids: set[str], k_max: int) -> dict[int, dict[str, Any]]:
    """Every intended task is in the average. One with fewer than k finished trials makes pass^k n/a, so a partial
    run never reports a rate for a split it did not cover."""
    by_task: dict[str, list[bool]] = {task_id: [] for task_id in task_ids}
    for t in sorted(trials, key=lambda t: t.trial):
        if t.task_id in task_ids and t.error != NOT_FINISHED:
            by_task[t.task_id].append(t.success)
    table: dict[int, dict[str, Any]] = {}
    for k in range(1, k_max + 1):
        value = pass_hat_k(by_task, k)
        table[k] = {"rate": None if value is None else round(value, 4), "tasks": len(by_task),
                    "covered": sum(1 for v in by_task.values() if len(v) >= k)}
    return table


def per_action_counts(trials: list[Trial], write_kinds: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """For each write kind, how many trials on tasks whose reference path uses it passed. A task using a kind
    twice counts once; a task using several kinds counts under each."""
    counts: dict[str, dict[str, int]] = {}
    for t in trials:
        if t.error == NOT_FINISHED:
            continue
        for kind in set(write_kinds.get(t.task_id, [])):
            entry = counts.setdefault(kind, {"trials": 0, "passes": 0})
            entry["trials"] += 1
            entry["passes"] += int(t.success)
    return dict(sorted(counts.items()))


class BudgetExceeded(Exception):
    """Raised at the provider boundary when a call could take the run past its ceiling."""


class SpendGuard:
    """Meters model calls and refuses one whose estimate would pass the ceiling.

    A call holds an estimate (input approximated, output a fixed allowance) before it is made and settles to its
    reported token use after, so workers running at once share one ceiling. The estimate is not a bound: no output cap
    is sent, and a call that raises is released uncounted. Calls that returned stay counted by role (agent, customer,
    judge) when their trial later fails. Cost is token use times the plan's prices: an estimate of the bill."""

    def __init__(self, ceiling_usd: float, price_in: float, price_out: float, reserve_usd: float,
                 call_output_tokens: int = 8192) -> None:
        self.ceiling, self.price_in, self.price_out, self.reserve = ceiling_usd, price_in, price_out, reserve_usd
        self.call_output_tokens = call_output_tokens
        self.spent = 0.0
        self.held = 0.0
        self.by_role: dict[str, float] = {}
        self.calls = 0
        self._lock = threading.Lock()

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.price_in / 1e6 + output_tokens * self.price_out / 1e6

    def may_start(self) -> bool:
        """Admit a conversation only while its reserve fits beside what is spent and what calls hold."""
        with self._lock:
            return self.spent + self.held + self.reserve <= self.ceiling

    def begin_call(self, input_tokens: int) -> float:
        worst = self.cost(input_tokens, self.call_output_tokens)
        with self._lock:
            if self.spent + self.held + worst > self.ceiling:
                raise BudgetExceeded(f"a call could pass the ${self.ceiling:.2f} ceiling "
                                     f"(${self.spent:.2f} spent, ${self.held:.2f} held)")
            self.held += worst
        return worst

    def settle_call(self, held: float, role: str, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.held -= held
            actual = self.cost(input_tokens, output_tokens)
            self.spent += actual
            self.by_role[role] = self.by_role.get(role, 0.0) + actual
            self.calls += 1

    def release_call(self, held: float) -> None:
        with self._lock:
            self.held -= held


def summarize(trials: list[Trial], *, test_ids: list[str], outside_dev_ids: set[str], inspected_ids: set[str],
              write_kinds: dict[str, list[str]], k_max: int) -> dict[str, Any]:
    """Per agent: pass^1..k on the selected test tasks, on those outside the original development set and on the
    inspected ones."""
    out: dict[str, Any] = {}
    selected = set(test_ids)
    for agent in sorted({t.agent for t in trials}):
        mine = [t for t in trials if t.agent == agent]
        gate_totals: dict[str, int] = {}
        for t in mine:
            for key, value in t.gate.items():
                if isinstance(value, int):
                    gate_totals[key] = gate_totals.get(key, 0) + value
        out[agent] = {
            "trials": len(mine),
            "unfinished": sum(1 for t in mine if t.error == NOT_FINISHED),
            "errors": sum(1 for t in mine if t.error and t.error != NOT_FINISHED),
            "pass_hat_k_all": pass_table(mine, selected, k_max),
            "pass_hat_k_outside_development": pass_table(mine, outside_dev_ids & selected, k_max),
            "pass_hat_k_inspected": pass_table(mine, inspected_ids & selected, k_max),
            "per_action": per_action_counts(mine, write_kinds),
            "gate": gate_totals,
            "tokens": {
                "agent_input": sum(t.agent_input_tokens for t in mine),
                "agent_output": sum(t.agent_output_tokens for t in mine),
                "user_input": sum(t.user_input_tokens for t in mine),
                "user_output": sum(t.user_output_tokens for t in mine),
            },
        }
    return out


def classify(summary: dict[str, Any]) -> str:
    """'smoke' for a canned-reply or hand-picked-task run, 'incomplete' when a cell for the whole split is missing,
    else 'benchmark'."""
    if summary.get("mock_llm") or summary["selected_tasks"] != summary["intended_tasks"]:
        return "smoke"
    if not summary["agents"]:
        return "incomplete"
    for data in summary["agents"].values():
        if any(cell["rate"] is None for cell in data["pass_hat_k_all"].values()):
            return "incomplete"
    return "benchmark"


def _rate(cell: dict[str, Any]) -> str:
    if cell["rate"] is None:
        return f"n/a ({cell['covered']} of {cell['tasks']} tasks have enough trials)"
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
        lines += ["**Incomplete run.** At least one task has fewer finished trials than the pass^k it is asked for; "
                  "those cells read n/a.", ""]
    roles = ", ".join(f"{r} ${c:.2f}" for r, c in sorted(summary["cost_by_role"].items())) or "none"
    lines += [
        "This is a custom tau2 score, not a leaderboard result: the gated agent runs inside tau2's simulator and "
        "evaluator, and the simulated customer and the judge use the models listed below.", "",
        f"- Benchmark: tau2-bench retail test split ({summary['intended_tasks']} tasks) at revision "
        f"`{v['tau2_revision']}`; SHA-256 of `tasks.json` `{v['tasks_sha256']}`, `db.json` `{v['db_sha256']}`, "
        f"`split_tasks.json` `{v['split_sha256']}`, `policy.md` `{v['policy_sha256']}`.",
        f"- Versions: Python {v['python']}, litellm {v['litellm']}, exchange-replay {v['exchange_replay']}.",
        f"- Models: agent `{summary['models']['agent']}`, customer `{summary['models']['user']}`, "
        f"judge `{summary['models']['judge']}`.",
        f"- Trials per task: {summary['trials_per_task']}. Spend ceiling ${summary['ceiling_usd']:.2f}. Metered "
        f"model-call cost ${summary['recorded_cost_usd']:.2f} over {summary['model_calls']} calls ({roles}), "
        f"including calls of trials that later failed (a call that raised is not counted); estimated from token use at ${summary['prices']['input']}/M input "
        f"and ${summary['prices']['output']}/M output tokens, not read from a bill.",
        f"- Cohort: {summary['outside_development']} of the {summary['intended_tasks']} test tasks are outside the "
        f"original eight-case development set; the other "
        f"{summary['intended_tasks'] - summary['outside_development']} were inspected while the agent was built. "
        "Reference paths of all of them were replayed without a model.", ""]
    if summary.get("stopped_early"):
        lines += [f"**The run stopped early:** {summary['stopped_early']}", ""]
    for agent, data in summary["agents"].items():
        label = "Gated agent (Exchange Replay)" if agent == AGENT_GATED else "Stock tau2 agent"
        ks = data["pass_hat_k_all"]
        lines += [f"## {label}", "",
                  f"Trials: {data['trials']}; unfinished at the spend ceiling: {data['unfinished']}; errored or "
                  f"ungraded (counted as failures): {data['errors']}.", ""]
        if kind != "smoke":
            lines += ["| Task set | " + " | ".join(f"pass^{k}" for k in ks) + " |",
                      "| --- | " + " | ".join("---" for _ in ks) + " |"]
            for title, key in (("All test tasks", "pass_hat_k_all"),
                               ("Tasks outside the development set", "pass_hat_k_outside_development"),
                               ("Inspected exchange tasks", "pass_hat_k_inspected")):
                lines.append(f"| {title} | " + " | ".join(_rate(c) for c in data[key].values()) + " |")
            lines += ["", "Per-action passes (trials on tasks whose reference path uses the action):", "",
                      "| Action | Passed | Trials |", "| --- | --- | --- |"]
            lines += [f"| `{k}` | {c['passes']} | {c['trials']} |" for k, c in data["per_action"].items()]
        if data["gate"]:
            lines += ["", "Gate counts: " + ", ".join(f"{k} {data['gate'][k]}" for k in sorted(data["gate"])) + "."]
        tk = data["tokens"]
        lines += ["", f"Tokens: agent {tk['agent_input']:,} in / {tk['agent_output']:,} out; "
                      f"customer {tk['user_input']:,} in / {tk['user_output']:,} out.", ""]
    return "\n".join(lines) + "\n"
