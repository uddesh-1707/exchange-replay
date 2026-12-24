"""pass^k, per-action counts, the spend guard and the report for the tau2 retail score. No tau2 import, no model call."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Any

AGENT_GATED = "gated"
AGENT_STOCK = "stock"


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
    by_task: dict[str, list[bool]] = {}
    for t in sorted(trials, key=lambda t: t.trial):
        if t.task_id in task_ids:
            by_task.setdefault(t.task_id, []).append(t.success)
    table: dict[int, dict[str, Any]] = {}
    for k in range(1, k_max + 1):
        value = pass_hat_k(by_task, k)
        table[k] = {"rate": None if value is None else round(value, 4), "tasks": len(by_task)}
    return table


def per_action_counts(trials: list[Trial], write_kinds: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """For each write kind, how many trials on tasks whose reference path uses it passed. A task using a kind
    twice counts once; a task using several kinds counts under each."""
    counts: dict[str, dict[str, int]] = {}
    for t in trials:
        for kind in set(write_kinds.get(t.task_id, [])):
            entry = counts.setdefault(kind, {"trials": 0, "passes": 0})
            entry["trials"] += 1
            entry["passes"] += int(t.success)
    return dict(sorted(counts.items()))


def estimate_cost(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    return round(input_tokens * price_in / 1e6 + output_tokens * price_out / 1e6, 4)


class SpendGuard:
    """Stops new conversations once the next one could take the run past its ceiling."""

    def __init__(self, ceiling_usd: float, price_in: float, price_out: float, reserve_usd: float) -> None:
        self.ceiling, self.price_in, self.price_out, self.reserve = ceiling_usd, price_in, price_out, reserve_usd
        self.spent = 0.0

    def record(self, trial: Trial) -> None:
        self.spent += estimate_cost(trial.agent_input_tokens + trial.user_input_tokens,
                                    trial.agent_output_tokens + trial.user_output_tokens, self.price_in, self.price_out)

    def may_start(self) -> bool:
        return self.spent + self.reserve <= self.ceiling


def summarize(trials: list[Trial], *, test_ids: list[str], inspected_ids: set[str], write_kinds: dict[str, list[str]],
              k_max: int) -> dict[str, Any]:
    """Per agent: pass^1..k on all test tasks, on the never-inspected ones and on the inspected ones."""
    fresh = set(test_ids) - inspected_ids
    out: dict[str, Any] = {}
    for agent in sorted({t.agent for t in trials}):
        mine = [t for t in trials if t.agent == agent]
        gate_totals: dict[str, int] = {}
        for t in mine:
            for key, value in t.gate.items():
                if isinstance(value, int):
                    gate_totals[key] = gate_totals.get(key, 0) + value
        out[agent] = {
            "trials": len(mine),
            "errors": sum(1 for t in mine if t.error),
            "pass_hat_k_all": pass_table(mine, set(test_ids), k_max),
            "pass_hat_k_never_inspected": pass_table(mine, fresh, k_max),
            "pass_hat_k_inspected": pass_table(mine, inspected_ids & set(test_ids), k_max),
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


def _rate(cell: dict[str, Any]) -> str:
    return "n/a" if cell["rate"] is None else f"{cell['rate']:.3f} ({cell['tasks']} tasks)"


def render_report(summary: dict[str, Any]) -> str:
    lines = ["# tau2-bench retail test split: Exchange Replay score", ""]
    if summary["status"] != "run":
        lines += [f"**Live scoring: NOT RUN.** {summary['reason']}", "", "No model was called and nothing was spent."]
        return "\n".join(lines) + "\n"
    v = summary["versions"]
    lines += [
        "This is a custom tau2 score, not a leaderboard result: the gated agent runs inside tau2's simulator and "
        "evaluator, and the simulated customer and the judge use the models listed below.", "",
        f"- Benchmark: tau2-bench retail test split ({summary['test_tasks']} tasks) at revision `{v['tau2_revision']}`; "
        f"`tasks.json` SHA-256 `{v['tasks_sha256']}`, `db.json` SHA-256 `{v['db_sha256']}`.",
        f"- Versions: Python {v['python']}, litellm {v['litellm']}, exchange-replay {v['exchange_replay']}.",
        f"- Models: agent `{summary['models']['agent']}`, customer `{summary['models']['user']}`, "
        f"judge `{summary['models']['judge']}`.",
        f"- Trials per task: {summary['trials_per_task']}. Spend ceiling ${summary['ceiling_usd']:.2f}; "
        f"estimated spend ${summary['estimated_cost_usd']:.2f} at ${summary['prices']['input']}/M input and "
        f"${summary['prices']['output']}/M output tokens.",
        f"- Never-inspected tasks: {summary['never_inspected']} of the {summary['test_tasks']}; the other "
        f"{summary['test_tasks'] - summary['never_inspected']} are the exchange cases inspected while the agent was built.",
        ""]
    if summary.get("stopped_early"):
        lines += [f"**The run stopped early:** {summary['stopped_early']}", ""]
    for agent, data in summary["agents"].items():
        label = "Gated agent (Exchange Replay)" if agent == AGENT_GATED else "Stock tau2 agent"
        ks = data["pass_hat_k_all"]
        lines += [f"## {label}", "",
                  f"Trials run: {data['trials']}; trials that errored (counted as failures): {data['errors']}.", "",
                  "| Task set | " + " | ".join(f"pass^{k}" for k in ks) + " |",
                  "| --- | " + " | ".join("---" for _ in ks) + " |"]
        for title, key in (("All test tasks", "pass_hat_k_all"), ("Never-inspected tasks", "pass_hat_k_never_inspected"),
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
