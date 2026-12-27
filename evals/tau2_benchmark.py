"""Multi-model tau2 retail benchmark: one gated-versus-stock run per agent model, one shared customer and judge.

    python -m evals.tau2_benchmark --plan evals/tau2_benchmark_plan.json --runs RUNS --spend-approval REF \
        --extra-trials-approval REF                    # runs (and resumes) every agent model, NVIDIA free tier only
    python -m evals.tau2_benchmark --plan evals/tau2_benchmark_plan.json --runs RUNS --report evals/tau2_report.md

RUNS holds one folder per agent model with its state file, transcripts and result JSON. A run saves after every
trial, so rerunning the same command resumes. The report step reads those folders and rewrites only the section of
the report between its markers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals import tau2_runner
from exchange_replay.tau2_gate.scoring import (
    AGENT_GATED,
    AGENT_STOCK,
    Trial,
    paired_bootstrap_gap,
    pass_table,
    per_task_pass_hat_k,
)

START, END = "<!-- multi-model:start -->", "<!-- multi-model:end -->"
RPM = 38.0
# The slower free-catalog models answer in tens of seconds, so the 38 requests per minute are only reached with many
# conversations in flight.
WORKERS = 32
RETRY_PASSES = 3


def slug(model: str) -> str:
    return model.removeprefix(tau2_runner.NVIDIA_PREFIX).replace("/", "__")


def load_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if len(plan["agents"]) != len({a["model"] for a in plan["agents"]}):
        problems.append("an agent model is listed twice")
    if any(tau2_runner.model_family(plan["judge"]) == tau2_runner.model_family(a["model"]) for a in plan["agents"]):
        problems.append("the judge shares a family with an agent")
    if problems:
        raise SystemExit("Benchmark plan refused: " + "; ".join(problems) + ".")
    return plan


def run_args(plan: dict[str, Any], agent: dict[str, Any], runs: Path, spend: str, extra: str) -> list[str]:
    folder = runs / slug(agent["model"])
    return ["--live", "--spend-approval", spend, "--extra-trials-approval", extra, "--free-tier", "--rpm", f"{RPM:g}",
            "--workers", str(agent.get("workers", WORKERS)), "--trials", str(plan["trials"]), "--independent-judge",
            "--agent-model", agent["model"], "--user-model", plan["customer"], "--judge-model", plan["judge"],
            *(["--task-ids", *agent["task_ids"]] if agent.get("task_ids") else []),
            "--state-file", str(folder / "state.json"), "--transcripts-dir", str(folder / "transcripts"),
            "--json", str(folder / "result.json"), "--report", str(folder / "report.md")]


def finished(result: dict[str, Any]) -> bool:
    """Both agents have the required finished trials on every selected task. A run on a task subset reads as a smoke
    run to the runner, which blanks its rates; the report recomputes them from the state file, so this is the test."""
    agents = result.get("agents") or {}
    return result.get("status") == "run" and bool(agents) and all(a["complete"] for a in agents.values())


def run_all(plan: dict[str, Any], runs: Path, spend: str, extra: str) -> int:
    """Each agent model runs to completion before the next, so the rate cap is never split between models."""
    for agent in plan["agents"]:
        folder = runs / slug(agent["model"])
        folder.mkdir(parents=True, exist_ok=True)
        # A conversation that errored is not saved, so another pass over the same state file reruns only those.
        for _ in range(RETRY_PASSES):
            code = tau2_runner.main(run_args(plan, agent, runs, spend, extra))
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            if code or result.get("stopped_early") or finished(result):
                break
        if code or result.get("stopped_early") or not finished(result):
            print(f"{agent['model']} did not finish: {result.get('stopped_early') or result.get('reason') or result.get('run_kind')}")
            return code or 1
    return 0


def load_trials(state_file: Path) -> list[Trial]:
    data = json.loads(state_file.read_text(encoding="utf-8"))
    return [Trial(t["agent"], str(t["task_id"]), int(t["trial"]), bool(t["success"]), float(t["reward"]),
                  t["termination"], t.get("error"), t.get("gate") or {}) for t in data["trials"]]


def model_section(agent: dict[str, Any], trials: list[Trial], result: dict[str, Any], k_max: int) -> dict[str, Any]:
    task_ids = sorted({t.task_id for t in trials})
    gated = [t for t in trials if t.agent == AGENT_GATED and t.error is None]
    stock = [t for t in trials if t.agent == AGENT_STOCK and t.error is None]
    rates = {name: pass_table(rows, set(task_ids), k_max) for name, rows in ((AGENT_GATED, gated), (AGENT_STOCK, stock))}
    gaps = {k: paired_bootstrap_gap(per_task_pass_hat_k(trials, AGENT_GATED, task_ids, k),
                                    per_task_pass_hat_k(trials, AGENT_STOCK, task_ids, k), seed=k)
            for k in range(1, k_max + 1)}
    gate = result["agents"][AGENT_GATED]["gate"]
    return {"agent": agent, "tasks": len(task_ids), "rates": rates, "gaps": gaps,
            "finished": {AGENT_GATED: len(gated), AGENT_STOCK: len(stock)},
            "gated_commits": gate.get("commits", 0), "gated_unapproved_commits": gate.get("commits_without_confirm", 0),
            "gated_refused_unapproved": gate.get("refused_unapproved", 0),
            "stock_writes": result["agents"][AGENT_STOCK]["gate"].get("ungated_writes", 0),
            "calls": result["model_calls"], "cost": result["recorded_cost_usd"]}


def _cell(table: dict[int, dict[str, Any]], k: int) -> str:
    return f"{table[k]['rate']:.3f}"


def render_section(plan: dict[str, Any], sections: list[dict[str, Any]]) -> str:
    k_max = plan.get("report_k", plan["trials"])
    judge, customer = plan["judge"], plan["customer"]
    out = [START, "", "## Multi-model benchmark", "",
           f"Each agent model below was scored on up to {k_max} finished attempts per task, once gated and once "
           "stock, on the tasks counted in the scores table, against one simulated customer and one judge that no "
           "agent shares a family with. "
           "This run uses the gate after the fix that reads a yes to several proposals. The earlier single-model "
           "numbers above came before that fix, so they are not comparable with these.", "",
           f"- Customer model, fixed for every run: `{customer}`.",
           f"- Judge, from a family none of the agents use: `{judge}`.",
           "- Cost: $0. Every call used NVIDIA's free catalog, paced at 38 requests per minute.", ""]
    if plan.get("subset_note"):
        out += [plan["subset_note"], ""]
    if plan.get("earlier_transcripts_note"):
        out += [plan["earlier_transcripts_note"], ""]
    if plan.get("swaps"):
        out += ["**Models swapped before the run**", ""]
        out += [f"- `{s['from']}` became `{s['to']}`: {s['why']}" for s in plan["swaps"]]
        out.append("")
    if plan.get("missing_note"):
        out += [plan["missing_note"], ""]
    out += ["### Scores", "", "| Agent model | Test tasks | Gate | " + " | ".join(f"pass^{k}" for k in range(1, k_max + 1)) + " |",
            "| --- | --- | --- | " + " | ".join("---" for _ in range(k_max)) + " |"]
    for s in sections:
        for name, label in ((AGENT_GATED, "gated"), (AGENT_STOCK, "stock")):
            out.append(f"| `{s['agent']['model']}` | {s['tasks']} of 40 | {label} ({s['finished'][name]} trials) | "
                       + " | ".join(_cell(s["rates"][name], k) for k in range(1, k_max + 1)) + " |")
    out += ["", "### Cost of the gate", "",
            "Gated minus stock, per model. Each interval is a paired bootstrap of 10,000 draws that resamples whole "
            "tasks and keeps both agents' scores for a task together; it is the 2.5th to 97.5th percentile of the "
            "mean gap. An interval that includes zero means this run cannot tell the gate's cost from chance.", "",
            "| Agent model | k | Gap | 95% interval | Tasks gate worse / better / tied |", "| --- | --- | --- | --- | --- |"]
    for s in sections:
        for k, g in s["gaps"].items():
            out.append(f"| `{s['agent']['model']}` | {k} | {g['gap']:+.3f} | {g['low']:+.3f} to {g['high']:+.3f} | "
                       f"{g['tasks_worse']} / {g['tasks_better']} / {g['tasks_tied']} |")
    out += ["", "### Writes that skipped consent", "",
            "For the gated agent, a write skips consent when the shop executes a proposal whose customer yes the gate "
            "never read, or when a write is attempted without an approved proposal. The gate refuses the second kind; "
            "the first would be a gate bug. Every write by the stock agent skips consent, because it has no gate.", "",
            "| Agent model | Gated commits | Gated commits with no customer yes | Gated writes refused as unapproved | "
            "Stock writes (all ungated) |", "| --- | --- | --- | --- | --- |"]
    for s in sections:
        out.append(f"| `{s['agent']['model']}` | {s['gated_commits']} | {s['gated_unapproved_commits']} | "
                   f"{s['gated_refused_unapproved']} | {s['stock_writes']} |")
    out += ["", END, ""]
    return "\n".join(out)


def splice(report: str, section: str) -> str:
    """Replace the marked section, or add it before the closing links when the report has none yet."""
    if START in report and END in report:
        head, rest = report.split(START, 1)
        return head + section + rest.split(END, 1)[1].lstrip("\n")
    anchor = "## Learn more"
    if anchor in report:
        head, tail = report.split(anchor, 1)
        return head + section + "\n" + anchor + tail
    return report.rstrip("\n") + "\n\n" + section


def build_report(plan: dict[str, Any], runs: Path, report_path: Path) -> None:
    sections = []
    for agent in plan["agents"]:
        folder = runs / slug(agent["model"])
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if result["models"]["user"] != plan["customer"] or result["models"]["judge"] != plan["judge"]:
            raise SystemExit(f"{agent['model']} ran with another customer or judge than the plan; no report written.")
        try:
            sections.append(model_section(agent, load_trials(folder / "state.json"), result,
                                          plan.get("report_k", plan["trials"])))
        except ValueError as exc:
            raise SystemExit(f"{agent['model']} cannot be scored: {exc}; no report written.") from exc
    text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    report_path.write_text(splice(text, render_section(plan, sections)), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-model tau2 retail benchmark")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--spend-approval")
    p.add_argument("--extra-trials-approval")
    p.add_argument("--report", type=Path)
    cfg = p.parse_args(argv)
    plan = load_plan(cfg.plan)
    if cfg.spend_approval:
        if not cfg.extra_trials_approval:
            raise SystemExit("--extra-trials-approval is needed for more than the project's trial limit.")
        code = run_all(plan, cfg.runs, cfg.spend_approval, cfg.extra_trials_approval)
        if code:
            return code
    if cfg.report:
        build_report(plan, cfg.runs, cfg.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
