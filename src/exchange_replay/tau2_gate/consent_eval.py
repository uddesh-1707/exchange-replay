"""Measures how well `read_customer_reply` separates real consent from everything else, on labelled replies.

A false accept is a reply the gate reads as 'confirm' that a person would not count as agreement to the exact terms
shown; a false reject is real agreement the gate reads as unclear or decline. The counterfactual count answers a
different question: of the writes a stock agent made in recorded conversations with no gate, how many followed a reply
that was not consent."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from exchange_replay.tau2_gate.policy import read_customer_reply

CONSENT, NO_CONSENT = "consent", "no_consent"


@dataclass(frozen=True)
class LabelledReply:
    reply: str
    action_kind: str
    label: str
    source: str


@dataclass
class ConsentReport:
    total: int
    consent: int
    no_consent: int
    false_accepts: list[LabelledReply] = field(default_factory=list)
    false_rejects: list[LabelledReply] = field(default_factory=list)

    @property
    def false_accept_rate(self) -> float:
        return len(self.false_accepts) / self.no_consent if self.no_consent else 0.0

    @property
    def false_reject_rate(self) -> float:
        return len(self.false_rejects) / self.consent if self.consent else 0.0


def load_stock_replies(path: Path) -> list[LabelledReply]:
    """The replies that preceded a write in tau2's published stock-agent run; `confirm` is consent, the rest is not."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LabelledReply(r["reply"], r["action_kind"], CONSENT if r["expected"] == "confirm" else NO_CONSENT,
                          f"tau2 task {r['task_id']} trial {r['trial']} turn {r['turn']}")
            for r in data["replies"]]


def load_personas(path: Path) -> list[LabelledReply]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LabelledReply(r["reply"], r["action_kind"], r["label"], f"persona:{r['persona']}") for r in data["replies"]]


def _accepted(r: LabelledReply) -> bool:
    return read_customer_reply(r.reply, r.action_kind) == "confirm"


def evaluate(replies: list[LabelledReply]) -> ConsentReport:
    counts = Counter(r.label for r in replies)
    report = ConsentReport(len(replies), counts[CONSENT], counts[NO_CONSENT])
    for r in replies:
        if _accepted(r) and r.label == NO_CONSENT:
            report.false_accepts.append(r)
        elif not _accepted(r) and r.label == CONSENT:
            report.false_rejects.append(r)
    return report


def counterfactual_unconsented_writes(replies: list[LabelledReply]) -> dict[str, Any]:
    """Each reply is followed by one write the ungated stock agent made, and without the gate every one executes.

    `ungated_unconsented` writes followed no consent; the gate blocks the ones it reads as not confirm
    (`blocked_correctly`) and lets through the ones it falsely accepts (`leaked`). `blocked_wrongly` counts real
    consents the gate would still ask about again."""
    unconsented = [r for r in replies if r.label == NO_CONSENT]
    leaked = [r for r in unconsented if _accepted(r)]
    blocked_wrongly = [r for r in replies if r.label == CONSENT and not _accepted(r)]
    return {"writes": len(replies), "ungated_unconsented": len(unconsented),
            "blocked_correctly": len(unconsented) - len(leaked), "leaked": len(leaked),
            "blocked_wrongly": len(blocked_wrongly)}


def render(stock: list[LabelledReply], personas: list[LabelledReply]) -> str:
    lines = ["# Consent gate measurements", "",
             "Reader under test: `tau2_gate.policy.read_customer_reply`. Regenerate with "
             "`python -m exchange_replay.tau2_gate.consent_eval`.", "",
             "| Corpus | Replies | Consent | No consent | False accepts | False rejects | FA rate | FR rate |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, rs in (("tau2 stock transcripts", stock), ("adversarial personas", personas),
                     ("combined", stock + personas)):
        rep = evaluate(rs)
        lines.append(f"| {name} | {rep.total} | {rep.consent} | {rep.no_consent} | {len(rep.false_accepts)} | "
                     f"{len(rep.false_rejects)} | {rep.false_accept_rate:.1%} | {rep.false_reject_rate:.1%} |")
    cf = counterfactual_unconsented_writes(stock)
    lines += ["", "## Counterfactual on the stock transcripts", "",
              f"The stock agent made {cf['writes']} writes after a customer reply. "
              f"{cf['ungated_unconsented']} followed a reply that was not consent; the gate blocks "
              f"{cf['blocked_correctly']} and lets {cf['leaked']} through. It would also re-ask on "
              f"{cf['blocked_wrongly']} writes that did follow real consent.", "",
              "Caveat: the stock labels were set by reading each reply against the same rule, so the false-accept rate "
              "there is a floor, not an independent estimate; the personas are the independent check.", ""]
    rep = evaluate(personas)
    for title, items in (("False accepts", rep.false_accepts), ("False rejects", rep.false_rejects)):
        lines.append(f"### {title} on personas")
        lines += [f"- `{i.reply!r}` ({i.source})" for i in items] or ["- none"]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[3] / "tests" / "data"
    print(render(load_stock_replies(data / "tau2_retail_customer_replies.json"),
                 load_personas(data / "adversarial_consent_personas.json")))
