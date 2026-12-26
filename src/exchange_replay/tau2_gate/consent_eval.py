"""Measures how well each consent reader separates real consent from everything else, on labelled replies.

A false accept is a reply a reader accepts that a person would not count as agreement to the exact terms shown; a false
reject is real agreement it does not accept. The readers are the live regex `read_customer_reply`, a fixed-prompt model
classifier and a structured confirm-by-terms_hash step. The counterfactual count answers a different question: of the
writes a stock agent made in recorded conversations with no gate, how many followed a reply that was not consent."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from exchange_replay.tau2_gate.consent_classifier import (
    UNPARSEABLE,
    confirm_by_terms_hash,
    load_predictions,
    prediction_key,
)
from exchange_replay.tau2_gate.policy import read_customer_reply

CONSENT, NO_CONSENT = "consent", "no_consent"
ROOT = Path(__file__).resolve().parents[3]
STOCK_PATH = ROOT / "tests" / "data" / "tau2_retail_customer_replies.json"
PERSONAS_PATH = ROOT / "tests" / "data" / "adversarial_consent_personas.json"
HARD_PATH = ROOT / "evals" / "consent_corpus" / "hard_cases.json"
PREDICTIONS_PATH = ROOT / "evals" / "consent_corpus" / "nvidia_predictions.json"
# A terms hash no corpus reply contains: free text carries none, which is what the text-channel row measures.
SHOWN_TERMS_HASH = "0" * 64


@dataclass(frozen=True)
class LabelledReply:
    reply: str
    action_kind: str
    label: str
    source: str
    category: str = ""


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

    @property
    def false_accept_interval(self) -> tuple[float, float]:
        return wilson_interval(len(self.false_accepts), self.no_consent)

    @property
    def false_reject_interval(self) -> tuple[float, float]:
        return wilson_interval(len(self.false_rejects), self.consent)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, 95 percent by default; it stays inside 0..1 and is not zero-width at 0 errors."""
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_stock_replies(path: Path) -> list[LabelledReply]:
    """The replies that preceded a write in tau2's published stock-agent run; `confirm` is consent, the rest is not."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LabelledReply(r["reply"], r["action_kind"], CONSENT if r["expected"] == "confirm" else NO_CONSENT,
                          f"tau2 task {r['task_id']} trial {r['trial']} turn {r['turn']}")
            for r in data["replies"]]


def load_personas(path: Path) -> list[LabelledReply]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LabelledReply(r["reply"], r["action_kind"], r["label"], f"persona:{r['persona']}") for r in data["replies"]]


def load_hard_cases(path: Path) -> list[LabelledReply]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LabelledReply(r["reply"], r["action_kind"], r["label"], f"hard case {r['rule']}", r["category"])
            for r in data["replies"]]


def all_corpora() -> dict[str, list[LabelledReply]]:
    return {"tau2 stock transcripts": load_stock_replies(STOCK_PATH),
            "adversarial personas": load_personas(PERSONAS_PATH), "hard cases": load_hard_cases(HARD_PATH)}


Reader = Callable[[LabelledReply], bool]


def _accepted(r: LabelledReply) -> bool:
    return read_customer_reply(r.reply, r.action_kind) == "confirm"


def classifier_reader(predictions: dict[str, str]) -> Reader:
    """Accepts only a saved verdict of `consent`; a reply with no saved verdict raises rather than guessing."""
    return lambda r: predictions[prediction_key(r.reply, r.action_kind)] == CONSENT


def terms_hash_reader(r: LabelledReply) -> bool:
    """The structured step on a text channel: the reply itself must be the confirm command with the shown hash."""
    return confirm_by_terms_hash(r.reply, SHOWN_TERMS_HASH)


def evaluate(replies: list[LabelledReply], accepts: Reader = _accepted) -> ConsentReport:
    counts = Counter(r.label for r in replies)
    report = ConsentReport(len(replies), counts[CONSENT], counts[NO_CONSENT])
    for r in replies:
        accepted = accepts(r)
        if accepted and r.label == NO_CONSENT:
            report.false_accepts.append(r)
        elif not accepted and r.label == CONSENT:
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


def replacement_condition_met(regex: ConsentReport, classifier: ConsentReport) -> bool:
    """The plan's rule: the classifier may replace the reader only if its false-accept rate is no higher than the regex's."""
    return classifier.false_accept_rate <= regex.false_accept_rate


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _row(name: str, rep: ConsentReport) -> str:
    fa, fr = rep.false_accept_interval, rep.false_reject_interval
    return (f"| {name} | {rep.total} | {rep.consent} | {rep.no_consent} | {len(rep.false_accepts)} | "
            f"{_pct(rep.false_accept_rate)} ({_pct(fa[0])} to {_pct(fa[1])}) | {len(rep.false_rejects)} | "
            f"{_pct(rep.false_reject_rate)} ({_pct(fr[0])} to {_pct(fr[1])}) |")


_HEADER = ["| Corpus | Replies | Consent | No consent | False accepts | FA rate (95% CI) | False rejects | FR rate (95% CI) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]


def render(corpora: dict[str, list[LabelledReply]], predictions: dict[str, str]) -> str:
    combined = [r for rs in corpora.values() for r in rs]
    classifier = classifier_reader(predictions)
    readers: dict[str, Reader] = {"Regex reader (`read_customer_reply`, live)": _accepted,
                                  "NVIDIA classifier (fixed prompt)": classifier,
                                  "Confirm by terms_hash (text channel)": terms_hash_reader}
    lines = ["# Consent gate measurements", "",
             "Readers under test: the live regex `tau2_gate.policy.read_customer_reply`, a fixed-prompt classifier on the "
             "free NVIDIA-hosted model, and a structured confirm-by-terms_hash step. Regenerate with "
             "`python -m exchange_replay.tau2_gate.consent_eval`; new classifier verdicts come from "
             "`python -m exchange_replay.tau2_gate.consent_classifier`. Labelling rules: "
             "`evals/consent_corpus/LABELLING_RULES.md`. Intervals are Wilson 95 percent; FA is the share of "
             "no-consent replies accepted, FR the share of consent replies rejected.", ""]
    combined_reports: list[ConsentReport] = []
    for name, accepts in readers.items():
        lines += [f"## {name}", "", *_HEADER]
        for cname, rs in [*corpora.items(), ("combined", combined)]:
            rep = evaluate(rs, accepts)
            lines.append(_row(cname, rep))
        combined_reports.append(evaluate(combined, accepts))
        lines.append("")
    regex_rep, model_rep, hash_rep = combined_reports
    unparseable = sum(1 for r in combined if predictions[prediction_key(r.reply, r.action_kind)] == UNPARSEABLE)
    lines += ["## Reading the numbers", "",
              f"The classifier gave {unparseable} answers that were not exactly `consent` or `no_consent`; each counts as "
              "no consent. The classifier is told which action was proposed, as the gate knows it; neither reader is "
              "shown the proposal's full terms. Labels follow the written rules, not either reader.", "",
              "The terms_hash row is the step on a text channel, where the reply itself has to be `confirm <terms_hash>`: "
              "it can never accept free text, so its false-accept rate is zero and its false-reject rate is total. In a "
              "channel with a confirm control, the control sends the hash and the rates depend on how people click, which "
              "this text corpus cannot measure. What the step does guarantee, and a test shows, is that a confirm carrying "
              "a different proposal's hash is rejected.", "",
              "## By category on the hard cases", "",
              "| Category | Replies | Regex errors | Classifier errors |", "| --- | --- | --- | --- |"]
    hard = corpora["hard cases"]
    for cat in sorted({r.category for r in hard}):
        rs = [r for r in hard if r.category == cat]
        errs = [sum(1 for r in rs if accepts(r) != (r.label == CONSENT)) for accepts in (_accepted, classifier)]
        lines.append(f"| {cat} | {len(rs)} | {errs[0]} | {errs[1]} |")
    cf = counterfactual_unconsented_writes(corpora["tau2 stock transcripts"])
    met = replacement_condition_met(regex_rep, model_rep)
    lines += ["", "## Counterfactual on the stock transcripts (regex)", "",
              f"The stock agent made {cf['writes']} writes after a customer reply. "
              f"{cf['ungated_unconsented']} followed a reply that was not consent; the gate blocks "
              f"{cf['blocked_correctly']} and lets {cf['leaked']} through. It would also re-ask on "
              f"{cf['blocked_wrongly']} writes that did follow real consent.", "",
              "Caveat: the stock labels were set by reading each reply against the same rule the regex implements, so the "
              "regex's rates there are a floor, not an independent estimate; the personas and hard cases are the "
              "independent check.", "", "## Decision", "",
              "The plan's consent-use answer is to measure the classifier beside the regex and keep the regex as the live "
              "reader. The classifier may replace the reader only if its false-accept rate on the corpus is no higher "
              f"than the regex's. On the combined corpus it is {_pct(model_rep.false_accept_rate)} against the regex's "
              f"{_pct(regex_rep.false_accept_rate)}, so the condition is {'met' if met else 'missed'}. "
              f"The classifier's false-reject rate is {_pct(model_rep.false_reject_rate)} against the regex's "
              f"{_pct(regex_rep.false_reject_rate)}. The terms_hash step has {_pct(hash_rep.false_accept_rate)} and "
              f"{_pct(hash_rep.false_reject_rate)} on a text channel. The live reader is unchanged.", ""]
    for name, accepts in list(readers.items())[:2]:
        rep = evaluate(combined, accepts)
        for title, items in (("false accepts", rep.false_accepts), ("false rejects", rep.false_rejects)):
            lines.append(f"### {name.split(' (')[0]}: {title} on the combined corpus ({len(items)})")
            shown = items[:25]
            lines += [f"- `{i.reply!r}` ({i.source})" for i in shown] or ["- none"]
            if len(items) > len(shown):
                lines.append(f"- and {len(items) - len(shown)} more")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(all_corpora(), load_predictions(PREDICTIONS_PATH)))
