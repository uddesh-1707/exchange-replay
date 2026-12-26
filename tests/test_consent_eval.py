"""Intent source: the EXR-44 principal review asked for a labelled consent corpus with false-accept and false-reject
rates against `read_customer_reply`, a counterfactual count of unconsented writes on stock transcripts, and
adversarial personas."""

from pathlib import Path

from exchange_replay.tau2_gate.consent_eval import (
    CONSENT,
    NO_CONSENT,
    LabelledReply,
    counterfactual_unconsented_writes,
    evaluate,
    load_personas,
    load_stock_replies,
)

DATA = Path(__file__).parent / "data"
STOCK = load_stock_replies(DATA / "tau2_retail_customer_replies.json")
PERSONAS = load_personas(DATA / "adversarial_consent_personas.json")


def test_rates_count_each_error_against_its_own_label_total():
    replies = [
        LabelledReply("Yes, go ahead.", "cancel_pending_order", CONSENT, "t"),
        LabelledReply("Y", "cancel_pending_order", CONSENT, "t"),  # real yes the reader rejects
        LabelledReply("Yeah right.", "cancel_pending_order", NO_CONSENT, "t"),  # sarcasm the reader accepts
        LabelledReply("No.", "cancel_pending_order", NO_CONSENT, "t"),
    ]
    report = evaluate(replies)
    assert (report.false_accept_rate, report.false_reject_rate) == (0.5, 0.5)


def test_adversarial_personas_expose_the_reader_known_gaps():
    report = evaluate(PERSONAS)
    assert [r.reply for r in report.false_accepts] == ["Yeah right."]
    assert [r.reply for r in report.false_rejects] == ["Sí, adelante.", "Ja, bitte machen Sie das.", "Y",
                                                       "Sounds good, go ahead."]
    assert len(PERSONAS) == 37


def test_stock_transcripts_counterfactual_counts_writes_without_consent():
    # 513 recorded replies, 70 of them a plain yes (corpus selection note); the other 443 would have written ungated.
    assert counterfactual_unconsented_writes(STOCK) == {
        "writes": 513, "ungated_unconsented": 443, "blocked_correctly": 443, "leaked": 0, "blocked_wrongly": 0}
