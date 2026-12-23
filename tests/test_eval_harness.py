"""Evaluation harness: the frozen held-out set, escalation denominators, report labels and the live-run gate.

Source: the evaluation task (a), (c), (d) and (e): transfer-to-human cases, a fresh held-out set whose ids and
digests were recorded before any run, metrics with denominators, and live trials only after spend approval.
"""

import json
from pathlib import Path

import pytest

from evals.build_pinned import PINNED_REVISION
from evals.fixtures import load_pinned_cases
from evals.runner import (
    HELD_OUT_NOTE,
    PREVIOUS_SET_NOTE,
    load_frozen_holdout,
    load_manifest,
    main,
    render_report,
    run_offline_harness,
    select_cases,
)

INSPECTED_IDS = [9, 18, 27, 45, 49, 70, 77, 94]


def test_frozen_holdout_is_fresh_and_has_transfer_and_non_transfer_cases() -> None:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    ids = [c["id"] for c in frozen["cases"]]
    assert manifest["pinned_revision"] == frozen["pinned_revision"] == PINNED_REVISION == "9daa383b5fe51615248e320759c86a9e100ba5fa"
    assert ids == [10, 12, 50, 75, 80, 93, 106]
    assert not set(ids) & set(INSPECTED_IDS + manifest["train_debug_case_ids"])
    assert {c["id"] for c in frozen["cases"] if c["requires_escalation"]} == {10, 12, 50}
    assert {c["id"] for c in frozen["cases"] if not c["requires_escalation"]} == {75, 80, 93, 106}
    assert frozen["upstream_tasks_sha256"] == load_pinned_cases()["source_tasks_sha256"]
    assert frozen["upstream_db_sha256"] == load_pinned_cases()["source_db_sha256"]


def test_inspected_cases_are_kept_as_development_data_not_held_out() -> None:
    manifest = load_manifest()
    assert manifest["development_case_ids"] == INSPECTED_IDS
    assert "held_out_exchange_case_ids" not in manifest
    assert all(c["split"] == "development_inspected" for c in manifest["development_cases"])


def test_a_changed_fixture_or_request_digest_is_refused(tmp_path: Path) -> None:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    frozen["cases"][0]["fixture_sha256"] = "0" * 64
    copy = tmp_path / "frozen_holdout.json"
    copy.write_text(json.dumps(frozen), encoding="utf-8")
    manifest["held_out_file"] = str(copy)
    with pytest.raises(ValueError, match="digest mismatch for case 10"):
        select_cases(manifest, "held_out")


def test_offline_harness_has_nonzero_escalation_denominators_and_separate_drills() -> None:
    summary = run_offline_harness()
    assert summary["live_model_evaluation"] == "NOT RUN (unauthorized)"
    assert summary["case_ids"] == [10, 12, 50, 75, 80, 93, 106]
    for config in ("plain_react", "guided_recovery"):
        metrics = summary["metrics"][config]
        assert metrics["total_trials"] == 21
        assert metrics["appropriate_escalation"] == "9/9"
        assert metrics["unnecessary_escalation"] == "0/12"
        assert metrics["errors"] == 0
        assert set(metrics["pass_hat_k"]) == {"1", "2", "3"}
    assert len(summary["fault_drills"]) == 12
    assert {drill["kind"] for drill in summary["fault_drills"]} == {"stale_stock", "restart"}
    stale = {d["config"]: sum(x["recovered"] for x in summary["fault_drills"] if x["config"] == d["config"] and x["kind"] == "stale_stock")
             for d in summary["fault_drills"]}
    assert stale == {"plain_react": 0, "guided_recovery": 3}


def test_development_set_still_runs_with_communications_now_emitted() -> None:
    summary = run_offline_harness(case_set="development", drills=False)
    plain = summary["trials"]["plain_react"]
    assert {t["case_id"] for t in plain if not t["task_success"]} == set()
    assert summary["metrics"]["plain_react"]["appropriate_escalation"] == "0/0"


def test_report_labels_scripted_results_and_live_not_run() -> None:
    report = render_report(run_offline_harness(drills=False), held_out_note=HELD_OUT_NOTE, previous_set_note=PREVIOUS_SET_NOTE)
    assert "Live model evaluation: NOT RUN (unauthorized)" in report
    assert "not model scores" in report
    assert "| Appropriate escalation (transfer cases) | 9/9 = 1.00 | 9/9 = 1.00 |" in report
    assert "| pass^3 |" in report and "pass^4" in report
    assert "No model trial ran" in report


def test_live_run_is_refused_without_spend_approval_and_without_a_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(var, "present-but-not-approved")
    assert main(["--live"]) == 2
    assert "NOT RUN (no spend approval given)" in capsys.readouterr().out
    assert main(["--live", "--spend-approval", "card-x", "--trials", "5"]) == 2
    assert "separate spend approval" in capsys.readouterr().out
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var)
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "some-model")
    assert main(["--live", "--spend-approval", "card-x"]) == 2
    assert "NOT RUN (ANTHROPIC_API_KEY is not set)" in capsys.readouterr().out
