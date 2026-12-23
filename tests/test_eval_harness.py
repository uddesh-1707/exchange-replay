"""Tests for the custom 8x3 evaluation harness and unrun live-eval labeling."""

from __future__ import annotations

from evals.runner import load_manifest, run_offline_harness


def test_manifest_pins_eight_held_out_cases_and_revision() -> None:
    manifest = load_manifest()
    assert manifest["pinned_revision"] == "9daa383b5fe51615248e320759c86a9e100ba5fa"
    assert manifest["held_out_exchange_case_ids"] == [9, 18, 27, 45, 49, 70, 77, 94]
    assert manifest["trials_per_case_per_config"] == 3


def test_offline_harness_runs_8x3_matrix_and_labels_live_not_run() -> None:
    summary = run_offline_harness()
    assert summary["live_model_evaluation"] == "NOT RUN (unauthorized)"
    assert len(summary["fixture_hashes"]) == 8
    plain = summary["metrics"]["plain_react"]
    guided = summary["metrics"]["guided_recovery"]
    assert plain["total_trials"] == 24
    assert guided["total_trials"] == 24
    assert len(summary["trials"]["plain_react"]) == 24
    assert len(summary["trials"]["guided_recovery"]) == 24
    assert guided["pass_cubed"] == "8/8"
    assert plain["pass_cubed"] == "6/8"
    assert guided["paired_stale_recoveries"] == "6/6"
    assert plain["paired_stale_recoveries"] == "0/6"
    assert guided["paired_restart_recoveries"] == "3/3"
    assert guided["errors"] == 0
    assert plain["errors"] == 0
