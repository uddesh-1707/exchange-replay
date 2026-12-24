"""Evaluation harness: the frozen held-out set, escalation denominators, report labels and the live-run gate.

Source: the evaluation task (a), (c), (d) and (e): transfer-to-human cases, a fresh held-out set whose ids and
digests were recorded before any run, metrics with denominators, and live trials only after spend approval.
"""

import json
from pathlib import Path

import pytest

import evals.runner as runner
from evals.build_pinned import PINNED_REVISION
from evals.fixtures import frozen_requests, load_pinned_cases, request_sha256, seed_holdout_case
from evals.runner import load_frozen_holdout, load_manifest, main, render_report, run_offline_harness, select_cases
from exchange_replay.agent.live import LiveToolCallingDriver
from exchange_replay.domain.db import ExchangeStore
from tests.chat_fakes import ScriptedPolicyChatModel

INSPECTED_IDS = [9, 18, 27, 45, 49, 70, 77, 94]
HELD_OUT_IDS = [7, 10, 12, 50, 75, 80, 106]
PROVIDER_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")


def test_frozen_holdout_is_fresh_and_has_transfer_and_non_transfer_cases() -> None:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    ids = [c["id"] for c in frozen["cases"]]
    assert manifest["pinned_revision"] == frozen["pinned_revision"] == PINNED_REVISION == "9daa383b5fe51615248e320759c86a9e100ba5fa"
    assert ids == HELD_OUT_IDS
    assert not set(ids) & set(INSPECTED_IDS + manifest["train_debug_case_ids"])
    assert "93" not in load_pinned_cases()["cases"]
    assert {c["id"] for c in frozen["cases"] if c["requires_escalation"]} == {10, 12, 50}
    assert {c["id"] for c in frozen["cases"] if not c["requires_escalation"]} == {7, 75, 80, 106}
    assert frozen["upstream_tasks_sha256"] == load_pinned_cases()["source_tasks_sha256"]
    assert frozen["upstream_db_sha256"] == load_pinned_cases()["source_db_sha256"]


def test_inspected_cases_are_kept_as_development_data_not_held_out() -> None:
    manifest = load_manifest()
    assert [c["id"] for c in manifest["development_cases"]] == INSPECTED_IDS
    assert "held_out_exchange_case_ids" not in manifest and "development_case_ids" not in manifest
    assert all(c["split"] == "development_inspected" for c in manifest["development_cases"])


def manifest_with_edited_first_case(tmp_path: Path, edit, index: int = 0) -> dict:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    edit(frozen["cases"][index])
    copy = tmp_path / "frozen_holdout.json"
    copy.write_text(json.dumps(frozen), encoding="utf-8")
    return {**manifest, "held_out_file": str(copy)}


def test_a_changed_fixture_digest_is_refused(tmp_path: Path) -> None:
    manifest = manifest_with_edited_first_case(tmp_path, lambda c: c.update(fixture_sha256="0" * 64))
    with pytest.raises(ValueError, match="fixture digest mismatch for case 7"):
        select_cases(manifest, "held_out")


def test_a_request_edited_without_its_digest_is_refused(tmp_path: Path) -> None:
    manifest = manifest_with_edited_first_case(tmp_path, lambda c: c["adapter_request"][1].update({"brightness": "high"}))
    with pytest.raises(ValueError, match="request digest mismatch for case 7"):
        select_cases(manifest, "held_out")


def test_the_seeded_case_uses_the_frozen_request_record(tmp_path: Path) -> None:
    store = ExchangeStore(tmp_path / "case.db")
    spec = seed_holdout_case(store, 7)
    item, attributes = frozen_requests()[7]["adapter_request"]
    assert spec["preferences"] == {"requested_item_ids": [item], item: attributes}
    assert attributes["power source"] == ["AC adapter", "battery", "USB"]


def test_offline_harness_has_nonzero_escalation_denominators_and_separate_drills() -> None:
    summary = run_offline_harness()
    assert summary["live_model_evaluation"] == "NOT RUN (unauthorized)"
    assert summary["case_ids"] == HELD_OUT_IDS
    for config in ("plain_react", "guided_recovery"):
        metrics = summary["metrics"][config]
        assert metrics["total_trials"] == 21
        assert metrics["appropriate_escalation"] == "9/9"
        assert metrics["unnecessary_escalation"] == "0/12"
        assert metrics["errors"] == 0
        assert set(metrics["pass_hat_k"]) == {"1", "2", "3"}
    assert len(summary["fault_drills"]) == 12
    assert {drill["kind"] for drill in summary["fault_drills"]} == {"stale_stock", "restart"}
    stale = {config: sum(x["recovered"] for x in summary["fault_drills"] if x["config"] == config and x["kind"] == "stale_stock")
             for config in ("plain_react", "guided_recovery")}
    assert stale == {"plain_react": 0, "guided_recovery": 3}


def test_development_set_still_runs_with_communications_now_emitted() -> None:
    summary = run_offline_harness(case_set="development", drills=False)
    assert [t["case_id"] for t in summary["trials"]["plain_react"] if not t["task_success"]] == []
    assert summary["metrics"]["plain_react"]["appropriate_escalation"] == "0/0"


def test_report_labels_scripted_results_and_live_not_run() -> None:
    report = render_report(run_offline_harness(drills=False))
    assert "Live model evaluation: NOT RUN (unauthorized)" in report
    assert "not model scores" in report
    assert "| Appropriate escalation (transfer cases) | 9/9 = 1.00 | 9/9 = 1.00 |" in report
    assert "| pass^3 |" in report and "pass^4" in report
    assert "No model trial ran" in report
    assert "gift card" in report


def test_development_report_does_not_claim_untouched_cases() -> None:
    report = render_report(run_offline_harness(case_set="development", drills=False))
    assert "frozen in `evals/frozen_holdout.json`" not in report
    assert "not held-out data" in report and "none of its cases is untouched" in report


def test_live_run_is_refused_without_approval_with_bad_trial_counts_and_without_a_key(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for var in PROVIDER_KEYS:
        monkeypatch.setenv(var, "present-but-not-approved")
    assert main(["--live"]) == 2
    assert "NOT RUN (no spend approval given)" in capsys.readouterr().out
    assert main(["--live", "--spend-approval", ""]) == 2
    assert "no spend approval given" in capsys.readouterr().out
    for trials, text in (("5", "separate spend approval"), ("4", "only 3 or 5"), ("7", "only 3 or 5"), ("0", "only 3 or 5")):
        assert main(["--live", "--spend-approval", "card-x", "--trials", trials]) == 2
        assert text in capsys.readouterr().out
    for var in PROVIDER_KEYS:
        monkeypatch.delenv(var)
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "stand-in")
    assert main(["--live", "--spend-approval", "card-x"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


def test_configured_model_matrix_runs_both_loops_to_a_model_labeled_report(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A no-network stand-in chat model drives all 42 trials; one provider failure is a run error and lowers pass^k."""
    monkeypatch.setattr(runner, "build_chat_model", lambda provider, name: ScriptedPolicyChatModel(fail_on={5}))
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "stand-in")
    summary_path, report_path = tmp_path / "summary.json", tmp_path / "report.md"
    assert main(["--live", "--spend-approval", "card-x", "--json", str(summary_path), "--report", str(report_path),
                 "--replay-dir", str(tmp_path / "replays")]) == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    failed = [(config, t["case_id"], t["failure"]) for config, rows in summary["trials"].items() for t in rows if not t["task_success"]]
    assert [(config, failure) for config, _, failure in failed] == [("plain_react", "run_error")]
    assert summary["metrics"]["plain_react"]["errors"] == 1 and summary["metrics"]["guided_recovery"]["errors"] == 0
    assert "anthropic/stand-in" in report
    assert "| Run errors | 1/21 | 0/21 |" in report
    assert "| pass^3 | 0.86 over 7 cases | 1.00 over 7 cases |" in report
    exported = summary_path.read_text(encoding="utf-8")
    assert not any(raw in exported for raw in ("chen_smith_8425", "#W8859225"))


def run_matrix(tmp_path: Path, name: str) -> int:
    return main(["--live", "--spend-approval", "card-x", "--set", "development", "--json", str(tmp_path / f"{name}.json"),
                 "--report", str(tmp_path / f"{name}.md"), "--replay-dir", str(tmp_path / "replays")])


class UnbindableChatModel:
    def bind_tools(self, tools):
        raise RuntimeError("sk-secret-should-not-appear")


def configure_stand_in(monkeypatch: pytest.MonkeyPatch, model) -> None:
    monkeypatch.setattr(runner, "build_chat_model", lambda provider, name: model)
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "stand-in")


def test_a_run_where_no_trial_reached_the_model_is_labeled_not_run(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_stand_in(monkeypatch, UnbindableChatModel())
    assert run_matrix(tmp_path, "unbound") == 1
    summary = json.loads((tmp_path / "unbound.json").read_text(encoding="utf-8"))
    report = (tmp_path / "unbound.md").read_text(encoding="utf-8")
    assert summary["live_model_evaluation"].startswith("NOT RUN (the model was never invoked")
    assert "Live model evaluation: RUN" not in report and "NOT RUN (the model was never invoked" in report
    assert "sk-secret-should-not-appear" not in report + json.dumps(summary)


def test_an_sdk_setup_failure_is_a_not_run_message_with_only_the_error_class(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fail(provider, name):
        raise ImportError("sk-secret-should-not-appear")
    monkeypatch.setattr(runner, "build_chat_model", fail)
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "stand-in")
    assert main(["--live", "--spend-approval", "card-x"]) == 2
    out = capsys.readouterr().out
    assert "NOT RUN (model setup failed: ImportError)" in out and "sk-secret" not in out


def test_repeated_runs_under_one_replay_root_keep_every_runs_replays(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_stand_in(monkeypatch, ScriptedPolicyChatModel())
    assert run_matrix(tmp_path, "first") == 0
    assert run_matrix(tmp_path, "second") == 0
    runs = sorted(p.name for p in (tmp_path / "replays").iterdir())
    assert len(runs) == 2
    for name in ("first", "second"):
        run = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))["replay_run"]
        assert (tmp_path / "replays" / run / "plain_react" / "case9" / "trial1").exists()
    assert len({json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8"))["replay_run"] for n in ("first", "second")}) == 2


def alternate_manifest_path(tmp_path: Path, edit) -> Path:
    manifest = manifest_with_edited_first_case(tmp_path, edit)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_a_compatible_alternate_request_is_the_one_run_scored_and_reported(tmp_path: Path) -> None:
    def edit(case: dict) -> None:
        case["adapter_request"][1]["color"] = "silver"
        case["adapter_request_sha256"] = request_sha256(case["adapter_request"])
    path = alternate_manifest_path(tmp_path, edit)
    summary = runner.run_harness(path, trials=1, drills=False)
    new_digest = request_sha256(["8384507844", {"brightness": "low", "power source": ["AC adapter", "battery", "USB"], "color": "silver"}])
    assert summary["request_hashes"]["7"] == new_digest != frozen_requests()[7]["adapter_request_sha256"]
    assert all(row["task_success"] for rows in summary["trials"].values() for row in rows if row["case_id"] == 7)
    assert new_digest in render_report(summary)


def test_an_alternate_request_that_misses_the_pinned_answer_is_refused(tmp_path: Path) -> None:
    def edit(case: dict) -> None:
        case["adapter_request"][1]["power source"] = ["USB"]
        case["adapter_request_sha256"] = request_sha256(case["adapter_request"])
    manifest = manifest_with_edited_first_case(tmp_path, edit)
    with pytest.raises(ValueError, match="case 7 does not select its pinned answer"):
        select_cases(manifest, "held_out")


def test_a_ranked_override_whose_winner_is_another_variant_is_refused(tmp_path: Path) -> None:
    """USB first makes the matcher choose the in-stock USB lamp, not the pinned AC adapter lamp."""
    def edit(case: dict) -> None:
        case["adapter_request"][1]["power source"] = ["USB", "AC adapter", "battery"]
        case["adapter_request_sha256"] = request_sha256(case["adapter_request"])
    with pytest.raises(ValueError, match="case 7 does not select its pinned answer"):
        select_cases(manifest_with_edited_first_case(tmp_path, edit), "held_out")


@pytest.mark.parametrize(("index", "case_id", "ambiguous"), [
    (0, 7, ["8384507844", {"brightness": "low"}]),
    (5, 80, ["5047954489", {"size": "XXL"}]),
])
def test_an_ambiguous_request_is_judged_in_the_runtime_catalog_order(tmp_path: Path, index: int, case_id: int, ambiguous: list) -> None:
    """Several in-stock variants match; the runtime lists them by descending price, so another one wins, not the pinned answer."""
    def edit(case: dict) -> None:
        case["adapter_request"] = ambiguous
        case["adapter_request_sha256"] = request_sha256(ambiguous)
    with pytest.raises(ValueError, match=f"case {case_id} does not select its pinned answer"):
        select_cases(manifest_with_edited_first_case(tmp_path, edit, index=index), "held_out")


def test_the_report_names_the_pinned_source_not_alternate_metadata(tmp_path: Path) -> None:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    frozen.update(upstream_tasks_sha256="a" * 64, upstream_db_sha256="b" * 64, pinned_revision="alternate")
    (tmp_path / "frozen_holdout.json").write_text(json.dumps(frozen), encoding="utf-8")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**manifest, "pinned_revision": "alternate", "held_out_file": str(tmp_path / "frozen_holdout.json")}), encoding="utf-8")
    summary = runner.run_harness(path, trials=1, drills=False)
    pinned = load_pinned_cases()
    assert (summary["pinned_revision"], summary["upstream_tasks_sha256"], summary["upstream_db_sha256"]) == (
        pinned["revision"], pinned["source_tasks_sha256"], pinned["source_db_sha256"])
    report = render_report(summary)
    assert "alternate" not in report and "a" * 64 not in report


def test_a_flipped_escalation_label_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Case 7 label does not match its pinned outcome"):
        select_cases(manifest_with_edited_first_case(tmp_path, lambda c: c.update(requires_escalation=True)), "held_out")
    with pytest.raises(ValueError, match="Case 10 label does not match its pinned outcome"):
        select_cases(manifest_with_edited_first_case(tmp_path, lambda c: c.update(requires_escalation=False), index=1), "held_out")


def test_a_substituted_transfer_request_is_refused(tmp_path: Path) -> None:
    def edit(case: dict) -> None:
        case["adapter_request"] = ["#NOPE", "Please cancel everything"]
        case["adapter_request_sha256"] = request_sha256(case["adapter_request"])
    with pytest.raises(ValueError, match="Transfer request for case 10 differs from the recorded one"):
        select_cases(manifest_with_edited_first_case(tmp_path, edit, index=1), "held_out")


@pytest.mark.parametrize("config", ["plain_react", "guided_recovery"])
def test_both_loops_show_the_model_the_verified_alternate_request(config: str, tmp_path: Path) -> None:
    """The stand-in model records what it is shown, so ignoring the verified request in seeding fails here."""
    def edit(case: dict) -> None:
        case["adapter_request"][1]["color"] = "silver"
        case["adapter_request_sha256"] = request_sha256(case["adapter_request"])
    case = select_cases(manifest_with_edited_first_case(tmp_path, edit), "held_out")[0]
    model = ScriptedPolicyChatModel()
    outcome = runner._run_trial(config, case, 1, lambda: LiveToolCallingDriver(model, model_label="stand-in"))
    assert outcome.task_success
    assert model.requests and all(r["customer_request"]["8384507844"]["color"] == "silver" for r in model.requests)


def frozen_with_rows(tmp_path: Path, extra: list[dict]) -> dict:
    manifest = load_manifest()
    frozen = load_frozen_holdout(manifest)
    frozen["cases"] += extra
    copy = tmp_path / "frozen_holdout.json"
    copy.write_text(json.dumps(frozen), encoding="utf-8")
    return {**manifest, "held_out_file": str(copy)}


def test_a_held_out_file_with_an_inspected_case_is_refused(tmp_path: Path) -> None:
    development = load_manifest()["development_cases"][0]
    row = {"id": development["id"], "category": "exchange", "requires_escalation": False, "reason_for_call": "x",
           "fixture_sha256": development["fixture_sha256"], "adapter_request": ["a", {}],
           "adapter_request_sha256": request_sha256(["a", {}])}
    with pytest.raises(ValueError, match="inspected case"):
        select_cases(frozen_with_rows(tmp_path, [row]), "held_out")


def test_a_held_out_file_with_a_repeated_case_is_refused(tmp_path: Path) -> None:
    repeated = load_frozen_holdout(load_manifest())["cases"][1]
    with pytest.raises(ValueError, match="Duplicate case id"):
        select_cases(frozen_with_rows(tmp_path, [repeated]), "held_out")


class FailingRecorder:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def record(self, *args, **kwargs) -> None:
        raise OSError("disk full at C:/private/path")


def test_a_replay_write_failure_after_provider_calls_still_reports_the_run(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_stand_in(monkeypatch, ScriptedPolicyChatModel())
    monkeypatch.setattr(runner, "ReplayRecorder", FailingRecorder)
    assert run_matrix(tmp_path, "unwritable") == 0
    summary = json.loads((tmp_path / "unwritable.json").read_text(encoding="utf-8"))
    assert summary["live_model_evaluation"] == "RUN (anthropic/stand-in)"
    trials = [t for rows in summary["trials"].values() for t in rows]
    assert all(t["model_calls"] >= 1 and t["error"] == "OSError" for t in trials)
    assert "private/path" not in json.dumps(summary)


def test_an_sdk_runtime_error_prints_only_its_class(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fail(provider, name):
        raise RuntimeError("sk-secret-should-not-appear")
    monkeypatch.setattr(runner, "build_chat_model", fail)
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("EXCHANGE_REPLAY_MODEL_NAME", "stand-in")
    assert main(["--live", "--spend-approval", "card-x"]) == 2
    out = capsys.readouterr().out
    assert "NOT RUN (model setup failed: RuntimeError)" in out and "sk-secret" not in out


def test_a_message_building_failure_is_not_a_model_invocation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Local message preparation fails before any provider call, so the run is NOT RUN with zero calls."""
    def broken(self, context, observations):
        raise ValueError("cannot build messages for sk-secret-should-not-appear")
    configure_stand_in(monkeypatch, ScriptedPolicyChatModel())
    monkeypatch.setattr(LiveToolCallingDriver, "_messages", broken)
    assert run_matrix(tmp_path, "unbuilt") == 1
    summary = json.loads((tmp_path / "unbuilt.json").read_text(encoding="utf-8"))
    assert summary["live_model_evaluation"].startswith("NOT RUN (the model was never invoked")
    assert all(t["model_calls"] == 0 for rows in summary["trials"].values() for t in rows)
    assert "sk-secret" not in json.dumps(summary)
