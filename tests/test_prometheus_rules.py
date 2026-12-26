"""EXR-52 slo-metrics: the shipped alert rules parse and fire on the series promtool replays for them."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

RULES = Path(__file__).resolve().parents[1] / "ops" / "prometheus"
PROMTOOL = os.environ.get("PROMTOOL") or shutil.which("promtool")

pytestmark = pytest.mark.skipif(PROMTOOL is None, reason="promtool is not installed; the alerts job in CI runs it")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    assert PROMTOOL is not None
    return subprocess.run([PROMTOOL, *args], cwd=RULES, capture_output=True, text=True, timeout=120)


def test_alert_rules_pass_promtool_check() -> None:
    result = run("check", "rules", "alerts.yml")

    assert result.returncode == 0, result.stdout + result.stderr


def test_alert_rules_fire_and_stay_quiet_as_the_unit_tests_expect() -> None:
    result = run("test", "rules", "alerts_test.yml")

    assert result.returncode == 0, result.stdout + result.stderr
