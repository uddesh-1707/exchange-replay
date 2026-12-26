"""Shared test environment: the capability tokens and demo routes an app no longer assumes."""

from __future__ import annotations

import pytest

TEST_TOKENS = {
    "EXCHANGE_REPLAY_CUSTOMER_TOKEN": "cap_customer_local",
    "EXCHANGE_REPLAY_SUPERVISOR_TOKEN": "cap_supervisor_local",
    "EXCHANGE_REPLAY_FAULT_TOKEN": "cap_demo_fault_local",
    "EXCHANGE_REPLAY_AGENT_TOKEN": "cap_agent_local",
}


@pytest.fixture(autouse=True)
def capability_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in TEST_TOKENS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("EXCHANGE_REPLAY_DEMO_ROUTES", "1")


def _register_hypothesis_profiles() -> None:
    """``fast`` runs inside every change's gate and is deterministic; ``deep`` runs nightly and explores new seeds."""
    import os

    from hypothesis import HealthCheck, settings

    common = {"deadline": None, "suppress_health_check": [HealthCheck.too_slow]}
    settings.register_profile("fast", max_examples=40, stateful_step_count=25, derandomize=True, **common)
    settings.register_profile("deep", max_examples=int(os.environ.get("HYPOTHESIS_MAX_EXAMPLES", "600")), stateful_step_count=60, **common)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "fast"))


_register_hypothesis_profiles()
