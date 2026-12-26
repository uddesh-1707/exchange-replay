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
