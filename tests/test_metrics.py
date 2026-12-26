"""EXR-52 slo-metrics: the runbook KPIs are recorded as OpenTelemetry metrics while real proposals move through the store."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.test_transaction_guard import _v1_pairs, _v2_pairs

from exchange_replay.api import create_app
from exchange_replay.domain.db import ExchangeStore, utc_now
from exchange_replay.domain.faults import DemoFaultAdapter
from exchange_replay.domain.models import DecisionKind, DomainGuardError, Role
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, KBD_NO_BACKLIGHT, seed_case0
from exchange_replay.tracing import TraceManager

Samples = dict[tuple[str, tuple[tuple[str, str], ...]], float]


def parse(text: str) -> Samples:
    out: Samples = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, value = line.rsplit(" ", 1)
        name, _, labels = head.partition("{")
        pairs = tuple(sorted(tuple(p.split("=", 1)) for p in labels.rstrip("}").split(",") if p))
        out[(name, tuple((k, v.strip('"')) for k, v in pairs))] = float(value)
    return out


def value(store: ExchangeStore, name: str, **labels: str) -> float:
    key = (name, tuple(sorted(labels.items())))
    return parse(store.metrics.render_prometheus()).get(key, 0.0)


@pytest.fixture()
def store(tmp_path: Path) -> ExchangeStore:
    s = ExchangeStore(tmp_path / "metrics.db")
    seed_case0(s)
    return s


def decide(store: ExchangeStore, prop: dict, role: Role, actor: str, decision: DecisionKind, now) -> None:
    store.record_decision(
        case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"], terms_hash=prop["terms_hash"],
        actor_role=role, actor_id=actor, decision=decision, now=now,
    )


def approve(store: ExchangeStore, prop: dict, now) -> None:
    decide(store, prop, Role.CUSTOMER, CASE0_CUSTOMER_ID, DecisionKind.CUSTOMER_CONFIRM, now)
    decide(store, prop, Role.SUPERVISOR, "sup_01", DecisionKind.SUPERVISOR_APPROVE, now)


def commit(store: ExchangeStore, prop: dict, key: str, now=None):
    return store.commit_exchange(
        case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=prop["version"],
        terms_hash=prop["terms_hash"], actor_role=Role.SYSTEM_COMMIT, idempotency_key=key, now=now,
    )


def test_a_commit_42_seconds_after_approval_is_counted_and_timed(store: ExchangeStore) -> None:
    t0 = utc_now()
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", now=t0)
    approve(store, prop, t0)

    commit(store, prop, "idem_1", now=t0 + timedelta(seconds=42))

    assert value(store, "exchange_replay_proposals_approved_total") == 1
    assert value(store, "exchange_replay_commit_outcomes_total", outcome="committed", reason="") == 1
    assert value(store, "exchange_replay_stale_blocks_total") == 0
    assert value(store, "exchange_replay_approval_to_commit_seconds_count") == 1
    assert value(store, "exchange_replay_approval_to_commit_seconds_sum") == pytest.approx(42.0)
    # 42 s is above the 15 s edge and within the 60 s edge the commit-latency SLO reads.
    assert value(store, "exchange_replay_approval_to_commit_seconds_bucket", le="15.0") == 0
    assert value(store, "exchange_replay_approval_to_commit_seconds_bucket", le="60.0") == 1


def test_a_retry_is_a_replay_and_adds_no_latency_sample(store: ExchangeStore) -> None:
    t0 = utc_now()
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", now=t0)
    approve(store, prop, t0)
    commit(store, prop, "idem_1", now=t0 + timedelta(seconds=5))

    commit(store, prop, "idem_retry", now=t0 + timedelta(seconds=500))

    assert value(store, "exchange_replay_commit_outcomes_total", outcome="replayed", reason="") == 1
    assert value(store, "exchange_replay_approval_to_commit_seconds_count") == 1


def test_stock_drift_after_approval_is_one_stale_block_in_two_approvals(store: ExchangeStore) -> None:
    t0 = utc_now()
    v1 = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", now=t0)
    approve(store, v1, t0)
    DemoFaultAdapter(store).set_variant_availability(
        variant_id=KBD_NO_BACKLIGHT, available=False, actor_role=Role.DEMO_FAULT, case_id=CASE0_ID)

    blocked = commit(store, v1, "idem_v1", now=t0 + timedelta(seconds=10))
    v2 = store.create_proposal(
        case_id=CASE0_ID, item_pairs=_v2_pairs(), reason="V2", expected_active_proposal_id=v1["proposal_id"], now=t0)
    approve(store, v2, t0 + timedelta(seconds=20))
    commit(store, v2, "idem_v2", now=t0 + timedelta(seconds=30))

    assert blocked.committed is False
    assert value(store, "exchange_replay_proposals_approved_total") == 2
    assert value(store, "exchange_replay_stale_blocks_total") == 1
    assert value(store, "exchange_replay_commit_outcomes_total", outcome="blocked", reason="variant_unavailable") == 1
    assert value(store, "exchange_replay_commit_outcomes_total", outcome="committed", reason="") == 1
    assert value(store, "exchange_replay_approval_to_commit_seconds_sum") == pytest.approx(10.0)


def test_a_block_that_is_not_drift_is_an_outcome_but_not_a_stale_block(store: ExchangeStore) -> None:
    t0 = utc_now()
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", now=t0)
    approve(store, prop, t0)

    commit(store, prop, "idem_late", now=t0 + timedelta(seconds=901))

    assert value(store, "exchange_replay_commit_outcomes_total", outcome="blocked", reason="proposal_expired") == 1
    assert value(store, "exchange_replay_stale_blocks_total") == 0


def test_a_refused_writer_is_counted_as_an_error_by_code(store: ExchangeStore) -> None:
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1")

    with pytest.raises(DomainGuardError):
        store.commit_exchange(
            case_id=CASE0_ID, proposal_id=prop["proposal_id"], proposal_version=1, terms_hash=prop["terms_hash"],
            actor_role=Role.CUSTOMER, idempotency_key="idem_x")

    assert value(store, "exchange_replay_commit_outcomes_total", outcome="error", reason="forbidden_writer") == 1


def test_model_steps_record_tokens_and_tool_calls_record_latency(store: ExchangeStore) -> None:
    tracer = TraceManager(store=store)
    with tracer.tracer.start_as_current_span("model.call") as span:
        span.set_attribute("case_id", CASE0_ID)
        span.set_attribute("model.input_tokens", 1800)
        span.set_attribute("model.output_tokens", 90)
    with tracer.tracer.start_as_current_span("mcp.get_order") as span:
        span.set_attribute("case_id", CASE0_ID)
        span.set_attribute("mcp.outcome", "ok")
    with tracer.tracer.start_as_current_span("mcp.get_order") as span:
        span.set_attribute("case_id", CASE0_ID)
        span.set_attribute("mcp.outcome", "order_not_found")
    tracer.flush()

    assert value(store, "exchange_replay_model_step_tokens_sum", direction="input") == 1800
    assert value(store, "exchange_replay_model_step_tokens_sum", direction="output") == 90
    assert value(store, "exchange_replay_model_step_tokens_bucket", direction="input", le="2000.0") == 1
    assert value(store, "exchange_replay_model_step_tokens_bucket", direction="input", le="1000.0") == 0
    assert value(store, "exchange_replay_tool_call_seconds_count", tool="get_order", outcome="ok") == 1
    assert value(store, "exchange_replay_tool_call_seconds_count", tool="get_order", outcome="error") == 1
    tracer.close()


def test_metrics_endpoint_needs_the_supervisor_token_and_serves_recorded_values(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ck.db")
    client = TestClient(app)
    store = app.state.store
    t0 = utc_now()
    prop = store.create_proposal(case_id=CASE0_ID, item_pairs=_v1_pairs(), reason="V1", now=t0)
    approve(store, prop, t0)
    commit(store, prop, "idem_http", now=t0 + timedelta(seconds=7))

    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-Capability-Token": "cap_customer_local"}).status_code == 403
    assert client.get("/metrics", headers={"X-Capability-Token": "cap_agent_local"}).status_code == 403
    by_header = client.get("/metrics", headers={"X-Capability-Token": "cap_supervisor_local"})
    by_bearer = client.get("/metrics", headers={"Authorization": "Bearer cap_supervisor_local"})

    assert by_header.status_code == 200
    assert by_header.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert by_bearer.status_code == 200
    samples = parse(by_header.text)
    assert samples[("exchange_replay_proposals_approved_total", ())] == 1
    assert samples[("exchange_replay_commit_outcomes_total", (("outcome", "committed"), ("reason", "")))] == 1
