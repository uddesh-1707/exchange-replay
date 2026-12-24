"""No-key reference replay through the gate, graded by tau2's own database check.

Intent source: the ask that a no-key reference replay passes tau2's database check on all 40 test tasks and all 114
retail tasks, with each write going through the gate.
"""

from __future__ import annotations

import pytest

pytest.importorskip("tau2")

# Replaying all 114 tasks takes about a minute, which would keep the default gate over five minutes; run it with
# pytest -m full_split when the replay, the gate or the pinned data change.
pytestmark = pytest.mark.full_split

from tau2.domains.retail.environment import get_tasks  # noqa: E402

from exchange_replay.tau2_gate.replay import replay_task  # noqa: E402
from tests import tau2_helpers  # noqa: E402,F401  (silences tau2's debug log)

# Reference writes that tau2's own tool rejects, so tau2's checker skips them too; the gate must not run them.
TAU2_REJECTED_REFERENCE_WRITES = {"64": ["exchange_delivered_order_items #W7464385"],
                                  "105": ["exchange_delivered_order_items #W4316152"]}


@pytest.fixture(scope="module")
def all_results():
    # One pass over all 114 tasks serves both checks; the test split is a subset of it.
    return {str(t.id): replay_task(t) for t in get_tasks(None)}


def test_test_split_passes_tau2_database_check_with_every_write_through_the_gate(all_results):
    results = [all_results[str(t.id)] for t in get_tasks("test")]
    assert len(results) == 40
    assert [r.task_id for r in results if r.reward != 1.0 or r.db_match is not True] == []
    assert sum(r.writes for r in results) == 56
    for r in results:
        assert r.commits + r.invalid == r.writes
        assert r.invalid_actions == TAU2_REJECTED_REFERENCE_WRITES.get(r.task_id, [])
        assert r.blocks == 0


def test_all_retail_tasks_pass_tau2_database_check_with_every_write_through_the_gate(all_results):
    results = list(all_results.values())
    assert len(results) == 114
    assert [r.task_id for r in results if r.reward != 1.0 or r.db_match is not True] == []
    assert sum(r.writes for r in results) == 176
    for r in results:
        # Every reference write is either committed through the gate or is one tau2's own tool rejects; none is blocked.
        rejected = TAU2_REJECTED_REFERENCE_WRITES.get(r.task_id, [])
        assert r.invalid_actions == rejected
        assert r.commits == r.writes - len(rejected)
        assert r.blocks == 0
    assert sum(r.commits for r in results) == 174
