"""One live run on training case 0; needs a provider key in the environment and spends model tokens.

Usage: EXCHANGE_REPLAY_MODEL_PROVIDER=<provider> EXCHANGE_REPLAY_MODEL_NAME=<model> python -m evals.live_smoke
Prints the outcome and the redacted replay file path; never prints the key.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from exchange_replay.agent.graph import ExchangeWorkflowRunner
from exchange_replay.agent.live import driver_from_env
from exchange_replay.domain.db import ExchangeStore
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, CASE0_PREFERENCES, seed_case0


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="exr-live-"))
    env = {**os.environ, "EXCHANGE_REPLAY_DRIVER": "live"}
    env.setdefault("EXCHANGE_REPLAY_REPLAY_DIR", str(work / "replays"))
    try:
        driver = driver_from_env(env, data_dir=work)
    except RuntimeError as exc:
        print(f"Live smoke: {exc}")
        return 2
    store = ExchangeStore(work / "exchange.db")
    seed_case0(store)
    runner = ExchangeWorkflowRunner(store, str(work / "ckpt.db"), driver=driver)
    out = runner.start_case(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    runner.close()
    bundle = store.get_case_bundle(CASE0_ID)
    spans = [s for s in store.get_trace_spans(CASE0_ID) if s["name"] == "model.call"]
    print(f"model calls: {len(spans)}; read calls: {out.get('step_count')}")
    print(f"case status: {bundle['case']['status']}; handoff reason: {bundle['case'].get('handoff_reason')}")
    print(f"proposals: {len(bundle['proposals'])}; order status: {bundle['order']['status']}")
    print(f"replay file: {Path(env['EXCHANGE_REPLAY_REPLAY_DIR']) / (CASE0_ID + '.replay.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
