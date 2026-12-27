"""Time the five read tools through the in-process client and through the separate HTTP server.

Usage: python ops/measure_mcp_latency.py [calls per tool, default 100]
Starts the server as its own process on loopback over a scratch SQLite copy of case 0 and prints p50 and p95
per tool and overall, plus the added p95 of the HTTP path.
"""

from __future__ import annotations

import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from exchange_replay.domain.db import ExchangeStore  # noqa: E402
from exchange_replay.fixtures.case0 import CASE0_CUSTOMER_ID, CASE0_ID, CASE0_ORDER_ID, seed_case0  # noqa: E402
from exchange_replay.mcp_auth import mint_token  # noqa: E402
from exchange_replay.mcp_server import ReadOnlyMCPClient, ScopedRemoteClient  # noqa: E402

SECRET = "latency-measurement-secret-0123456789"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def time_calls(call, calls: list[tuple[str, dict]], rounds: int) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {name: [] for name, _ in calls}
    for name, args in calls:
        call(name, args)  # first use pays imports and one-time set-up; every timed call still opens its own connection and handshake
    for _ in range(rounds):
        for name, args in calls:
            start = time.perf_counter()
            call(name, args)
            samples[name].append((time.perf_counter() - start) * 1000)
    return samples


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    work = Path(tempfile.mkdtemp(prefix="exr-latency-"))
    db = work / "exchange.db"
    store = ExchangeStore(db)
    seed_case0(store)
    local = ReadOnlyMCPClient(store)
    category = local.call_tool("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID})["items"][0]["category"]
    variant = local.call_tool("search_catalog", {"category": category})[0]["variant_id"]
    calls = [("find_customer", {"customer_id": CASE0_CUSTOMER_ID}),
             ("get_order", {"order_id": CASE0_ORDER_ID, "customer_id": CASE0_CUSTOMER_ID}),
             ("search_catalog", {"category": category}), ("get_variant_availability", {"variant_id": variant}),
             ("get_policy_rules", {})]

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Nothing inherited from EXCHANGE_REPLAY_*: a stray database URL must not turn this scratch SQLite run into a Postgres one.
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("EXCHANGE_REPLAY_")}, "PYTHONPATH": str(REPO / "src"),
           "EXCHANGE_REPLAY_MCP_SECRET": SECRET, "EXCHANGE_REPLAY_MCP_DB_PATH": str(db),
           "EXCHANGE_REPLAY_MCP_PORT": str(port), "EXCHANGE_REPLAY_MCP_HOST": "127.0.0.1"}
    server = subprocess.Popen([sys.executable, "-m", "exchange_replay.mcp_server"], env=env)
    try:
        for _ in range(300):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.1)
        remote = ScopedRemoteClient(f"http://127.0.0.1:{port}/mcp", mint_token(SECRET, customer_id=CASE0_CUSTOMER_ID, case_id=CASE0_ID))
        in_process = time_calls(local.call_tool, calls, rounds)
        over_http = time_calls(remote.call_tool, calls, rounds)
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(work, ignore_errors=True)

    print(f"{rounds} calls per tool, loopback, SQLite; milliseconds")
    print(f"{'tool':26}{'in-proc p50':>12}{'in-proc p95':>12}{'http p50':>10}{'http p95':>10}{'added p95':>11}")
    for name, _ in calls:
        a, b = in_process[name], over_http[name]
        print(f"{name:26}{statistics.median(a):12.2f}{percentile(a, .95):12.2f}{statistics.median(b):10.2f}"
              f"{percentile(b, .95):10.2f}{percentile(b, .95) - percentile(a, .95):11.2f}")
    a = [x for v in in_process.values() for x in v]
    b = [x for v in over_http.values() for x in v]
    print(f"{'all tools':26}{statistics.median(a):12.2f}{percentile(a, .95):12.2f}{statistics.median(b):10.2f}"
          f"{percentile(b, .95):10.2f}{percentile(b, .95) - percentile(a, .95):11.2f}")


if __name__ == "__main__":
    main()
