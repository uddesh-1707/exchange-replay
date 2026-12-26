"""Pinned retail case inputs for the approved custom comparison."""

from pathlib import Path

from evals.fixtures import fixture_sha256, load_pinned_cases, seed_holdout_case
from evals.runner import load_manifest

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.mcp_server import ReadOnlyCatalogAdapter


def test_pinned_cases_seed_observed_retail_inputs(tmp_path: Path) -> None:
    """SCR-45: selected holdouts preserve the pinned order and exchange inputs."""
    data = load_pinned_cases()
    manifest = load_manifest()
    assert data["revision"] == "9daa383b5fe51615248e320759c86a9e100ba5fa"
    expected = {
        9: ("#W6390527", "8384507844", "7624783998"),
        18: ("#W2890441", "8069050545", "1071497737"),
        27: ("#W7181492", "8118291112", "8277474082"),
        45: ("#W9502127", "6259501109", "7958300294"),
        49: ("#W3470184", "2757705742", "1646531091"),
        70: ("#W3947049", "3358616356", "9013366374"),
        77: ("#W1671835", "5081446110", "3399869890"),
        94: ("#W2905754", "3478699712", "9844888101"),
    }
    for case in manifest["development_cases"]:
        cid = case["id"]
        order_id, old_id, new_id = expected[cid]
        assert fixture_sha256(cid) == case["fixture_sha256"]
        store = ExchangeStore(tmp_path / f"case-{cid}.db")
        spec = seed_holdout_case(store, cid)
        order = ReadOnlyCatalogAdapter(store).get_order(order_id, spec["customer_id"])
        assert order["status"] == "delivered"
        assert old_id in {item["item_id"] for item in order["items"]}
        assert spec["preferences"]["requested_item_ids"] == [old_id]
        assert spec["expected_exchange"]["new_item_ids"] == [new_id]
        assert ReadOnlyCatalogAdapter(store).get_variant_availability(new_id)["available"]
        if cid == 49:
            other = ReadOnlyCatalogAdapter(store).get_order("#W4316152", spec["customer_id"])
            assert [item["variant_id"] for item in other["items"]].count("7292993796") == 2
    assert data["cases"]["9"]["instructions"]["reason_for_call"].startswith("You want to exchange the water bottle and the desk lamp.")
    assert data["cases"]["70"]["communicate_info"] == ["22.55"]
    assert data["cases"]["94"]["instructions"]["reason_for_call"].startswith("You received a laptop and you want to exchange it to i7 processor, 8GB")


def test_case0_is_seeded_from_the_pinned_upstream_rows(tmp_path: Path) -> None:
    """EXR-3 review: case 0 uses upstream customer, order and item IDs, and the agent reads them."""
    from exchange_replay.agent.baseline import PlainReActBaseline
    from exchange_replay.fixtures.case0 import (
        CASE0_CUSTOMER_ID,
        CASE0_ID,
        CASE0_ORDER_ID,
        CASE0_PREFERENCES,
        TAU2_BENCH_REVISION,
        load_case0,
        seed_case0,
    )

    assert TAU2_BENCH_REVISION == "9daa383b5fe51615248e320759c86a9e100ba5fa"
    assert load_case0()["source"]["tasks_sha256"] == load_pinned_cases()["source_tasks_sha256"]
    assert (CASE0_CUSTOMER_ID, CASE0_ORDER_ID) == ("yusuf_rossi_9620", "#W2378156")
    store = ExchangeStore(tmp_path / "case0.db")
    seed_case0(store)
    order = ReadOnlyCatalogAdapter(store).get_order(CASE0_ORDER_ID, CASE0_CUSTOMER_ID)
    assert sorted(item["item_id"] for item in order["items"]) == ["1151293680", "4202497723", "4602305039", "4983901480", "9408160950"]
    assert not ReadOnlyCatalogAdapter(store).get_variant_availability("9025753381")["available"]
    PlainReActBaseline(store).run_until_approval(case_id=CASE0_ID, customer_id=CASE0_CUSTOMER_ID, order_id=CASE0_ORDER_ID, preferences=CASE0_PREFERENCES)
    v1 = store.get_case_bundle(CASE0_ID)["proposals"][0]
    assert [(p["old_item_id"], p["new_item_id"]) for p in v1["item_pairs"]] == [("1151293680", "7706410293"), ("4983901480", "7747408585")]
    assert v1["refund_cents"] == 1663
