"""The page is a guided nine-step story of case 0 with one primary next-step button.

Source for every test here: the request to redesign the demo page as a guided story with a step rail, one
next-step button that sets the actor's role, plain names instead of snake_case statuses, and a case
switcher shown only when there is more than one case.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.fixtures.case0 import CASE0_ID
from exchange_replay.public_demo import SANDBOX_COOKIE, create_public_app
from exchange_replay.ui import render_queue_page

ORIGIN = {"Origin": "http://testserver"}
CASE = f"/ui/cases/{CASE0_ID}"


def _current(client: TestClient) -> str:
    page = client.get(f"/?case_id={CASE0_ID}").text
    return re.search(r'aria-current="step"><i[^>]*>[^<]*</i><span>([^<]+)<', page).group(1)


def _primary(client: TestClient) -> tuple[str, str, str]:
    """Label, form action and acting role of the single primary button."""
    page = client.get(f"/?case_id={CASE0_ID}").text
    found = re.findall(r'<form method="post" action="([^"]+)" data-role="(\w+)" data-step-form>(?:<input[^>]*>)*<button type="submit" class="primary">([^<]+)<', page)
    assert len(found) == 1
    action, role, label = found[0]
    return label, action, role


def _press(client: TestClient) -> None:
    """What the page's script does: pick the button's role, then post its form with the proposal fields."""
    page = client.get(f"/?case_id={CASE0_ID}").text
    _, action, role = _primary(client)
    form = re.search(rf'<form method="post" action="{re.escape(action)}"[^>]*>(.*?)</form>', page, re.S).group(1)
    data = dict(re.findall(r'<input type="hidden" name="(\w+)" value="([^"]*)">', form))
    assert client.post("/demo/role", data={"role": role}, headers=ORIGIN).status_code == 303
    assert client.post(action, data=data, headers=ORIGIN).status_code == 303


def test_pressing_the_one_primary_button_walks_all_nine_steps(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = TestClient(app, follow_redirects=False)
    seen = []
    for _ in range(8):
        seen.append((_current(client), _primary(client)[0]))
        _press(client)
    assert [title for title, _ in seen] == [
        "Agent reads the order", "Agent proposes V1", "Customer confirms V1", "Supervisor approves V1",
        "Stock sells out", "Server blocks V1, agent proposes V2", "Customer confirms V2", "Supervisor approves V2",
    ]
    assert _current(client) == "Committed once"
    done = client.get(f"/api/cases/{CASE0_ID}").json()
    assert done["order"]["status"] == "exchange requested"
    assert done["receipt"]["refund_cents"] == 4088
    app.pool.close_all()


def test_page_shows_plain_names_not_snake_case_statuses(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = TestClient(app, follow_redirects=False)
    for _ in range(5):
        _press(client)
    page = client.get(f"/?case_id={CASE0_ID}").text
    visible = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", page, flags=re.S)
    visible = re.sub(r"<[^>]+>", " ", visible)
    for raw in ("needs_new_confirmation", "awaiting_customer", "awaiting_supervisor", "customer_confirmed", "demo_stock_changed", "system_commit"):
        assert raw not in visible
    assert "Needs new confirmation" in visible
    assert "7706410293" not in visible
    app.pool.close_all()


def test_static_files_are_served_without_opening_a_sandbox(tmp_path: Path) -> None:
    app = create_public_app(tmp_path)
    client = TestClient(app, follow_redirects=False)
    css = client.get("/static/app.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    assert client.get("/static/app.js").status_code == 200
    assert SANDBOX_COOKIE not in client.cookies
    assert len(app.pool) == 0
    app.pool.close_all()


def _case(case_id: str) -> dict:
    return {"case_id": case_id, "customer_id": "c", "order_id": "#W1", "status": "open", "active_proposal_id": None}


def test_case_switcher_appears_only_with_more_than_one_case() -> None:
    assert 'aria-label="Cases"' not in render_queue_page([_case("case_0")], None)
    page = render_queue_page([_case("case_0"), _case("case_1")], None)
    assert 'aria-label="Cases"' in page and "case_1" in page
